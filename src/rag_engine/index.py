"""The index: chunks and FTS5 (BM25) in SQLite, vectors as float32 blobs searched exactly.

At ~1,200 chunks × 768 dimensions the whole matrix is 3.5 MB, and an exact dot product takes
well under a millisecond, so an approximate vector index would add complexity for nothing.
The index records which corpus version, chunker and embedding model built it.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY,
    id TEXT UNIQUE NOT NULL,
    page TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    heading TEXT NOT NULL,
    text TEXT NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, heading, text, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
);
"""

_TERM = re.compile(r"[A-Za-z0-9_]+")


def fts_query(question: str) -> str:
    """An OR of quoted terms. Quoting stops user text being parsed as FTS5 syntax."""
    terms = dict.fromkeys(t.lower() for t in _TERM.findall(question) if len(t) > 1)
    return " OR ".join(f'"{t}"' for t in terms)


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Index:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._load()

    def _load(self) -> None:
        rows = self._db.execute(
            "SELECT rowid, id, page, url, title, heading, text, start, end, vector FROM chunks ORDER BY rowid"
        ).fetchall()
        self.chunks = [Chunk(r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]) for r in rows]
        self._rowids = [r[0] for r in rows]
        self._pos = {rowid: i for i, rowid in enumerate(self._rowids)}
        self.vectors = (
            np.stack([np.frombuffer(r[9], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 0), np.float32)
        )

    @property
    def meta(self) -> dict[str, str]:
        return dict(self._db.execute("SELECT key, value FROM meta").fetchall())

    @classmethod
    def build(cls, path: str | Path, chunks: list[Chunk], embedder: Embedder, meta: dict[str, str]) -> Index:
        Path(path).unlink(missing_ok=True)
        idx = cls(path)
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        with idx._db:
            idx._db.executemany(
                "INSERT INTO chunks (id, page, url, title, heading, text, start, end, vector) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (c.id, c.page, c.url, c.title, c.heading, c.text, c.start, c.end, v.tobytes())
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
            idx._db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
            idx._db.executemany(
                "INSERT INTO meta VALUES (?, ?)",
                [(k, v) for k, v in {**meta, "embedder": embedder.name, "chunks": str(len(chunks))}.items()],
            )
        idx._load()
        return idx

    def bm25(self, question: str, k: int) -> list[Hit]:
        q = fts_query(question)
        if not q:
            return []
        # Title and heading matches weigh more than body text.
        rows = self._db.execute(
            "SELECT rowid, bm25(chunks_fts, 4.0, 2.0, 1.0) AS s FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY s LIMIT ?",
            (q, k),
        ).fetchall()
        return [Hit(self.chunks[self._pos[rowid]], -s) for rowid, s in rows]  # FTS5 bm25: lower is better

    def dense(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        if not len(self.chunks):
            return []
        sims = self.vectors @ query_vector
        top = np.argsort(-sims)[:k]
        return [Hit(self.chunks[i], float(sims[i])) for i in top]

    def describe(self) -> str:
        return json.dumps(self.meta)

    def close(self) -> None:
        self._db.close()
