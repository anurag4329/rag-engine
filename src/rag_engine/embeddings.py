"""Text embeddings through any OpenAI-compatible /embeddings endpoint (Ollama by default)."""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import httpx
import numpy as np

from .telemetry import trace_headers


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


class OpenAICompatEmbedder:
    """nomic-embed-text is trained with task prefixes: documents and queries are embedded
    with different instructions. Leaving them out is a common, silent quality loss; the
    retrieval benchmark measures it."""

    PREFIXES = {"nomic-embed-text": ("search_document: ", "search_query: ")}

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434/v1",
        use_prefixes: bool = True,
        batch_size: int = 64,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.doc_prefix, self.query_prefix = self.PREFIXES.get(model, ("", "")) if use_prefixes else ("", "")
        self.name = f"{model}{'' if use_prefixes else ' (no prefixes)'}"
        self.batch_size = batch_size
        key = os.environ.get("LLM_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=300, transport=transport)

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            r = self._http.post(
                "/embeddings",
                json={"model": self.model, "input": texts[i : i + self.batch_size]},
                headers=trace_headers(),
            )
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return _normalize(np.asarray(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]


class HashEmbedder:
    """Deterministic bag-of-words vectors for tests: texts sharing words are similar."""

    name = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in text.lower().split():
            w = w.strip(".,:;?!()`'\"")
            if w:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._one(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._one(text))
