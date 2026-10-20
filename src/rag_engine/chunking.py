"""Two chunkers, so their effect on retrieval can be measured.

section: one chunk per heading section, split at paragraph boundaries when a section is
         long, never inside a code block unless the block alone is too long. Each chunk
         carries its page title and heading path ("Path Parameters > Data validation"),
         which goes into the embedded text, and a deep link to its section.
fixed:   the common baseline: fixed-size character windows with overlap, ignoring structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Page

MAX_CHARS = 1800
MIN_CHARS = 200


@dataclass
class Chunk:
    id: str
    page: str
    url: str
    title: str
    heading: str  # heading path within the page; "" for page-level text
    text: str
    start: int  # span in the page's clean text, used to judge relevance in evaluation
    end: int

    @property
    def embed_text(self) -> str:
        crumb = f"{self.title} > {self.heading}" if self.heading and self.heading != self.title else self.title
        return f"{crumb}\n\n{self.text}"


def _blocks(text: str) -> list[tuple[int, int]]:
    """Paragraph and code-block spans: the units a section is split into."""
    spans: list[tuple[int, int]] = []
    pos = 0
    start = None
    in_fence = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        if start is None and stripped:
            start = pos
        pos += len(line)
        if start is not None and not in_fence and (not stripped):
            spans.append((start, pos))
            start = None
    if start is not None:
        spans.append((start, pos))
    return spans


def _pack(text: str, offset: int, max_chars: int) -> list[tuple[int, int]]:
    """Greedily pack blocks into spans of at most max_chars; hard-split oversize blocks."""
    out: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for a, b in _blocks(text):
        if b - a > max_chars:
            if cur:
                out.append(cur)
                cur = None
            for s in range(a, b, max_chars):
                out.append((s, min(b, s + max_chars)))
            continue
        if cur and b - cur[0] > max_chars:
            out.append(cur)
            cur = None
        cur = (cur[0], b) if cur else (a, b)
    if cur:
        out.append(cur)
    return [(offset + a, offset + b) for a, b in out]


def section_chunks(page: Page, max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[str] = []
    boundaries = [(0, page.sections[0].start if page.sections else len(page.text), None)]
    boundaries += [(s.start, s.end, s) for s in page.sections]
    for start, end, sec in boundaries:
        if end <= start:
            continue
        if sec is not None:
            path = path[: sec.level - 1] + [sec.title]
            while len(path) < sec.level:
                path.insert(0, "")
        heading = " > ".join(p for p in path[1:] if p)
        anchor = sec.anchor if sec else ""
        body = page.text[start:end]
        if len(body.strip()) < 40:
            continue
        for a, b in _pack(body, start, max_chars):
            text = page.text[a:b].strip()
            if len(text) < 40:
                continue
            url = f"{page.url}#{anchor}" if anchor else page.url
            chunks.append(Chunk(f"{page.path}#{anchor or 'top'}:{a}", page.path, url, page.title, heading, text, a, b))
    return _merge_small(chunks)


def _merge_small(chunks: list[Chunk]) -> list[Chunk]:
    """A heading followed by one line is too little to retrieve on its own: merge it forward
    into the next chunk of the same page when the result still fits."""
    out: list[Chunk] = []
    pending: Chunk | None = None
    for c in chunks:
        if pending and pending.page == c.page and len(pending.text) + len(c.text) <= MAX_CHARS:
            c = Chunk(
                pending.id,
                c.page,
                pending.url,
                c.title,
                pending.heading,
                pending.text + "\n\n" + c.text,
                pending.start,
                c.end,
            )
            pending = None
        elif pending:
            out.append(pending)
            pending = None
        if len(c.text) < MIN_CHARS:
            pending = c
        else:
            out.append(c)
    if pending:
        out.append(pending)
    return out


def fixed_chunks(page: Page, size: int = 1000, overlap: int = 200) -> list[Chunk]:
    chunks = []
    step = size - overlap
    for a in range(0, max(1, len(page.text) - overlap), step):
        b = min(len(page.text), a + size)
        text = page.text[a:b].strip()
        if len(text) >= 40:
            chunks.append(Chunk(f"{page.path}:{a}", page.path, page.url, page.title, "", text, a, b))
    return chunks


def chunk_pages(pages: list[Page], strategy: str) -> list[Chunk]:
    if strategy not in ("section", "fixed"):
        raise ValueError(f"unknown chunker {strategy!r}")
    fn = section_chunks if strategy == "section" else fixed_chunks
    return [c for p in pages for c in fn(p)]


_WORD = re.compile(r"\w+")


def token_estimate(text: str) -> int:
    return len(_WORD.findall(text))
