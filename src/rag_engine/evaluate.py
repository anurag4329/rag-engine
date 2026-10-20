"""Retrieval metrics against hand-labelled gold sections.

Relevance is judged by text span, not chunk id, so different chunkers are scored on equal
terms: a retrieved chunk is relevant when it overlaps a gold section by at least half of
the shorter of the two spans.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .corpus import Page


@dataclass
class Question:
    id: str
    question: str
    relevant: list[str]  # "page.md#anchor"
    must_contain: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def load_questions(path: str | Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def gold_spans(questions: list[Question], pages: list[Page]) -> dict[str, list[tuple[str, int, int]]]:
    by_path = {p.path: p for p in pages}
    spans: dict[str, list[tuple[str, int, int]]] = {}
    for q in questions:
        out = []
        for ref in q.relevant:
            path, anchor = ref.split("#")
            sec = next(s for s in by_path[path].sections if s.anchor == anchor)
            out.append((path, sec.start, sec.end))
        spans[q.id] = out
    return spans


def is_relevant(chunk: Chunk, spans: list[tuple[str, int, int]]) -> bool:
    for path, a, b in spans:
        if chunk.page != path:
            continue
        overlap = min(b, chunk.end) - max(a, chunk.start)
        if overlap > 0 and overlap >= 0.5 * min(b - a, chunk.end - chunk.start):
            return True
    return False


def first_relevant_rank(chunks: list[Chunk], spans: list[tuple[str, int, int]]) -> int | None:
    for rank, c in enumerate(chunks, start=1):
        if is_relevant(c, spans):
            return rank
    return None


def metrics(ranks: list[int | None], ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    n = len(ranks)
    out = {f"hit@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    out["mrr@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    return out


def bootstrap_ci(values: list[float], resamples: int = 5000, seed: int = 7) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), (resamples, len(arr)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
