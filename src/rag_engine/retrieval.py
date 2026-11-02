"""Retrieval: BM25, dense, hybrid (reciprocal rank fusion), optional cross-encoder rerank."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .chunking import Chunk
from .embeddings import Embedder
from .index import Hit, Index
from .telemetry import tracer

Mode = Literal["bm25", "dense", "hybrid"]
RRF_K = 60  # the constant from Cormack et al. (2009); damps the weight of top ranks


class Reranker(Protocol):
    name: str

    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A small ONNX cross-encoder (no torch). It reads query and passage together, which
    a bi-encoder embedding cannot, at the cost of one model call per candidate."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model
        self._model = TextCrossEncoder(model_name=model)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


def rrf(rankings: list[list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Reciprocal rank fusion: score = Σ 1 / (k + rank). Uses ranks only, so BM25 and cosine
    scores, which live on unrelated scales, never need to be calibrated against each other."""
    fused: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (k + rank)
            chunk_by_id[hit.chunk.id] = hit.chunk
    order = sorted(fused, key=lambda cid: -fused[cid])
    return [Hit(chunk_by_id[cid], fused[cid]) for cid in order]


@dataclass
class Retrieved:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)
    rerank_scores: list[float] | None = None


class Retriever:
    def __init__(
        self,
        index: Index,
        embedder: Embedder,
        reranker: Reranker | None = None,
        mode: Mode = "hybrid",
        candidates: int = 30,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.mode = mode
        self.candidates = candidates

    def retrieve(self, question: str, k: int = 5, rerank: bool = True) -> Retrieved:
        with tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attributes({"rag.mode": self.mode, "rag.candidates": self.candidates, "rag.k": k})
            result = self._retrieve(question, k, rerank)
            span.set_attributes(
                {"rag.hits": len(result.hits), **{f"rag.{k}_ms": round(v, 1) for k, v in result.timings_ms.items()}}
            )
            if result.rerank_scores:
                span.set_attribute("rag.top_score", result.rerank_scores[0])
            return result

    def _retrieve(self, question: str, k: int, rerank: bool) -> Retrieved:
        t: dict[str, float] = {}
        n = self.candidates
        rankings = []
        if self.mode in ("bm25", "hybrid"):
            with tracer.start_as_current_span("rag.bm25"):
                t0 = time.perf_counter()
                rankings.append(self.index.bm25(question, n))
                t["bm25"] = (time.perf_counter() - t0) * 1000
        if self.mode in ("dense", "hybrid"):
            with tracer.start_as_current_span("rag.embed_query") as span:
                span.set_attributes({"gen_ai.operation.name": "embeddings", "gen_ai.request.model": self.embedder.name})
                t0 = time.perf_counter()
                qv = self.embedder.embed_query(question)
                t["embed_query"] = (time.perf_counter() - t0) * 1000
            with tracer.start_as_current_span("rag.dense"):
                t0 = time.perf_counter()
                rankings.append(self.index.dense(qv, n))
                t["dense"] = (time.perf_counter() - t0) * 1000
        hits = rrf(rankings) if len(rankings) > 1 else rankings[0]
        hits = hits[:n]
        if rerank and self.reranker is not None and hits:
            with tracer.start_as_current_span("rag.rerank") as span:
                span.set_attributes({"rag.reranker": self.reranker.name, "rag.candidates": len(hits)})
                t0 = time.perf_counter()
                scores = self.reranker.scores(question, [h.chunk.embed_text for h in hits])
                order = sorted(range(len(hits)), key=lambda i: -scores[i])
                t["rerank"] = (time.perf_counter() - t0) * 1000
            ranked = [Hit(hits[i].chunk, scores[i]) for i in order]
            return Retrieved(ranked[:k], t, [scores[i] for i in order[:k]])
        return Retrieved(hits[:k], t)
