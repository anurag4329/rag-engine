"""HTTP API: /ask for cited answers, /search for retrieval only, /health."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .generate import Generator
from .telemetry import current_trace_id, instrument_app


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def create_app(generator: Generator) -> FastAPI:
    app = FastAPI(title="rag-engine", version="0.1.0", description="Cited answers from the FastAPI documentation.")
    instrument_app(app)

    @app.post("/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        a = generator.answer(req.question)
        return {
            "answer": a.text,
            "abstained": a.abstained,
            "reason": a.reason,
            "citations": a.citations,
            "sources": a.sources,
            "timings_ms": {k: round(v, 1) for k, v in a.timings_ms.items()},
            "trace_id": current_trace_id(),
        }

    @app.get("/search")
    def search(q: str, k: int = 5) -> dict[str, Any]:
        if not 1 <= k <= 20:
            raise HTTPException(400, "k must be between 1 and 20")
        r = generator.retriever.retrieve(q, k=k)
        return {
            "hits": [
                {
                    "url": h.chunk.url,
                    "title": h.chunk.title,
                    "heading": h.chunk.heading,
                    "score": round(h.score, 4),
                    "text": h.chunk.text,
                }
                for h in r.hits
            ],
            "timings_ms": {k: round(v, 1) for k, v in r.timings_ms.items()},
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "index": generator.retriever.index.meta,
            "model": generator.model,
            "reranker": getattr(generator.retriever.reranker, "name", None),
        }

    return app
