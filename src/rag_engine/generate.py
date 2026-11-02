"""Grounded answers with numbered citations, and two layers of abstention.

1. Retrieval gate: if the reranker's best score is below REFUSE_BELOW, nothing retrieved is
   about the question, so the model is not called at all. The threshold comes from the
   benchmark: below -4, no answerable question was ever refused (results/retrieval.json).
2. Model gate: otherwise the model must answer only from the numbered sources and cite
   them, or reply NOT_IN_DOCS. Scores alone cannot catch near-topic questions such as
   "FastAPI's built-in rate limiter" (which does not exist), so this layer is needed too.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .retrieval import Retriever
from .telemetry import trace_headers, tracer

REFUSE_BELOW = -4.0
NOT_FOUND = "NOT_IN_DOCS"
ABSTAIN_TEXT = "I couldn't find this in the FastAPI documentation."

SYSTEM = f"""You answer questions about FastAPI using only the numbered documentation sources provided.
Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- Cite every claim with the source number in square brackets, like [1] or [2][3].
- Include a short code example when the sources contain one that answers the question.
- If the sources do not answer the question, reply with exactly {NOT_FOUND} and nothing else."""

_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    text: str
    abstained: bool
    citations: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    reason: str = ""


def build_prompt(question: str, sources: list[Any]) -> str:
    blocks = []
    for n, hit in enumerate(sources, start=1):
        c = hit.chunk
        crumb = f"{c.title} > {c.heading}" if c.heading else c.title
        blocks.append(f"[{n}] {crumb}\nURL: {c.url}\n{c.text}")
    # Small models follow the citation rule far more reliably when it is repeated last.
    return (
        "Sources:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}\n\n"
        f"Answer using only the sources above and cite them like [1]. If they do not answer the question, "
        f"reply {NOT_FOUND}."
    )


class Generator:
    def __init__(
        self,
        retriever: Retriever,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.2",
        k: int = 5,
        refuse_below: float = REFUSE_BELOW,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.retriever = retriever
        self.model = model
        self.k = k
        self.refuse_below = refuse_below
        key = os.environ.get("LLM_API_KEY")  # Ollama ignores it; llm-gateway requires it
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=180, transport=transport)

    def _complete(self, prompt: str) -> str:
        with tracer.start_as_current_span("rag.generate") as span:
            span.set_attributes(
                {"gen_ai.operation.name": "chat", "gen_ai.request.model": self.model, "rag.prompt_chars": len(prompt)}
            )
            r = self._http.post(
                "/chat/completions",
                json={
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": 600,
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                },
                headers=trace_headers(),
            )
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            span.set_attributes(
                {
                    "gen_ai.response.model": data.get("model", ""),
                    "gen_ai.usage.input_tokens": usage.get("prompt_tokens", 0),
                    "gen_ai.usage.output_tokens": usage.get("completion_tokens", 0),
                }
            )
            return data["choices"][0]["message"].get("content") or ""

    def answer(self, question: str) -> Answer:
        with tracer.start_as_current_span("rag.answer") as span:
            result = self._answer(question)
            span.set_attributes(
                {
                    "rag.abstained": result.abstained,
                    "rag.reason": result.reason,
                    "rag.citations": len(result.citations),
                    "rag.total_ms": round(result.timings_ms.get("total", 0), 1),
                }
            )
            return result

    def _answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question, k=self.k)
        timings = dict(retrieved.timings_ms)
        sources = [
            {
                "n": n,
                "url": h.chunk.url,
                "title": h.chunk.title,
                "heading": h.chunk.heading,
                "page": h.chunk.page,
                "start": h.chunk.start,
                "end": h.chunk.end,
                "score": round(h.score, 3),
            }
            for n, h in enumerate(retrieved.hits, start=1)
        ]
        top = retrieved.rerank_scores[0] if retrieved.rerank_scores else None
        if not retrieved.hits or (top is not None and top < self.refuse_below):
            timings["total"] = (time.perf_counter() - t0) * 1000
            return Answer(ABSTAIN_TEXT, True, [], sources, timings, reason=f"retrieval score {top}")

        t1 = time.perf_counter()
        text = self._complete(build_prompt(question, retrieved.hits)).strip()
        timings["generate"] = (time.perf_counter() - t1) * 1000
        timings["total"] = (time.perf_counter() - t0) * 1000
        if NOT_FOUND in text:
            return Answer(ABSTAIN_TEXT, True, [], sources, timings, reason="model found no answer in sources")
        cited = sorted({int(n) for n in _CITE.findall(text) if 1 <= int(n) <= len(retrieved.hits)})
        citations, seen = [], set()
        for n in cited:  # two chunks of one section share a URL; list it once
            if sources[n - 1]["url"] not in seen:
                seen.add(sources[n - 1]["url"])
                citations.append(sources[n - 1])
        return Answer(text, False, citations, sources, timings, reason="" if citations else "uncited")
