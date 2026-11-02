"""One trace per question: answer → retrieve (bm25, embed, dense, rerank) → generate."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_retrieval_and_answers import KeywordReranker

from rag_engine.api import create_app
from rag_engine.embeddings import HashEmbedder
from rag_engine.generate import NOT_FOUND, Generator
from rag_engine.retrieval import Retriever
from rag_engine.telemetry import configure

_exporter = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def _provider():
    configure("test", exporter=_exporter, simple=True)


@pytest.fixture
def spans():
    _exporter.clear()
    yield _exporter
    _exporter.clear()


def names(exporter: InMemorySpanExporter) -> list[str]:
    return sorted(s.name for s in exporter.get_finished_spans())


def generator(index, reply: str, seen: dict | None = None) -> Generator:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.update(request.headers)
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 45},
            },
        )

    retriever = Retriever(index, HashEmbedder(), KeywordReranker(), mode="hybrid")
    return Generator(retriever, transport=httpx.MockTransport(handler))


def test_answer_trace_has_every_stage_and_token_usage(index, spans):
    seen: dict = {}
    g = generator(index, "Use `CORSMiddleware` [1].", seen)
    g.answer("How do I use CORSMiddleware with allow_origins?")
    assert names(spans) == sorted(
        ["rag.answer", "rag.retrieve", "rag.bm25", "rag.embed_query", "rag.dense", "rag.rerank", "rag.generate"]
    )
    by = {s.name: s for s in spans.get_finished_spans()}
    assert by["rag.retrieve"].parent.span_id == by["rag.answer"].context.span_id
    assert by["rag.bm25"].parent.span_id == by["rag.retrieve"].context.span_id
    assert by["rag.generate"].parent.span_id == by["rag.answer"].context.span_id
    assert by["rag.generate"].attributes["gen_ai.usage.input_tokens"] == 321
    assert by["rag.generate"].attributes["gen_ai.response.model"] == "llama3.2"
    assert by["rag.retrieve"].attributes["rag.hits"] >= 2 and "rag.top_score" in by["rag.retrieve"].attributes
    assert by["rag.rerank"].attributes["rag.reranker"] == "keyword"
    assert by["rag.answer"].attributes["rag.citations"] == 1 and by["rag.answer"].attributes["rag.abstained"] is False
    # the LLM call carries this trace, so a gateway behind it joins the same trace
    assert seen["traceparent"].split("-")[1] == format(by["rag.generate"].context.trace_id, "032x")


def test_abstention_is_visible_on_the_answer_span(index, spans):
    generator(index, NOT_FOUND).answer("How do I use CORSMiddleware with allow_origins?")
    (answer,) = [s for s in spans.get_finished_spans() if s.name == "rag.answer"]
    assert answer.attributes["rag.abstained"] is True
    assert answer.attributes["rag.reason"].startswith("model")


def test_api_returns_the_trace_id_and_joins_an_incoming_trace(index, spans):
    client = TestClient(create_app(generator(index, "Add `CORSMiddleware` [1].")))
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    r = client.post(
        "/ask",
        json={"question": "How do I use CORSMiddleware with allow_origins?"},
        headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"},
    )
    assert r.json()["trace_id"] == trace_id
    assert {format(s.context.trace_id, "032x") for s in spans.get_finished_spans()} == {trace_id}
    assert any(s.name == "POST /ask" for s in spans.get_finished_spans())
    assert json.loads(r.content)["citations"]
