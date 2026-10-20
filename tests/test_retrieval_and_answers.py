from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from rag_engine.api import create_app
from rag_engine.chunking import Chunk
from rag_engine.embeddings import HashEmbedder
from rag_engine.evaluate import Question, first_relevant_rank, gold_spans, is_relevant, mcnemar, metrics
from rag_engine.generate import ABSTAIN_TEXT, NOT_FOUND, Generator, build_prompt
from rag_engine.index import Hit, fts_query
from rag_engine.retrieval import Retriever, rrf


class KeywordReranker:
    """Scores a passage by how many query words it contains; deterministic stand-in."""

    name = "keyword"

    def scores(self, query: str, texts: list[str]) -> list[float]:
        words = {w.strip("?.,").lower() for w in query.split() if len(w) > 3}
        return [float(sum(w in t.lower() for w in words)) - 1.0 for t in texts]


def chunk(cid: str) -> Chunk:
    return Chunk(cid, "p.md", "u", "t", "", cid, 0, 1)


def test_fts_query_quotes_terms_and_drops_syntax():
    assert fts_query('C++ "drop" OR table*; status_code') == '"drop" OR "or" OR "table" OR "status_code"'
    assert fts_query("?!") == ""


def test_bm25_and_dense_find_the_right_section(index):
    top = index.bm25("CORSMiddleware allow_origins", 3)[0]
    assert top.chunk.url.endswith("/cors/#use-corsmiddleware")
    qv = HashEmbedder().embed_query("convenience variables memorize editor autocomplete")
    assert index.dense(qv, 1)[0].chunk.url.endswith("#shortcut")
    assert index.meta["embedder"] == "hash" and index.meta["chunker"] == "section"


def test_bm25_survives_hostile_input(index):
    assert index.bm25('") OR 1=1; DROP TABLE chunks; --', 5) is not None


def test_rrf_rewards_agreement_between_rankings():
    a = [Hit(chunk("x"), 9.0), Hit(chunk("y"), 8.0)]
    b = [Hit(chunk("y"), 0.9), Hit(chunk("z"), 0.8)]
    fused = rrf([a, b])
    assert [h.chunk.id for h in fused] == ["y", "x", "z"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_reranker_reorders_and_reports_scores(index):
    r = Retriever(index, HashEmbedder(), KeywordReranker(), mode="hybrid")
    out = r.retrieve("How do I use CORSMiddleware with allow_origins?", k=2)
    assert out.hits[0].chunk.url.endswith("#use-corsmiddleware")
    assert out.rerank_scores == sorted(out.rerank_scores, reverse=True)
    assert {"bm25", "embed_query", "dense", "rerank"} <= out.timings_ms.keys()


def test_relevance_is_judged_by_span_overlap(pages):
    q = Question("q", "?", ["tutorial/response-status-code.md#shortcut"])
    spans = gold_spans([q], pages)["q"]
    page, a, b = spans[0]
    assert is_relevant(Chunk("c", page, "", "", "", "", a - 10, b + 10), spans)  # covers the section
    assert not is_relevant(Chunk("c", page, "", "", "", "", a - 500, a + 5), spans)  # barely touches it
    assert not is_relevant(Chunk("c", "other.md", "", "", "", "", a, b), spans)
    hits = [Chunk("n", "other.md", "", "", "", "", 0, 1), Chunk("y", page, "", "", "", "", a, b)]
    assert first_relevant_rank(hits, spans) == 2


def test_metrics_and_mcnemar():
    m = metrics([1, 3, None, 12])
    assert m["hit@1"] == 0.25 and m["hit@5"] == 0.5 and m["hit@10"] == 0.5
    assert m["mrr@10"] == pytest.approx((1 + 1 / 3) / 4)
    assert mcnemar(1, 8) == pytest.approx(0.0390625)


def llm(reply: str, calls: list | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    return httpx.MockTransport(handler)


def generator(index, reply: str, calls: list | None = None, refuse_below: float = -4.0) -> Generator:
    retriever = Retriever(index, HashEmbedder(), KeywordReranker(), mode="hybrid")
    return Generator(retriever, transport=llm(reply, calls), refuse_below=refuse_below)


def test_answer_keeps_only_valid_citations(index):
    calls: list = []
    g = generator(index, "Use `CORSMiddleware` [1], see also [9].", calls)
    a = g.answer("How do I use CORSMiddleware with allow_origins?")
    assert not a.abstained
    assert [c["n"] for c in a.citations] == [1]  # [9] is not a real source
    assert a.citations[0]["url"].endswith("#use-corsmiddleware")
    prompt = calls[0]["messages"][1]["content"]
    assert prompt.startswith("Sources:") and prompt.rstrip().endswith(f"reply {NOT_FOUND}.")
    assert calls[0]["temperature"] == 0


def test_model_gate_abstains_on_not_in_docs(index):
    a = generator(index, NOT_FOUND).answer("How do I use CORSMiddleware with allow_origins?")
    assert a.abstained and a.text == ABSTAIN_TEXT and a.reason.startswith("model")


def test_retrieval_gate_abstains_without_calling_the_model(index):
    calls: list = []
    a = generator(index, "should not be used", calls, refuse_below=100).answer("What is the capital of Australia?")
    assert a.abstained and a.reason.startswith("retrieval") and calls == []
    assert "generate" not in a.timings_ms


def test_uncited_answer_is_flagged(index):
    a = generator(index, "Just add the middleware.").answer("How do I use CORSMiddleware with allow_origins?")
    assert not a.abstained and a.citations == [] and a.reason == "uncited"


def test_build_prompt_numbers_sources():
    hits = [Hit(Chunk("a", "p", "https://x/#a", "Title", "Head", "body A", 0, 1), 1.0)]
    p = build_prompt("q?", hits)
    assert "[1] Title > Head\nURL: https://x/#a\nbody A" in p


def test_api_endpoints(index):
    client = TestClient(create_app(generator(index, "Add `CORSMiddleware` [1].")))
    r = client.post("/ask", json={"question": "How do I use CORSMiddleware with allow_origins?"})
    body = r.json()
    assert r.status_code == 200 and body["citations"][0]["n"] == 1 and "total" in body["timings_ms"]
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    s = client.get("/search", params={"q": "status code", "k": 2}).json()
    assert len(s["hits"]) == 2
    assert client.get("/search", params={"q": "x", "k": 99}).status_code == 400
    assert client.get("/health").json()["reranker"] == "keyword"
