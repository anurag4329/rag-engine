"""Measure what each retrieval design choice is worth, on the hand-labelled questions.

Builds three indexes (section chunks, fixed chunks, section chunks embedded without the
nomic task prefixes) and evaluates each retrieval mode on them, with and without the
cross-encoder. No LLM is involved, so a full run takes a few minutes on a laptop.

Also records the reranker's top score for answerable and out-of-scope questions, which is
what the abstention threshold in generate.py is set from.

Usage: uv run python scripts/bench_retrieval.py [--docs data/fastapi]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from rag_engine.chunking import chunk_pages
from rag_engine.corpus import load_pages
from rag_engine.embeddings import OpenAICompatEmbedder
from rag_engine.evaluate import bootstrap_ci, first_relevant_rank, gold_spans, load_questions, mcnemar, metrics
from rag_engine.index import Index
from rag_engine.retrieval import CrossEncoderReranker, Retriever

CONFIGS = [
    # (name, index, mode, rerank)
    ("fixed · BM25", "fixed", "bm25", False),
    ("fixed · dense", "fixed", "dense", False),
    ("fixed · hybrid", "fixed", "hybrid", False),
    ("section · BM25", "section", "bm25", False),
    ("section · dense, no prefixes", "section-noprefix", "dense", False),
    ("section · dense", "section", "dense", False),
    ("section · hybrid", "section", "hybrid", False),
    ("fixed · hybrid + rerank", "fixed", "hybrid", True),
    ("section · hybrid + rerank", "section", "hybrid", True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/fastapi")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--out", default="results/retrieval.json")
    args = ap.parse_args()

    pages = load_pages(args.docs)
    questions = load_questions(args.questions)
    answerable = [q for q in questions if q.answerable]
    spans = gold_spans(answerable, pages)

    indexes, embedders = {}, {}
    for name, chunker, prefixes in (
        ("section", "section", True),
        ("fixed", "fixed", True),
        ("section-noprefix", "section", False),
    ):
        emb = OpenAICompatEmbedder(use_prefixes=prefixes)
        t0 = time.perf_counter()
        indexes[name] = Index.build(f"data/bench-{name}.db", chunk_pages(pages, chunker), emb, {"chunker": chunker})
        embedders[name] = emb
        print(f"built {name}: {len(indexes[name].chunks)} chunks in {time.perf_counter() - t0:.1f}s")

    reranker = CrossEncoderReranker()
    results, per_question = [], {}
    for name, index_name, mode, rerank in CONFIGS:
        retriever = Retriever(indexes[index_name], embedders[index_name], reranker, mode=mode, candidates=30)
        ranks, timings = [], []
        for q in answerable:
            r = retriever.retrieve(q.question, k=10, rerank=rerank)
            ranks.append(first_relevant_rank([h.chunk for h in r.hits], spans[q.id]))
            timings.append(sum(r.timings_ms.values()))
        m = metrics(ranks)
        rr = [1 / r if r and r <= 10 else 0.0 for r in ranks]
        lo, hi = bootstrap_ci(rr)
        results.append(
            {
                "config": name,
                **{k: round(v, 3) for k, v in m.items()},
                "mrr_ci": [round(lo, 3), round(hi, 3)],
                "latency_ms_p50": round(statistics.median(timings), 1),
            }
        )
        per_question[name] = {q.id: r for q, r in zip(answerable, ranks, strict=True)}
        print(
            f"{name:<32} hit@1 {m['hit@1']:.2f}  hit@5 {m['hit@5']:.2f}  hit@10 {m['hit@10']:.2f}  "
            f"MRR {m['mrr@10']:.3f} [{lo:.3f}, {hi:.3f}]  p50 {results[-1]['latency_ms_p50']} ms"
        )

    def paired(a: str, b: str, k: int = 5) -> dict:
        hit_a = {i: r is not None and r <= k for i, r in per_question[a].items()}
        hit_b = {i: r is not None and r <= k for i, r in per_question[b].items()}
        a_only = sum(hit_a[i] and not hit_b[i] for i in hit_a)
        b_only = sum(hit_b[i] and not hit_a[i] for i in hit_a)
        return {
            "baseline": a,
            "candidate": b,
            f"hit@{k}_lost": a_only,
            f"hit@{k}_gained": b_only,
            "p_value": round(mcnemar(a_only, b_only), 4),
        }

    comparisons = [
        paired("fixed · hybrid", "section · hybrid"),
        paired("section · dense, no prefixes", "section · dense"),
        paired("section · BM25", "section · hybrid"),
        paired("section · dense", "section · hybrid"),
        paired("section · hybrid", "section · hybrid + rerank"),
        paired("section · hybrid", "section · hybrid + rerank", k=1),
    ]
    for c in comparisons:
        print(c)

    # Abstention: how well does the top rerank score separate answerable from out-of-scope?
    retriever = Retriever(indexes["section"], embedders["section"], reranker, mode="hybrid")
    top = {q.id: retriever.retrieve(q.question, k=1).rerank_scores[0] for q in questions}
    ans = sorted(top[q.id] for q in answerable)
    oos = sorted(top[q.id] for q in questions if not q.answerable)
    sweep = []
    for t in (-6, -4, -3, -2, -1, 0, 1, 2):
        sweep.append(
            {
                "threshold": t,
                "answerable_refused": sum(s < t for s in ans),
                "out_of_scope_answered": sum(s >= t for s in oos),
            }
        )
    abstention = {
        "answerable_top_scores": [round(s, 2) for s in ans],
        "out_of_scope_top_scores": [round(s, 2) for s in oos],
        "sweep": sweep,
    }
    print("out-of-scope top scores:", abstention["out_of_scope_top_scores"])
    print("lowest answerable top scores:", abstention["answerable_top_scores"][:8])

    misses = {name: sorted(i for i, r in pq.items() if r is None or r > 5) for name, pq in per_question.items()}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "questions": len(answerable),
                "corpus": indexes["section"].meta.get("corpus", "fastapi 0.153.0"),
                "results": results,
                "comparisons": comparisons,
                "abstention": abstention,
                "missed_at_5": misses,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
