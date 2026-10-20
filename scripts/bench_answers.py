"""End-to-end answer quality on the labelled questions, with a real local LLM.

For answerable questions: did it answer, does the answer contain the facts the gold section
states (e.g. `status_code`, `lifespan`), did it cite anything, and do its citations point at a
gold section. For out-of-scope questions: did it decline, and which gate declined.

Usage: uv run python scripts/bench_answers.py [--model llama3.2] [--index data/bench-section.db]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rag_engine.chunking import Chunk
from rag_engine.corpus import load_pages
from rag_engine.embeddings import OpenAICompatEmbedder
from rag_engine.evaluate import gold_spans, is_relevant, load_questions
from rag_engine.generate import Generator
from rag_engine.index import Index
from rag_engine.retrieval import CrossEncoderReranker, Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--index", default="data/bench-section.db")
    ap.add_argument("--docs", default="data/fastapi")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    args = ap.parse_args()

    questions = load_questions(args.questions)
    spans = gold_spans([q for q in questions if q.answerable], load_pages(args.docs))
    gen = Generator(Retriever(Index(args.index), OpenAICompatEmbedder(), CrossEncoderReranker()), model=args.model)
    rows = []
    for n, q in enumerate(questions, start=1):
        a = gen.answer(q.question)
        cited_ok = (
            [is_relevant(Chunk("", c["page"], "", "", "", "", c["start"], c["end"]), spans[q.id]) for c in a.citations]
            if q.answerable
            else []
        )
        rows.append(
            {
                "id": q.id,
                "answerable": q.answerable,
                "abstained": a.abstained,
                "reason": a.reason,
                "facts_present": all(f.lower() in a.text.lower() for f in q.must_contain) if q.must_contain else None,
                "cited": bool(a.citations),
                "citation_hits_gold": any(cited_ok) if cited_ok else False,
                "citations_on_gold": f"{sum(cited_ok)}/{len(cited_ok)}",
                "latency_ms": round(a.timings_ms.get("total", 0)),
                "answer": a.text,
            }
        )
        print(f"\r{n}/{len(questions)}", end="", flush=True)
    print()

    ans = [r for r in rows if r["answerable"]]
    oos = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]
    with_facts = [r for r in ans if r["facts_present"] is not None]
    summary = {
        "model": args.model,
        "answerable": len(ans),
        "answered": len(answered),
        "wrongly_refused": [r["id"] for r in ans if r["abstained"]],
        "facts_present": f"{sum(bool(r['facts_present']) for r in with_facts)}/{len(with_facts)}",
        "cited_any": f"{sum(r['cited'] for r in answered)}/{len(answered)}",
        "citation_points_at_gold": f"{sum(r['citation_hits_gold'] for r in answered)}/{len(answered)}",
        "out_of_scope": len(oos),
        "out_of_scope_declined": f"{sum(r['abstained'] for r in oos)}/{len(oos)}",
        "declined_by_retrieval_gate": sum(r["abstained"] and r["reason"].startswith("retrieval") for r in oos),
        "declined_by_model": sum(r["abstained"] and r["reason"].startswith("model") for r in oos),
        "out_of_scope_answered": [r["id"] for r in oos if not r["abstained"]],
        "latency_ms_p50": statistics.median(r["latency_ms"] for r in rows),
        "missing_facts": [r["id"] for r in with_facts if not r["facts_present"]],
    }
    out = Path("results") / f"answers_{args.model.replace(':', '_')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
