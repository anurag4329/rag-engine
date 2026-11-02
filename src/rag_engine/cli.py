"""rag: ingest the FastAPI docs, search, ask, serve, evaluate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_INDEX = "data/index.db"
DOCS_TAG = "0.153.0"


def _embedder(args: argparse.Namespace):
    from .embeddings import OpenAICompatEmbedder

    return OpenAICompatEmbedder(
        args.embed_model,
        os.environ.get("EMBED_BASE_URL", args.base_url),
        use_prefixes=not getattr(args, "no_prefixes", False),
    )


def _fetch(dest: Path) -> None:
    if dest.exists():
        return
    print(f"fetching FastAPI {DOCS_TAG} docs into {dest}", file=sys.stderr)
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--depth",
            "1",
            "--branch",
            DOCS_TAG,
            "--filter=blob:none",
            "--sparse",
            "https://github.com/fastapi/fastapi.git",
            str(dest),
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "docs/en/docs", "docs_src"], check=True)


def cmd_ingest(args: argparse.Namespace) -> int:
    from .chunking import chunk_pages
    from .corpus import load_pages
    from .index import Index

    _fetch(Path(args.docs))
    t0 = time.perf_counter()
    pages = load_pages(args.docs)
    chunks = chunk_pages(pages, args.chunker)
    print(f"{len(pages)} pages -> {len(chunks)} {args.chunker} chunks; embedding...", file=sys.stderr)
    Index.build(
        args.index,
        chunks,
        _embedder(args),
        {"corpus": f"fastapi {DOCS_TAG}", "chunker": args.chunker, "pages": str(len(pages))},
    )
    print(f"built {args.index} in {time.perf_counter() - t0:.1f}s")
    return 0


def _retriever(args: argparse.Namespace):
    from .index import Index
    from .retrieval import CrossEncoderReranker, Retriever

    reranker = None if args.no_rerank else CrossEncoderReranker()
    return Retriever(Index(args.index), _embedder(args), reranker, mode=args.mode)


def cmd_search(args: argparse.Namespace) -> int:
    r = _retriever(args).retrieve(args.question, k=args.k)
    for i, h in enumerate(r.hits, start=1):
        print(f"[{i}] {h.score:7.3f}  {h.chunk.url}\n     {h.chunk.title} > {h.chunk.heading}")
    print(json.dumps({k: round(v, 1) for k, v in r.timings_ms.items()}))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from .generate import Generator

    gen = Generator(_retriever(args), base_url=args.base_url, model=args.model)
    ans = gen.answer(args.question)
    print(ans.text)
    for c in ans.citations:
        print(f"  [{c['n']}] {c['url']}")
    print(json.dumps({"abstained": ans.abstained, **{k: round(v, 1) for k, v in ans.timings_ms.items()}}))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app
    from .generate import Generator

    app = create_app(Generator(_retriever(args), base_url=args.base_url, model=args.model))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag", description=__doc__)
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    p.add_argument("--embed-model", default="nomic-embed-text")
    sub = p.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="fetch (if needed), chunk and embed the docs")
    ing.add_argument("--docs", default="data/fastapi")
    ing.add_argument("--chunker", choices=["section", "fixed"], default="section")
    ing.add_argument("--no-prefixes", action="store_true", help="embed without nomic task prefixes")

    for name, fn in (("search", cmd_search), ("ask", cmd_ask), ("serve", cmd_serve)):
        sp = sub.add_parser(name)
        if name != "serve":
            sp.add_argument("question")
        sp.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
        sp.add_argument("--no-rerank", action="store_true")
        sp.add_argument("-k", type=int, default=5)
        sp.add_argument("--model", default=os.environ.get("LLM_MODEL", "llama3.2"))
        sp.add_argument("--host", default="127.0.0.1")
        sp.add_argument("--port", type=int, default=8090)
        sp.set_defaults(fn=fn)
    ing.set_defaults(fn=cmd_ingest)

    args = p.parse_args(argv)
    from .telemetry import configure

    if configure("rag-engine") is not None:
        print(f"tracing to {os.environ['OTEL_EXPORTER_OTLP_ENDPOINT']}", file=sys.stderr)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
