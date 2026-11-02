# rag-engine

Question answering over the FastAPI documentation, with cited answers and deep links into the
docs. It declines when the docs don't cover the question. Every design choice in the pipeline
was measured against 72 hand-labelled questions before being kept.

```bash
$ uv run rag ask "How do I detect that a WebSocket client disconnected?"
You can detect that a WebSocket client disconnected by catching the `WebSocketDisconnect`
exception, as shown in [1] [2]. Here's an example: ...        # (answer shortened)
  [1] https://fastapi.tiangolo.com/advanced/websockets/#handling-disconnections-and-multiple-clients

$ uv run rag ask "What is the capital of Australia?"
I couldn't find this in the FastAPI documentation.       # 0.6 s: refused before calling the LLM
```

Everything runs locally: nomic-embed-text and llama3.2 through Ollama, plus a 22M-parameter
ONNX cross-encoder on the CPU. No API keys are needed.

## Results

### What each retrieval choice is worth

64 questions written by hand, each mapped to the documentation section(s) that answer it.
Many are phrased as a user would ask ("my React frontend on localhost:3000 gets blocked"),
not with the docs' own headings. A retrieved chunk counts as relevant when it covers at least
half of a gold section, so fixed-size and section chunks are judged on equal terms.
Source: [`scripts/bench_retrieval.py`](scripts/bench_retrieval.py) →
[`results/retrieval.json`](results/retrieval.json).

| Chunking · retrieval | hit@1 | hit@5 | hit@10 | MRR@10 (95% CI) | p50 latency |
|---|---:|---:|---:|---|---:|
| fixed 1000-char windows · BM25 | 0.38 | 0.72 | 0.81 | 0.53 [0.44, 0.63] | 2 ms |
| fixed · dense | 0.45 | 0.84 | 0.94 | 0.61 [0.52, 0.70] | 13 ms |
| fixed · hybrid (RRF) | 0.52 | 0.84 | 0.92 | 0.67 [0.57, 0.76] | 17 ms |
| section · BM25 | 0.42 | 0.83 | 0.86 | 0.57 [0.47, 0.67] | 2 ms |
| section · dense, without nomic task prefixes | 0.56 | 0.81 | 0.89 | 0.67 [0.58, 0.77] | 13 ms |
| section · dense | 0.58 | 0.88 | 0.92 | 0.71 [0.61, 0.80] | 14 ms |
| section · hybrid (RRF) | 0.56 | 0.86 | 0.92 | 0.69 [0.59, 0.78] | 16 ms |
| fixed · hybrid + cross-encoder rerank | 0.58 | 0.92 | 0.98 | 0.73 [0.65, 0.81] | 507 ms |
| **section · hybrid + cross-encoder rerank** | **0.64** | **0.97** | **0.98** | **0.77** [0.69, 0.85] | 738 ms |

Paired comparisons (exact McNemar on hit@5, same 64 questions):

| Change | Questions gained / lost in the top 5 | p |
|---|---:|---:|
| **+ cross-encoder rerank** (section · hybrid) | **+8 / −1** | **0.039** |
| nomic task prefixes on vs off | +5 / −1 | 0.22 |
| hybrid vs BM25 alone | +6 / −4 | 0.75 |
| section chunks vs fixed windows (both hybrid) | +3 / −2 | 1.0 |
| hybrid vs dense alone | +4 / −5 | 1.0 |

What this says:

- **The reranker is the one change that clearly paid for itself.** It is the only significant
  improvement, taking the gold section into the top 5 for 97% of questions. It costs about
  0.7 s per query on a laptop CPU, which is small next to generation (2–4 s).
- **Hybrid search did not beat dense search here**, despite being the standard recommendation.
  These questions are mostly paraphrases, where keyword overlap helps little. On a corpus full
  of identifiers or error codes the result could differ, and that is the reason to measure.
- **The nomic prefixes and section-aware chunking point the right way but aren't significant on
  64 questions.** Section chunks are kept anyway for another reason: each one carries a
  `#anchor`, so citations deep-link to the exact section instead of the top of a long page.

### End-to-end answers (llama3.2, 3B)

[`scripts/bench_answers.py`](scripts/bench_answers.py) →
[`results/answers_llama3.2.json`](results/answers_llama3.2.json): every answer, its citations,
and why it was declined.

| | Result |
|---|---|
| Out-of-scope questions declined (Django migrations, Celery beat, Terraform, the capital of Australia, ...) | **8 / 8**: 3 by the retrieval gate before any LLM call, 5 by the model |
| Answerable questions answered | 59 / 64 |
| Answers containing the key fact from the gold section (`lifespan`, `compare_digest`, ...) | 52 / 60 (a lower bound: one correct answer wrote "response model" for `response_model`) |
| Answers with at least one citation | 45 / 59 |
| Answers citing a gold section | 36 / 59 |
| Latency p50 (retrieve + rerank + generate) | 3.8 s |

**Retrieval is no longer the bottleneck; the 3B generator is.** The right section was in the
top 5 for 97% of questions, yet llama3.2 wrongly declined 5 answerable questions, left out
citations in about a quarter of its answers despite explicit instructions, answered one
question from the wrong source, and returned a bare "[1]" for another. (In early manual tries it
also ignored the citation rule when it appeared only in the system prompt, so the rule is now
repeated after the question too.) The next lever is a larger generator: point
`LLM_MODEL` at a 14B model or, through llm-gateway, at a hosted one, and rerun the same benchmark.

### How declining works, and why there are two gates

The reranker's top score is a natural "is any of this relevant?" signal, and the benchmark
records it for every question:

| Refuse when the top score is below | Answerable questions wrongly refused | Out-of-scope questions let through |
|---:|---:|---:|
| −6 | 0 | 6 / 8 |
| **−4** (used) | **0** | 5 / 8 |
| −1 | 3 | 4 / 8 |
| +1 | 11 | 0 / 8 |

No threshold separates the two groups. "How do I configure FastAPI's built-in rate limiter?"
(there isn't one) scores +0.92, higher than many real questions, because it is on topic. So
the score is used only as a cheap first gate at −4, where it never refused a real question.
The model is the second gate: it must answer from the numbered sources or reply `NOT_IN_DOCS`.

### Evaluation hygiene

- One gold label was too narrow: for "run several worker processes", the
  `server-workers/#recap` section literally says "use the `--workers` CLI option". I added it
  after inspecting the misses, and the table above is the rerun.
- The two remaining retrieval misses are genuine. "Return 201 Created" ranks pages that change
  status codes dynamically above the basic `status_code=201` section. "Split my app across
  several files" ranks the testing page above *Bigger Applications*.
- Questions were written from the section text, not from what the system returned, and the
  out-of-scope topics were checked to be absent from the corpus.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
      R[FastAPI repo<br/>pinned 0.153.0] --> C[clean Markdown<br/>inline code includes,<br/>admonitions, anchors]
      C --> K[section chunks<br/>heading path + deep link]
      K --> E[nomic-embed-text<br/>search_document:]
      K --> F[(SQLite FTS5<br/>BM25)]
      E --> V[(float32 vectors)]
    end
    subgraph Query
      Q[question] --> B[BM25 top 30]
      Q --> D[dense top 30]
      B --> RRF[reciprocal<br/>rank fusion]
      D --> RRF
      RRF --> X[cross-encoder<br/>rerank → top 5]
      X --> G1{top score<br/>≥ −4?}
      G1 -- no --> A0[decline]
      G1 -- yes --> L[LLM with numbered sources]
      L --> G2{NOT_IN_DOCS?}
      G2 -- yes --> A0
      G2 -- no --> A1[answer + citations]
    end
    F -.-> B
    V -.-> D
```

- **Corpus**: the English docs of FastAPI 0.153.0. Inlining the `{* docs_src/... *}` include
  directives (with their `ln[...]` line ranges) matters: most code examples live in separate
  files, and without them the index would be missing the code that answers "how do I" questions.
  Release notes are excluded; they are huge and chronological and would crowd out the guides.
- **Index**: one SQLite file holds the chunks, an FTS5 BM25 index (title and heading weighted
  4× and 2× over body), and float32 vectors. The 1,161 × 768 matrix is 3.5 MB, so exact search
  takes under a millisecond and an approximate index would only add moving parts.
- **Fusion**: reciprocal rank fusion (k = 60) uses ranks only, so BM25 scores and cosine
  similarities never need to be calibrated against each other.

## Running it

```bash
uv sync
uv run rag ingest                      # clones the pinned docs and builds data/index.db (~20 s)
uv run rag search "upload several files"            # retrieval only, with per-stage timings
uv run rag ask "How do I hash user passwords?"
uv run rag serve --port 8090           # POST /ask, GET /search, GET /health

docker compose up --build              # same API in a container; Ollama stays on the host
```

`LLM_BASE_URL`, `EMBED_BASE_URL` and `LLM_MODEL` select the endpoints. Any OpenAI-compatible
server works, including llm-gateway (a separate repo) for caching, fallback and per-request
cost. The `/ask` response is plain JSON (`answer`, `citations`, `abstained`, `timings_ms`), so
llm-eval-lab can evaluate it as an HTTP target.

The project pins a native arm64 interpreter (`.python-version`), because ONNX Runtime has no
wheels for x86_64 macOS. Intel Python running under Rosetta on an Apple Silicon Mac would fail
to install it.

```bash
uv run pytest -q          # 23 tests, offline: synthetic docs repo, hash embedder, mocked LLM, in-memory spans
uv run python scripts/bench_retrieval.py     # ~3 min, no LLM
uv run python scripts/bench_answers.py       # ~5 min with llama3.2
```

## Tracing

With `OTEL_EXPORTER_OTLP_ENDPOINT` set, each question becomes one trace: `rag.answer` with the
outcome (abstained, reason, citations), `rag.retrieve` with a child per stage (`bm25`,
`embed_query`, `dense`, `rerank`) and the top rerank score, and `rag.generate` with the model
and token counts. The LLM and embedding calls carry a W3C `traceparent`, so behind llm-gateway
(a separate repo) the gateway's routing and upstream spans nest under them, and `/ask` returns
the `trace_id`. A real one, through the gateway to llama3.2, as printed from Jaeger:

```
rag.answer                                        7270 ms  [rag-engine]   abstained=False
  rag.retrieve                                    1492 ms  [rag-engine]   hits=5 top_score=3.49
    rag.bm25                                         3 ms  [rag-engine]
    rag.embed_query                                551 ms  [rag-engine]   model=embed
      POST /v1/embeddings                          547 ms  [llm-gateway]
        gateway.embeddings embed                   546 ms  [llm-gateway]  deployment=ollama/nomic-embed-text
          llm.embed ollama/nomic-embed-text        545 ms  [llm-gateway]
    rag.dense                                        1 ms  [rag-engine]
    rag.rerank                                     937 ms  [rag-engine]
  rag.generate                                    5778 ms  [rag-engine]   model=fast input_tokens=1199 output_tokens=300
    POST /v1/chat/completions                     5775 ms  [llm-gateway]
      gateway.chat fast                           5775 ms  [llm-gateway]  cache=miss deployment=ollama/llama3.2
        llm.chat ollama/llama3.2                  5774 ms  [llm-gateway]
```

Generation is 80% of the wait and the reranker 13%; the two vector searches are negligible. The
550 ms embedding call stands out against the 30 ms measured in the retrieval benchmark: Ollama
had just served a 14B model and was reloading the embedding model, which a per-call span shows
and an average hides. Tracing is a no-op when the variable is unset. Set `LLM_API_KEY` when the
endpoint is llm-gateway; Ollama ignores it.

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Relevance judged by span overlap with gold sections | Lets fixed and section chunkers be compared fairly; gold labels survive re-chunking | Labels are per section, so a correct answer in a different section counts as a miss (see the one label fix) |
| Cross-encoder rerank of the top 30 | The only change that significantly improved retrieval | +0.7 s CPU per query; the candidate pool caps recall at what hybrid finds |
| Two abstention gates | The score gate is free and never refused a real question at −4; the model gate catches on-topic questions the docs don't answer | A weak model also refuses some answerable questions (5 / 64 with llama3.2) |
| Citations repeated in the user turn, verified against real source numbers | Small models follow rules stated last more reliably; out-of-range `[n]` are dropped | Answers without citations are still returned, flagged `uncited` |
| SQLite + exact vector search | One file, zero services, sub-millisecond at this size | Past roughly 10⁶ chunks, move to pgvector or an ANN index |
| Docs pinned to a release tag | Reproducible index and benchmark | Re-run `ingest` and both benchmarks when upgrading |

## Project layout

```
src/rag_engine/
  corpus.py       MkDocs Markdown → clean text, include inlining, sections and anchors
  chunking.py     section-aware and fixed-window chunkers
  embeddings.py   OpenAI-compatible embeddings with nomic task prefixes; hash embedder for tests
  index.py        SQLite: chunks, FTS5 BM25, vectors
  retrieval.py    BM25, dense, RRF hybrid, cross-encoder rerank
  generate.py     grounded prompting, citation checking, two-gate abstention
  evaluate.py     span-based relevance, hit@k, MRR, bootstrap CI, McNemar
  api.py, cli.py  HTTP API and `rag` command
  telemetry.py    OpenTelemetry provider, server spans, traceparent injection
eval/questions.jsonl     64 answerable + 8 out-of-scope questions with gold sections and key facts
scripts/                 retrieval and end-to-end benchmarks
results/                 their outputs
```

## Limits

- One annotator wrote the questions and labels; 64 questions can detect large effects only
  (the reranker's), not the 2–5 point differences between the other choices.
- Generation quality was measured with a 3B local model only; a larger model is the obvious next run.
- English docs only; the other languages in the FastAPI repo are not indexed.
