# Legal Multi-Agent RAG — Implementation Specification

> **How to use this document.** This is the authoritative prompt for any engineer or coding agent building this system. It is organized as: (1) what to build, (2) how the pieces must fit, (3) why each piece must be coded the way it is. Follow the *why* as closely as the *what* — the rationale is what keeps the system working as it grows.

---

## 1. Mission and scope

Build a production-grade Retrieval-Augmented Generation service over a corpus of legal documents. The initial corpus is US securities-law material — appellate and Supreme Court briefs, judicial opinions, and SEC enforcement complaints — but the system must be architected so that adding a new **format** (HTML, DOCX, Markdown, EPUB, web-scraped text, plain text, transcripts) or a new **domain schema** (contracts, regulations, academic papers, clinical notes) requires only a new adapter, not a rewrite.

The system answers natural-language questions from a user by:

1. Classifying the question (factual, definitional, comparative, multi-hop, temporal, aggregative, unanswerable).
2. Dispatching one or more specialist sub-agents to retrieve evidence.
3. Composing a grounded answer with inline citations to specific chunks.
4. Verifying the answer against the retrieved evidence before emitting it.
5. Refusing gracefully when the corpus does not contain the answer.

**Out of scope.** Document authoring. Legal advice (the system produces *summaries of what sources say*, never recommendations). Authenticated multi-tenant isolation beyond a single-corpus deployment (design for it, defer implementation).

**Quality bar.** On a held-out evaluation set, the system must achieve: faithfulness >= 0.90, context recall >= 0.80, refusal accuracy on unanswerable questions >= 0.95. These are the go/no-go numbers. Speed target: p50 end-to-end <= 8 seconds, p95 <= 20 seconds.

---

## 2. Non-negotiable technology commitments

Lock these in before writing code. They shape interfaces.

| Concern | Choice | Rationale |
|---|---|---|
| Orchestration | LangGraph | Explicit state, conditional routing, checkpointing, cycles for retry. |
| Agent loop | DeepAgents | Planning tool + virtual filesystem for context offload + sub-agent pattern. |
| LLMs | Claude via `langchain-anthropic` — Opus for planner, Sonnet for workers and verifier | Opus reasons well over multi-step plans; Sonnet is fast and accurate enough for focused sub-tasks. |
| Dense embeddings | Voyage `voyage-law-2` | Legal-tuned, measurably better than generic embeddings on legal passages. |
| Reranker | Cohere `rerank-3` (prod) or `BAAI/bge-reranker-v2-m3` (air-gapped) | Reranking is the single highest-ROI retrieval lever. |
| Vector DB | **Qdrant** | Push-down metadata filtering, native sparse+dense, self-hostable, honest async SDK. |
| Sparse | Qdrant sparse vectors (SPLADE or BM42) in prod; `rank_bm25` in dev | Same index for both paths; no separate service. |
| Authoritative doc store | PostgreSQL | Source of truth for document metadata and ingestion runs. Qdrant can be rebuilt from it. |
| Citation graph | NetworkX in-process (dev); Neo4j (prod, when graph queries become a bottleneck) | Start simple; the protocol is the same. |
| PDF parsing | `pdfplumber` primary + `PyMuPDF` for images/coords + `pypdf` for metadata + `rapidocr` OCR fallback | Hybrid gives layout awareness and handles scans. |
| Legal citation extraction | `eyecite` (Free Law Project) | Canonical, battle-tested on US reporters. |
| Other formats | `unstructured` for DOCX/HTML; `markdown-it-py` for MD; `ebooklib` for EPUB; `trafilatura` for web scrape | All feed into a common `RawDocument` type. |
| Config | `pydantic-settings` | Typed, env-driven, single source of truth. |
| Logging | `structlog` JSON output | Machine-readable traces. |
| Retries | `tenacity` | Exponential backoff on LLM and retrieval calls. |
| Service | FastAPI + `uvicorn` | Async-native, typed, OpenAPI out of the box. |
| Eval | RAGAS + a custom citation-accuracy metric | Industry-standard metrics + domain specific. |
| Guardrails | Classifier-based input filter + LLM verifier for output + Presidio for PII | Defense in depth; no single point of failure. |
| Observability | LangSmith tracing + OpenTelemetry spans + Prometheus metrics | Traces for debugging, spans for latency, metrics for dashboards. |

**Python 3.11+ minimum.** Full type hints. Pydantic v2 for all data models. Async by default for I/O.

---

See the full architecture sections in the project README and source tree. This file is the canonical reference; keep it in sync with decisions made in code.
