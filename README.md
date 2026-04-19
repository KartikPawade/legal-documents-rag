# Legal Multi-Agent RAG

Production-grade Retrieval-Augmented Generation over US securities-law briefs, opinions, and complaints. See `SPEC.md` for the authoritative design document.

## Quickstart

```bash
# 1. Start infra
docker compose up -d qdrant postgres

# 2. Install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 3. Configure
cp .env.example .env
# Pick ONE LLM provider:
#   Anthropic (default) — set ANTHROPIC_API_KEY.
#   OpenAI              — set OPENAI_API_KEY and LEGAL_RAG__LLM__PROVIDER=openai.
# Embeddings:
#   Voyage (voyage-law-2, legal-tuned, recommended) — set VOYAGE_API_KEY.
#   OpenAI (text-embedding-3-large, generic) — set LEGAL_RAG__EMBEDDING__PROVIDER=openai.
# Optional: COHERE_API_KEY for rerank-3 (otherwise the noop reranker is used).

# 4. Ingest a corpus
legal-rag-ingest --input data/raw/ --collection legal_chunks_v1

# 5. Run the service
uvicorn legal_rag.app:app --reload --port 8080

# 6. Ask a question
curl -X POST http://localhost:8080/query \
  -H "x-api-key: dev-key-change-me" \
  -H "content-type: application/json" \
  -d '{"question": "What is the holding of Basic v. Levinson?"}'
```

## Architecture

Three tiers — ingestion, retrieval, agent orchestration — communicate only through the frozen Pydantic types in `legal_rag/domain/models.py`. No tier imports another tier's internals. See `SPEC.md` sections 3–6 for the rationale.

```
legal_rag/
├── config.py              # pydantic-settings, @lru_cache accessor
├── app.py                 # FastAPI surface
├── domain/                # frozen pydantic models + enums (NO framework deps)
├── ingestion/             # parsers/segmenters/enricher/chunker/pipeline
│   ├── parsers/           # one file per format (pdf, docx, html, md, epub, url)
│   └── segmenters/        # one file per schema (brief, opinion, complaint, ...)
├── embeddings/            # Voyage voyage-law-2 client
├── storage/               # Qdrant, Postgres, NetworkX citation graph
├── retrieval/             # protocols, hybrid + rrf + rerank, router
├── agents/                # state, tools, planner (DeepAgent), sub-agents, verifier
├── orchestration/         # LangGraph assembly + nodes
├── prompts/               # all prompts, versioned, in one file
├── guardrails/            # input + output guardrails as graph nodes
└── evaluation/            # RAGAS harness + custom metrics (CLI entrypoint)
```

## Extension points

- **New format.** Add `legal_rag/ingestion/parsers/<fmt>_parser.py` implementing `Parser`, register the MIME type.
- **New schema.** Add `legal_rag/ingestion/segmenters/<schema>_segmenter.py` with `applies_when(raw_doc)` gate.
- **New sub-agent.** Add dict entry to `legal_rag/agents/sub_agents.py`; no graph topology change.
- **New retrieval strategy.** Add tool in `legal_rag/agents/tools.py`, update router rule in `legal_rag/retrieval/router.py`.
- **New LLM provider.** Edit `legal_rag/llm.get_chat_model`; every call site goes through this factory. Setting `LEGAL_RAG__LLM__PROVIDER=openai` (or `anthropic`) swaps all four roles (planner / worker / verifier / guardrail) without code changes.
- **New embedding provider.** Add `legal_rag/embeddings/<provider>_embedder.py` and extend `get_embedder()`.

The extensibility test: adding DOCX ingestion should take < 1 day and touch < 5 files.

## Provider tradeoffs

| Role | Anthropic (SPEC default) | OpenAI |
|---|---|---|
| Planner | `claude-opus-4-7` | `gpt-4.1` |
| Worker / Verifier | `claude-sonnet-4-6` | `gpt-4.1-mini` |
| Guardrail / Triage | `claude-haiku-4-5` | `gpt-4.1-nano` |
| Embeddings (prod) | Voyage `voyage-law-2` (1024d, legal-tuned) | OpenAI `text-embedding-3-large` (3072d, generic) |

Legal-tuned embeddings matter for retrieval precision on case law — prefer Voyage when a key is available; OpenAI is a workable fallback.

## Quality gates

Targets (from `SPEC.md` §10):
- Faithfulness ≥ 0.90
- Context recall ≥ 0.80
- Citation accuracy ≥ 0.95
- Refusal accuracy on unanswerable ≥ 0.95
- Party attribution accuracy ≥ 0.95
- p50 end-to-end ≤ 8 s, p95 ≤ 20 s

Run `legal-rag-eval --set gold` locally; CI runs it on every PR.

## Development

```bash
ruff check . && ruff format --check .
mypy legal_rag
pytest -q
```
