# Legal Multi-Agent RAG

A production-grade retrieval-augmented generation system over US securities-law
documents (SCOTUS opinions, petitioner/amicus briefs, district-court opinions,
SEC enforcement complaints). Built with **LangChain**, **LangGraph**, and a
**DeepAgents-style** plan-and-execute agent flow.

> Reference corpus (`data/raw/`) includes the Macquarie v. Moab Partners SCOTUS
> opinion, the Facebook v. Amalgamated Bank petitioners' + US-amicus briefs,
> the Last Atlantis v. AGS Specialist Partners district-court memorandum
> opinion, and an SEC enforcement complaint against Upright Financial.

---

## Table of contents

1. [Quickstart](#quickstart)
2. [Agent roles](#agent-roles)
3. [LangGraph flow](#langgraph-flow)
4. [DeepAgents-style plan/execute flow](#deepagents-style-planexecute-flow)
5. [Approach followed](#approach-followed)
6. [Repository layout](#repository-layout)
7. [Evaluation](#evaluation)
8. [Extension points](#extension-points)
9. [Provider choices & rate limiting](#provider-choices--rate-limiting)

---

## Quickstart

### Option A — Docker (recommended)

```bash
# 0. Set keys
cp .env.example .env   # fill ANTHROPIC_API_KEY or OPENAI_API_KEY,
                       # COHERE_API_KEY (rerank), optional VOYAGE_API_KEY

# 1. Bring up Qdrant + Postgres + API
docker compose --profile api up -d

# 2. Ingest the seed corpus from the API container
docker compose exec api python -m scripts.ingest_seed

# 3. Ask a question
curl -X POST http://localhost:8080/query \
  -H "content-type: application/json" \
  -d '{"question":"What did the Supreme Court hold in Macquarie about pure omissions?"}'
```

### Option B — Local dev

```bash
# 0. Start infra only
docker compose up -d qdrant postgres

# 1. Install (python 3.11+)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm   # required by unstructured

# 2. Configure (see above)
cp .env.example .env

# 3. Ingest
python -m scripts.ingest_seed

# 4. Try a query through the full agent graph
python main.py "What is the difference between a pure omission and a half-truth?"
```

---

## Agent roles

| Node (graph name) | Model tier | What it does |
|---|---|---|
| `input_guardrail` | Haiku | Fast regex + PII scan + LLM classification: allow / refuse_injection / refuse_pii / refuse_legal_advice / refuse_out_of_scope. |
| `classify` | Haiku | Tags the query with `QueryKind` (factual / definitional / comparative / multi_hop / aggregative / unanswerable / adversarial) plus hinted `case_names` and `parties_of_interest`. |
| `plan` (**decomposer**) | Opus | Sees the corpus directory (case_name + doc_type + party_role + SAC doc-summary per ingested doc) and decomposes the question into 1-4 focused `SubQuery` objects, each with filter hints. |
| `dispatch` (**executor**) | — | Spawns one async worker per `SubQuery` — `asyncio.gather` for parallelism. Each worker runs a scoped hybrid retrieval (dense + BM42 + RRF + Cohere rerank + parent-expand). Evidence is merged by `chunk_id`. |
| `synthesize` | Sonnet | Structured `SynthesizedAnswer` — `Claim(text, supporting_chunk_ids)` objects. Free-form prose is disallowed. |
| `verify` | Sonnet | Two-layer grounding check: (1) structural — every cited chunk_id must exist in retrieved evidence; (2) LLM — does each claim's text actually follow from the cited chunks? |
| `retry_bump` | — | On verifier fail, increments the retry counter and forwards verifier feedback to the next `synthesize` attempt. |
| `output_guardrail` | Haiku | Final PII / policy scan on the synthesized answer before it leaves the system. |

Orthogonal services used by the agent tier:

- **Parser** — `unstructured.io partition_pdf(strategy="fast")` classifies every span as Title / NarrativeText / Header / Footer / ListItem / Table so downstream stages get semantic element types instead of raw text.
- **Chunker** — parent/child (small-to-big) model. Each section yields one parent chunk (~900 tok) plus 3-5 child chunks (~250 tok) that point at the parent via `parent_chunk_id`. Children carry the dense vectors; parents are what the synthesizer sees.
- **SAC (Summary-Augmented Chunks)** — Haiku generates a 1-sentence doc summary at ingest; it is prepended to every chunk's `embed_text` so boilerplate-identical prose (same statute quoted by different briefs) embeds into distinct regions of the vector space.
- **Proposition extractor** — regex scan for HELD / We conclude / Question Presented / Accordingly sentences; each becomes a small proposition chunk (`is_proposition=True`) boosted at rerank.
- **Contextual retrieval (Anthropic)** — per-chunk LLM-generated context sentence prepended to `embed_text`.
- **Verifier** — structural check catches fabricated chunk_ids; LLM pass catches unsupported paraphrases.

---

## LangGraph flow

```
                              START
                                │
                                ▼
                       ┌─────────────────┐
                       │ input_guardrail │ regex + presidio + Haiku
                       └────────┬────────┘
                           allow│ refuse
                    ┌───────────┼────────────┐
                    ▼                        ▼
               ┌─────────┐             ┌──────────────┐
               │ classify │             │ emit_refusal │──► END
               └────┬────┘             └──────────────┘
                    ▼
               ┌─────────┐
               │  plan   │ decomposer — QueryPlan[sub_queries]
               └────┬────┘
                    ▼
               ┌──────────┐  parallel fan-out: one retrieve per sub-query
               │ dispatch │  (hybrid dense+sparse+RRF+rerank+parent-expand)
               └────┬─────┘
                    ▼
              ┌────────────┐
              │ synthesize │  structured claims
              └────┬───────┘
                   ▼
              ┌─────────┐    grounded    ┌──────────────────┐
              │  verify │───────────────►│ output_guardrail │──► emit ──► END
              └────┬────┘                └──────────────────┘
                   │
                   ├─ ungrounded + retries_left ──► retry_bump ──► plan
                   │
                   └─ unanswerable / no_retries ──► emit_refusal ──► END
```

All topology is in [`legal_rag/orchestration/graph.py`](legal_rag/orchestration/graph.py); node implementations in [`legal_rag/orchestration/nodes.py`](legal_rag/orchestration/nodes.py).

---

## DeepAgents-style plan/execute flow

The LangGraph topology above *hosts* a DeepAgents-style plan-and-execute flow
inside the `plan` and `dispatch` nodes:

1. **Plan** ([`agents/decomposer.py`](legal_rag/agents/decomposer.py))
   The planner LLM receives a directory of the ingested corpus (case names,
   doc types, party roles, short doc summaries) and returns a
   `QueryPlan(sub_queries=[...])`. Each `SubQuery` carries:
   - `text`: a **self-contained** question the retriever embeds directly.
   - `case_name`, `party_role`, `doc_type`, `section_path_prefix`: push-down
     filters scoping the retrieval to a specific document or party.
   - `strategy`: `"hybrid"` (default), `"multi_hop"` (citation-graph walk),
     or `"aggregative"` (corpus-wide + graph expansion).
   The planner is rule-guided by `DECOMPOSER_PROMPT` — e.g., *comparative
   question → one sub-query per party; cross-doc question → one sub-query
   per document; single-topic question → exactly one sub-query*.

2. **Execute** ([`agents/executor.py`](legal_rag/agents/executor.py))
   One coroutine per `SubQuery`, all launched via `asyncio.gather`. The
   hybrid retriever runs dense + BM42 + RRF fusion + Cohere rerank + parent
   expansion under each sub-query's filter scope. Failures are isolated —
   one bad sub-query doesn't poison the batch.

3. **Merge** — `merge_retrieved()` deduplicates by `chunk_id`, keeping the
   highest score per chunk.

4. **Synthesize + Verify** — the existing LangGraph nodes consume the merged
   evidence pool.

**Why we built our own instead of using the `deepagents` library:** we initially
wired `deepagents.create_deep_agent()` but found its sub-agent config
propagation (`ContextVar`, `evidence_collector`) unreliable for our fan-out
pattern, and the autonomous planner was more expensive than rewarding for
legal queries where the plan is usually short and well-structured. The
decomposer+executor above gives us the same plan → fan-out → merge shape
deterministically, with explicit filter scoping the library couldn't express.

---

## Approach followed

1. **Parsing with semantic element types.** `unstructured.partition_pdf`
   replaces pdfplumber. Header/Footer/PageBreak elements are stripped by
   *type*, not by fragile repeated-line heuristics. Title elements become
   section boundaries; ListItem elements become numbered-paragraph boundaries
   in complaints.

2. **Doc-type-aware segmentation.** A single `ElementSegmenter` dispatches
   on detected document type (SCOTUS opinion / district-court opinion /
   petitioner-brief / amicus-brief / SEC complaint / generic), with a strict
   `_LEGAL_HEADING_RE` whitelist so only genuine legal section headings
   (QUESTION PRESENTED, ARGUMENT, I. Factual Background, ¶17, …) become
   section boundaries.

3. **Parent/child chunking (small-to-big).** Each section emits one parent
   chunk (≈900 tokens) plus several children (≈250 tokens) that link to the
   parent via `parent_chunk_id`. Only children are dense-indexed in Qdrant;
   parents live in Postgres and are fetched via `ParentExpander` at retrieval
   time. Children provide precision; parents provide synthesis context.

4. **SAC + contextual retrieval + propositions.** Each doc gets an LLM-
   generated summary prepended to every chunk's `embed_text` (halves
   Document Retrieval Mismatch per Stanford research). Each chunk also gets
   an Anthropic-style 1-sentence context sentence. Load-bearing legal
   sentences (`HELD:`, `We conclude that...`) are extracted as separate
   proposition chunks flagged for reranker priors.

5. **Hybrid retrieval + parent expansion.** Dense vectors (OpenAI
   text-embedding-3-large or Voyage voyage-law-2) + BM42 sparse (fastembed)
   + RRF fusion + Cohere rerank-v3.5 + MMR diversification. The final
   step replaces every child hit with its parent chunk before passing to
   the synthesizer.

6. **Planner-tier filter enforcement.** `RetrievalFilters` are translated
   to Qdrant filters using **AND across fields, OR within a field** — a
   sub-query scoped to `party_role=amicus_for_respondent AND case_name=FOO`
   truly returns amicus chunks only, not petitioner chunks that happen to
   share the case name.

7. **Two-layer verifier + retry with feedback.** Structural pass catches
   fabricated `chunk_ids`; LLM pass catches unsupported paraphrases.
   Partial-fail claims are rescued (strip fake IDs, keep the claim if
   ≥1 valid citation remains). On full fail, the verifier's reasons are
   forwarded to the next synthesis attempt.

---

## Repository layout

```
legal-rag/
├── main.py                         # sample CLI entrypoint: ask one question
├── Dockerfile                      # API image
├── docker-compose.yml              # qdrant + postgres + api
├── pyproject.toml
├── .env.example
│
├── legal_rag/
│   ├── config.py                   # pydantic-settings (nested via LEGAL_RAG__<section>__<field>)
│   ├── app.py                      # FastAPI surface
│   ├── cli.py                      # `legal-rag {ingest|eval|serve}`
│   ├── llm.py                      # get_chat_model("planner"|"worker"|"verifier"|"guardrail")
│   │
│   ├── domain/                     # frozen Pydantic models, zero framework deps
│   │   ├── enums.py
│   │   └── models.py               # Chunk, SubQuery, QueryPlan, SynthesizedAnswer, ...
│   │
│   ├── ingestion/                  # production pipeline (single unified package)
│   │   ├── pipeline.py             # IngestionPipeline
│   │   ├── parser.py               # unstructured.partition_pdf wrapper
│   │   ├── segmenter.py            # ElementSegmenter
│   │   ├── chunker.py              # ParentChildChunker
│   │   ├── sac.py                  # doc_summary generation
│   │   ├── propositions.py         # HELD / we conclude extractor
│   │   ├── contextual.py           # Anthropic-style per-chunk context
│   │   ├── embed_text.py           # doc_summary | context | chunk_text
│   │   ├── triage.py               # LLM metadata classification
│   │   ├── footnote_linker.py
│   │   ├── enricher.py             # eyecite citations
│   │   ├── quality.py              # per-doc QualityReport
│   │   ├── sources.py              # FileSource / InMemorySource
│   │   ├── protocols.py            # DocumentSource / Parser / Segmenter
│   │   └── utils.py                # page-offset helpers
│   │
│   ├── embeddings/                 # Voyage + OpenAI clients (factory-selected)
│   ├── storage/                    # Qdrant (hybrid index), Postgres (chunks/docs), NetworkX citation graph
│   ├── retrieval/                  # HybridRetriever, ParentExpander, reranker, router, filters
│   ├── agents/                     # classifier, decomposer, executor, sub_agents, synthesizer, verifier
│   ├── orchestration/              # LangGraph assembly + nodes
│   ├── prompts/                    # all prompts (versioned), one module
│   ├── guardrails/
│   └── evaluation/                 # RAGAS harness + custom metrics (legal-rag-eval)
│
├── evals/
│   ├── gold.yaml                   # 39-question reference set
│   ├── gold_v2.yaml                # 10-question fast-iteration set
│   └── genuine.yaml                # 16 hand-crafted questions (ALL query kinds)
│
├── scripts/
│   ├── ingest_seed.py              # ingest everything under data/raw/
│   ├── trace_v2_queries.py         # trace classifier→planner→dispatch on 3 gold queries
│   ├── trace_single_doc_queries.py # retrieval precision sanity check (15 single-doc queries)
│   └── generate_eval_from_corpus.py
│
└── tests/                          # pytest; offline where possible
```

---

## Evaluation

Three eval sets ship with the repo:

| Set | Questions | Purpose |
|---|---|---|
| `evals/gold.yaml` | 39 | Full regression set |
| `evals/gold_v2.yaml` | 10 | Fast iteration (~2 min with RAGAS) |
| `evals/genuine.yaml` | 16 | Hand-crafted, every query kind represented |

Run locally:

```bash
# Internal metrics only (fast, deterministic)
python -m legal_rag.evaluation --set genuine

# With RAGAS (adds faithfulness / context_recall / answer_correctness)
python -m legal_rag.evaluation --set genuine --ragas
```

Latest `genuine.yaml` run (16 questions, after the clean-up commit):

| Internal metric | Score |
|---|---|
| citation_accuracy | **1.000** |
| must_contain_coverage | 0.875 |
| expected_docs_coverage | 0.875 |
| party_attribution_accuracy | 0.969 |
| refusal_accuracy | 0.812 |

**13/16** questions fully correct. The three misses are instructive:

- Two factual questions where the planner over-scoped the filter (`case_name`
  didn't match verbatim → zero evidence → defensive refusal).
- One unanswerable question where the synthesizer paraphrased Macquarie's
  holding as if it were Morrison v. National Australia Bank — the verifier's
  LLM pass agreed. This is the next fix on deck (subject-grounding check in
  the verifier).

---

## Extension points

- **New format.** Replace the `partition_pdf` call in `ingestion/parser.py`
  or branch on mime type.
- **New sub-agent strategy.** Add a branch in `agents/executor.py._run_subquery`
  and let the decomposer emit `strategy="<new>"`.
- **New LLM provider.** Edit `legal_rag/llm.get_chat_model`; every call site
  routes through this factory. Setting `LEGAL_RAG__LLM__PROVIDER=openai` (or
  `anthropic`) swaps all four roles (planner / worker / verifier / guardrail)
  without code changes.
- **New embedding provider.** Add `legal_rag/embeddings/<provider>_embedder.py`
  and extend `get_embedder()`.

---

## Provider choices & rate limiting

| Role | Anthropic (default) | OpenAI alternative |
|---|---|---|
| Planner | `claude-opus-4-7` | `gpt-4.1` |
| Worker / Verifier | `claude-sonnet-4-6` | `gpt-4.1-mini` |
| Guardrail / Triage / Decomposer-helper | `claude-haiku-4-5` | `gpt-4.1-nano` |
| Embeddings (prod) | Voyage `voyage-law-2` (legal-tuned) | OpenAI `text-embedding-3-large` |
| Reranker | Cohere `rerank-v3.5` | BGE fallback (local) |

### Rate limiting

- **Cohere free tier** caps reranking at 10 req/min. The retriever makes one
  rerank call per sub-query, so a 10-question eval with 2 sub-queries each
  needs pacing. The evaluation harness already backs off via the
  `tenacity`-wrapped client; if you hit `429` during a long eval run, lower
  `LEGAL_RAG__AGENT__MAX_RETRIES_ON_VERIFIER_FAIL=0`.

- **LLM providers.** The `get_chat_model` factory returns a LangChain chat
  model that respects `max_retries` and backoff. `legal_rag/llm.py` sets a
  sensible default (5 retries with exponential backoff on 429/5xx only —
  4xx auth errors fail fast). For Anthropic/OpenAI free tiers, throttle
  sub-agent fan-out via `_CONCURRENCY` in `agents/contextual.py` (default 6).

- **OpenAI embeddings.** Batched at `embedding.batch_size=64`. The ingestion
  pipeline embeds only indexable chunks (children + standalone parents), not
  parents-with-children, which halves the call count on long opinions.

- **Free alternatives.** Groq (LLaMA-3.3-70B), Gemini Flash, and OpenRouter
  models all slot into the factory by setting `LEGAL_RAG__LLM__PROVIDER` and
  adding the matching `*_API_KEY` env var. The graph topology and prompts are
  provider-agnostic.