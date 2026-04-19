"""FastAPI service.

Endpoints:
- ``POST /query``: ask a question. Auth via ``x-api-key`` header.
- ``POST /ingest``: admin-only, accepts a PDF file or a path on the server.
- ``GET  /healthz``: liveness.
- ``GET  /metrics``: Prometheus exposition format.
- ``DELETE /documents/{doc_id}``: delete across Qdrant + Postgres + graph.

Request shape is Pydantic-validated; response carries claims + per-claim
chunk_id citations + source document metadata.
"""

from __future__ import annotations

import logging
import mimetypes
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from legal_rag.config import get_settings
from legal_rag.embeddings import get_embedder
from legal_rag.ingestion.pipeline import IngestionPipeline
from legal_rag.ingestion.sources import FileSource, InMemorySource
from legal_rag.orchestration import build_graph
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.reranker import default_reranker
from legal_rag.storage import InMemoryCitationGraph, PostgresDocumentStore, QdrantChunkStore

log = logging.getLogger(__name__)

_QUERY_COUNTER = Counter(
    "legal_rag_queries_total", "Total queries served", ["outcome"]
)
_QUERY_LATENCY = Histogram(
    "legal_rag_query_latency_seconds", "End-to-end query latency (s)"
)
_INGEST_COUNTER = Counter(
    "legal_rag_ingest_total", "Documents ingested", ["outcome"]
)


# --- API schemas -------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = None


class ClaimOut(BaseModel):
    text: str
    supporting_chunk_ids: list[str]


class SourceOut(BaseModel):
    chunk_id: str
    doc_id: str
    case_name: str | None = None
    doc_type: str
    party_role: str
    section_path: list[str]
    page_start: int
    page_end: int
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    query_kind: str
    refusal: bool
    refusal_reason: str | None = None
    summary: str = ""
    claims: list[ClaimOut]
    sources: list[SourceOut]
    verification_outcome: str
    trace_id: str


class IngestResponse(BaseModel):
    doc_id: str | None
    passed: bool
    warnings: list[str]


# --- auth ------------------------------------------------------------


async def require_api_key(x_api_key: str = Header(None, alias="x-api-key")) -> None:
    expected = get_settings().service.api_key.get_secret_value()
    if not x_api_key or x_api_key != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_api_key")


# --- lifespan --------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("legal_rag_starting")
    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    graph = InMemoryCitationGraph()
    # In-process graph is empty on startup; hydrate from the Postgres
    # ``citations`` JSONB columns so lever 1 (graph-expansion retrieval) has
    # edges to walk.
    edges_loaded = await graph.hydrate_from_postgres(postgres)
    log.info("citation_graph_hydrated", extra={"edges": edges_loaded})
    embedder = get_embedder()
    reranker = default_reranker()
    from legal_rag.retrieval.parent_expander import ParentExpander
    retriever = HybridRetriever(
        vector_store=qdrant,
        embedder=embedder,
        reranker=reranker,
        parent_expander=ParentExpander(postgres=postgres),
    )

    # Load corpus anchors once at startup so the retrieval layer can resolve
    # question-level entity mentions without a Postgres round-trip per query.
    from legal_rag.retrieval.anchors import DocAnchor

    raw_anchors = await postgres.list_doc_anchors()
    anchors = [DocAnchor(**a) for a in raw_anchors]

    app.state.deps = {
        "qdrant": qdrant,
        "postgres": postgres,
        "graph": graph,
        "embedder": embedder,
        "retriever": retriever,
        "anchors": anchors,
    }
    app.state.graph_runtime = build_graph()
    app.state.ingestion_pipeline = IngestionPipeline(
        embedder=embedder, qdrant=qdrant, postgres=postgres, graph=graph
    )
    yield
    log.info("legal_rag_stopping")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="legal-rag", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.service.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
    async def query(req: QueryRequest, request: Request) -> QueryResponse:
        trace_id = str(uuid.uuid4())
        deps = request.app.state.deps
        runtime = request.app.state.graph_runtime
        config = {
            "configurable": {
                "deps": deps,
                "thread_id": req.thread_id or trace_id,
            }
        }
        with _QUERY_LATENCY.time():
            final_state = await runtime.ainvoke(
                {"question": req.question, "trace_id": trace_id}, config=config
            )
        return _format_response(final_state, trace_id)

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
    async def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:
        pipeline: IngestionPipeline = request.app.state.ingestion_pipeline
        data = await file.read()
        mt = file.content_type or (mimetypes.guess_type(file.filename or "")[0] or "application/octet-stream")
        source = InMemorySource(data=data, mime_type=mt, name=file.filename or "upload")
        try:
            report = await pipeline.ingest_one(source)
            _INGEST_COUNTER.labels(outcome="ok").inc()
            return IngestResponse(
                doc_id=report.doc_id,
                passed=report.passes_minimums(),
                warnings=list(report.warnings),
            )
        except Exception as exc:  # noqa: BLE001
            _INGEST_COUNTER.labels(outcome="fail").inc()
            log.exception("ingest_failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.delete("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
    async def delete_doc(doc_id: str, request: Request) -> dict[str, str]:
        deps = request.app.state.deps
        await deps["qdrant"].delete_by_doc_id(doc_id)
        await deps["postgres"].delete_document(doc_id)
        # NetworkX: remove the node if present.
        try:
            deps["graph"]._g.remove_node(doc_id)
        except Exception:  # noqa: BLE001
            pass
        return {"deleted": doc_id}

    return app


def _format_response(state: dict, trace_id: str) -> QueryResponse:
    synth = state.get("synth")
    classified = state.get("classified")
    verification = state.get("verification")
    refusal_verdict = state.get("refusal")
    refusal_reason = state.get("refusal_reason")

    kind = classified.kind.value if classified else "factual"

    if refusal_verdict or (synth and synth.refusal):
        outcome = "refused"
        _QUERY_COUNTER.labels(outcome=outcome).inc()
        return QueryResponse(
            question=state.get("question", ""),
            query_kind=kind,
            refusal=True,
            refusal_reason=refusal_reason or (synth.refusal_reason if synth else None),
            summary="",
            claims=[],
            sources=[],
            verification_outcome=verification.outcome.value if verification else "unanswerable",
            trace_id=trace_id,
        )

    sources: list[SourceOut] = []
    evidence = state.get("evidence", [])
    for rc in evidence:
        sources.append(
            SourceOut(
                chunk_id=rc.chunk.chunk_id,
                doc_id=rc.chunk.doc_id,
                case_name=rc.chunk.metadata.case_name,
                doc_type=rc.chunk.metadata.doc_type.value,
                party_role=rc.chunk.metadata.party_role.value,
                section_path=list(rc.chunk.section_path),
                page_start=rc.chunk.page_start,
                page_end=rc.chunk.page_end,
                excerpt=rc.chunk.text[:400],
            )
        )

    claims = [
        ClaimOut(text=c.text, supporting_chunk_ids=list(c.supporting_chunk_ids))
        for c in (synth.claims if synth else ())
    ]
    outcome = "answered"
    _QUERY_COUNTER.labels(outcome=outcome).inc()
    return QueryResponse(
        question=state.get("question", ""),
        query_kind=kind,
        refusal=False,
        summary=synth.summary if synth else "",
        claims=claims,
        sources=sources,
        verification_outcome=verification.outcome.value if verification else "grounded",
        trace_id=trace_id,
    )


app = create_app()
