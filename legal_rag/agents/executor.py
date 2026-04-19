"""Parallel sub-query executor.

Consumes a :class:`QueryPlan` and fans out one retrieval call per
:class:`SubQuery`, running them concurrently. Each sub-agent receives:

  * its own ``SubQuery.text`` (NOT the original question) — so the embedder
    sees the focused question.
  * ``RetrievalFilters`` constructed from the sub-query's scoping hints
    (``case_name``, ``party_role``, ``doc_type``, ``section_path_prefix``).

Failures on one sub-query do not poison the batch: they're logged and
skipped. Evidence from surviving sub-queries is merged via
``merge_retrieved`` (dedupe by chunk_id, highest score wins).

Graph-aware strategies (``multi_hop`` / ``aggregative``) delegate to the
existing sub_agents helpers so we don't reimplement citation walks here.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from legal_rag.domain import (
    ClassifiedQuery,
    DocumentType,
    PartyRole,
    QueryKind,
    QueryPlan,
    RetrievedChunk,
    SubQuery,
)
from legal_rag.domain.models import (
    RetrievalFilters,
    RetrievalPlan,
    merge_retrieved,
)
from legal_rag.domain.enums import RetrievalStrategy
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.anchors import DocAnchor
from legal_rag.storage.citation_graph import InMemoryCitationGraph

log = logging.getLogger(__name__)


@dataclass
class SubQueryResult:
    """Per-sub-query outcome — useful for tracing / debugging."""

    sub_query: SubQuery
    chunks: list[RetrievedChunk]
    error: str | None = None


async def execute_plan(
    *,
    plan: QueryPlan,
    classified: ClassifiedQuery,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
) -> tuple[list[RetrievedChunk], list[SubQueryResult]]:
    """Run every sub-query in parallel. Return (merged_evidence, per_sq_results).

    ``merged_evidence`` is deduped by chunk_id (best score wins). Callers that
    need per-sub-query provenance can inspect ``per_sq_results``.
    """
    if not plan.sub_queries:
        return [], []

    tasks = [
        _run_subquery(sq, classified, retriever, graph, anchors)
        for sq in plan.sub_queries
    ]
    per_sq: list[SubQueryResult] = await asyncio.gather(*tasks)

    merged: list[RetrievedChunk] = []
    for r in per_sq:
        if r.chunks:
            merged = merge_retrieved(merged, r.chunks)

    log.info(
        "executor_done",
        extra={
            "n_sub": len(per_sq),
            "per_sq_counts": [len(r.chunks) for r in per_sq],
            "errors": [r.error for r in per_sq if r.error],
            "merged_total": len(merged),
        },
    )
    return merged, per_sq


async def _run_subquery(
    sq: SubQuery,
    classified: ClassifiedQuery,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
) -> SubQueryResult:
    try:
        if sq.strategy == "multi_hop":
            chunks = await _run_multi_hop(sq, classified, retriever, graph, anchors)
        elif sq.strategy == "aggregative":
            chunks = await _run_aggregative(sq, classified, retriever, graph, anchors)
        else:
            chunks = await _run_hybrid(sq, retriever)
        return SubQueryResult(sub_query=sq, chunks=chunks)
    except Exception as exc:  # noqa: BLE001 — one bad sub-query shouldn't fail the plan
        log.exception("subquery_failed", extra={"text": sq.text[:80]})
        return SubQueryResult(sub_query=sq, chunks=[], error=str(exc))


async def _run_hybrid(sq: SubQuery, retriever: HybridRetriever) -> list[RetrievedChunk]:
    filters = _filters_from_subquery(sq)
    return await retriever.retrieve_hybrid(sq.text, filters, top_k=sq.top_k)


async def _run_multi_hop(
    sq: SubQuery,
    classified: ClassifiedQuery,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
) -> list[RetrievedChunk]:
    """Delegate to the existing multi_hop sub-agent.

    Re-use the sub_agents helper so citation-graph walks stay in one place.
    """
    from legal_rag.agents.sub_agents import multi_hop_sub_agent

    # Build a ClassifiedQuery scoped to this sub-query's text so anchors
    # extracted downstream target the sub-question, not the original ask.
    scoped = classified.model_copy(update={
        "text": sq.text,
        "kind": QueryKind.MULTI_HOP,
        "case_names": (sq.case_name,) if sq.case_name else classified.case_names,
    })
    plan = RetrievalPlan(
        strategy=RetrievalStrategy.HYBRID_PLUS_GRAPH,
        filters=_filters_from_subquery(sq),
        top_k=sq.top_k,
    )
    return await multi_hop_sub_agent(
        query=scoped, plan=plan, retriever=retriever,
        graph=graph, anchors=anchors,
    )


async def _run_aggregative(
    sq: SubQuery,
    classified: ClassifiedQuery,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
) -> list[RetrievedChunk]:
    from legal_rag.agents.sub_agents import aggregative_sub_agent

    scoped = classified.model_copy(update={
        "text": sq.text,
        "kind": QueryKind.AGGREGATIVE,
    })
    plan = RetrievalPlan(
        strategy=RetrievalStrategy.HYBRID,
        filters=_filters_from_subquery(sq),
        top_k=max(sq.top_k, 10),
    )
    return await aggregative_sub_agent(
        query=scoped, plan=plan, retriever=retriever,
        graph=graph, anchors=anchors,
    )


def _filters_from_subquery(sq: SubQuery) -> RetrievalFilters:
    party_roles = (sq.party_role,) if sq.party_role else None
    case_names = (sq.case_name,) if sq.case_name else None
    doc_types = (sq.doc_type,) if sq.doc_type else None
    return RetrievalFilters(
        party_roles=party_roles,
        case_names=case_names,
        doc_types=doc_types,
        section_path_prefix=sq.section_path_prefix,
    )
