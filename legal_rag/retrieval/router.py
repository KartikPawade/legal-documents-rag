"""Deterministic retrieval router.

``QueryKind -> RetrievalPlan``. No LLM calls, no I/O, no globals. If retrieval
behavior changes based on model temperature you cannot debug retrieval
regressions. Keep it deterministic.
"""

from __future__ import annotations

from legal_rag.domain import ClassifiedQuery, PartyRole, QueryKind, RetrievalStrategy
from legal_rag.domain.models import RetrievalFilters, RetrievalPlan
from legal_rag.retrieval.anchors import DocAnchor
from legal_rag.retrieval.case_resolver import resolve_case_names


def route(q: ClassifiedQuery, anchors: list[DocAnchor] | None = None) -> list[RetrievalPlan]:
    """Return one or more plans for a classified query.

    COMPARATIVE returns TWO plans — one per side — so the caller can fan out.
    """
    filters = _base_filters(q, anchors)

    if q.kind == QueryKind.COMPARATIVE:
        parties = q.parties_of_interest or (
            PartyRole.PETITIONER,
            PartyRole.RESPONDENT,
        )
        return [
            RetrievalPlan(
                strategy=RetrievalStrategy.HYBRID,
                filters=filters.model_copy(update={"party_roles": (party,)}),
                top_k=6,
            )
            for party in parties
        ]

    if q.kind == QueryKind.MULTI_HOP:
        return [
            RetrievalPlan(
                strategy=RetrievalStrategy.HYBRID_PLUS_GRAPH,
                filters=filters,
                top_k=6,
            )
        ]

    if q.kind == QueryKind.DEFINITIONAL:
        # Definitions are where sparse/BM42 wins: exact term matching on the
        # defined phrase. Dense + rerank is still useful for context.
        return [
            RetrievalPlan(
                strategy=RetrievalStrategy.HYBRID,
                filters=filters,
                top_k=6,
            )
        ]

    if q.kind == QueryKind.UNANSWERABLE:
        return [
            RetrievalPlan(
                strategy=RetrievalStrategy.SANITY_PROBE,
                filters=filters,
                top_k=3,
            )
        ]

    if q.kind == QueryKind.AGGREGATIVE:
        # Aggregation over the corpus — widen top_k, no filters by default.
        return [
            RetrievalPlan(
                strategy=RetrievalStrategy.HYBRID,
                filters=filters,
                top_k=20,
            )
        ]

    # FACTUAL, TEMPORAL
    return [
        RetrievalPlan(
            strategy=RetrievalStrategy.HYBRID,
            filters=filters,
            top_k=8,
        )
    ]


def _base_filters(
    q: ClassifiedQuery,
    anchors: list[DocAnchor] | None = None,
) -> RetrievalFilters:
    """Build a conservative filter set.

    ``case_names`` from the classifier are fuzzy-resolved against the corpus's
    canonical names via :func:`resolve_case_names`, then pushed as ``should``
    (soft-boost) conditions in Qdrant.  Mentions that don't reach the
    confidence threshold are silently dropped — a missing soft-boost is safer
    than a wrong hard-filter that excludes every relevant chunk.
    """
    roles = tuple(p for p in q.parties_of_interest if p != PartyRole.UNKNOWN)
    canonical_names = [a.case_name for a in (anchors or []) if a.case_name]
    resolved = resolve_case_names(q.case_names, canonical_names)
    return RetrievalFilters(
        party_roles=roles or None,
        case_names=resolved or None,
    )
