"""Deterministic retrieval router.

``QueryKind -> RetrievalPlan``. No LLM calls, no I/O, no globals. If retrieval
behavior changes based on model temperature you cannot debug retrieval
regressions. Keep it deterministic.
"""

from __future__ import annotations

from legal_rag.domain import ClassifiedQuery, PartyRole, QueryKind, RetrievalStrategy
from legal_rag.domain.models import RetrievalFilters, RetrievalPlan


def route(q: ClassifiedQuery) -> list[RetrievalPlan]:
    """Return one or more plans for a classified query.

    COMPARATIVE returns TWO plans — one per side — so the caller can fan out.
    """
    filters = _base_filters(q)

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


def _base_filters(q: ClassifiedQuery) -> RetrievalFilters:
    """Build a conservative filter set.

    Notes:
    * ``PartyRole.UNKNOWN`` is dropped — classifiers sometimes emit it
      literally, and it would exclude every doc with a confidently tagged
      party.
    * ``case_names`` are intentionally NOT pushed to the filter. Qdrant uses
      exact keyword match on the ``case_name`` payload index; classifier
      output like "Macquarie" will never match the canonical uppercase form.
      Rerank is the right place to promote the correct case — proven on the
      gold set.
    """
    roles = tuple(p for p in q.parties_of_interest if p != PartyRole.UNKNOWN)
    return RetrievalFilters(
        party_roles=roles or None,
        case_names=None,
    )
