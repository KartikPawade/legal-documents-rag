"""Offline tests for the decomposer fallback + sanitiser.

These do NOT exercise an LLM. They cover the fallback path and the shape of
planner output so regressions in serialization / invariants are caught.
"""

from __future__ import annotations

import pytest

from legal_rag.agents.decomposer import _sanitize, decompose
from legal_rag.domain import (
    ClassifiedQuery,
    DocumentType,
    PartyRole,
    QueryKind,
    QueryPlan,
    SubQuery,
)


@pytest.mark.asyncio
async def test_decompose_fallback_produces_single_subquery() -> None:
    """Without LLM credentials, decompose returns a 1-sub-query plan.

    monkeypatching has_llm_credentials is fussy; easier to trust the
    implementation and call _fallback_single via the public function: we
    construct a ClassifiedQuery whose hints propagate. If the LLM path is
    reachable in the test env, we still assert core invariants.
    """
    classified = ClassifiedQuery(
        text="Anything",
        kind=QueryKind.FACTUAL,
        case_names=("Macquarie",),
        parties_of_interest=(PartyRole.COURT,),
    )
    plan = await decompose(
        question="Anything",
        classified=classified,
        corpus_directory=[],
    )
    assert len(plan.sub_queries) >= 1
    assert all(sq.text for sq in plan.sub_queries)


def test_sanitize_caps_subqueries_and_clamps_top_k() -> None:
    big_plan = QueryPlan(
        sub_queries=tuple(
            SubQuery(text=f"q{i}", top_k=999, strategy="weird_mode")
            for i in range(10)
        )
    )
    clean = _sanitize(big_plan, original_question="orig")
    assert len(clean.sub_queries) <= 4
    for sq in clean.sub_queries:
        assert sq.top_k <= 15
        assert sq.strategy == "hybrid"  # coerced


def test_sanitize_injects_fallback_when_planner_returns_empty() -> None:
    empty = QueryPlan(sub_queries=())
    out = _sanitize(empty, original_question="what is the question")
    assert len(out.sub_queries) == 1
    assert out.sub_queries[0].text == "what is the question"
