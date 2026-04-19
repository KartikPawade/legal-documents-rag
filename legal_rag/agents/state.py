"""Graph state. One TypedDict, reducers on concurrent-append fields."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from legal_rag.domain import (
    ClassifiedQuery,
    PlannedStep,
    QueryPlan,
    RetrievedChunk,
    SynthesizedAnswer,
    VerificationReport,
)


class AgentState(TypedDict, total=False):
    # Input
    question: str
    thread_id: str

    # Flow
    classified: ClassifiedQuery
    # Legacy planner-step list (left for compatibility; not populated today).
    plan: list[PlannedStep]
    # Decomposer output: parallel sub-queries executed by the dispatcher.
    query_plan: QueryPlan

    # Fan-in: multiple sub-agents append evidence concurrently. The reducer
    # in ``legal_rag.domain.models.merge_retrieved`` deduplicates by chunk_id
    # (we import ``operator.add`` here and rely on the custom reducer where
    # deduping is desired — see dispatcher for explicit use).
    evidence: Annotated[list[RetrievedChunk], operator.add]

    # Synthesis + verification
    synth: SynthesizedAnswer
    verification: VerificationReport
    retries: int

    # Guardrail bookkeeping
    refusal: str | None
    refusal_reason: str | None

    # Retry feedback: verifier rejection reasons forwarded to the next synthesis.
    verification_feedback: str | None

    # Observability
    trace_id: str
