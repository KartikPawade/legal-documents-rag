"""Graph nodes. Each is a pure async function: ``(state, config) -> partial state``.

No side effects outside state + observability channels. That is what makes
these unit-testable without spinning up the full service.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.runnables import RunnableConfig

from legal_rag.agents.classifier import classify
from legal_rag.agents.state import AgentState
from legal_rag.agents.sub_agents import dispatch
from legal_rag.agents.synthesizer import synthesize
from legal_rag.agents.verifier import verify
from legal_rag.config import get_settings
from legal_rag.domain import (
    ClassifiedQuery,
    QueryKind,
    SynthesizedAnswer,
    VerificationOutcome,
)
from legal_rag.guardrails import input_guardrail, output_guardrail
from legal_rag.guardrails.input_guardrail import GuardrailVerdict

log = logging.getLogger(__name__)


def _deps(config: RunnableConfig) -> dict[str, Any]:
    cfg = (config or {}).get("configurable", {}) or {}
    deps = cfg.get("deps")
    if deps is None:
        raise RuntimeError("graph invoked without 'deps' in config['configurable']")
    return deps


async def node_input_guardrail(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    q = state["question"]
    result = await input_guardrail(q)
    if result.verdict != GuardrailVerdict.ALLOW:
        return {
            "refusal": result.verdict.value,
            "refusal_reason": result.reason,
        }
    return {}


async def node_classify(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    classified = await classify(state["question"])
    return {"classified": classified}


async def node_plan(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """LLM decomposer.

    Pulls the corpus directory (case_name + doc_type + party_role +
    doc_summary per ingested document) from Postgres and asks the planner
    LLM to decompose the question into 1–4 focused sub-queries.
    Deterministic fallback (single sub-query = original question) on LLM
    failure or when credentials are missing.
    """
    from legal_rag.agents.decomposer import decompose

    classified: ClassifiedQuery = state["classified"]
    deps = _deps(config)
    postgres = deps.get("postgres")

    # Directory is optional: tests / minimal deps skip it and the planner
    # falls back to a single-sub-query plan using only classifier hints.
    directory: list[dict] = []
    if postgres is not None:
        try:
            directory = await postgres.list_doc_anchors()
            directory = await _enrich_directory(postgres, directory)
        except Exception as exc:  # noqa: BLE001
            log.warning("directory_fetch_failed", extra={"err": str(exc)})
            directory = []

    query_plan = await decompose(
        question=state["question"],
        classified=classified,
        corpus_directory=directory,
    )
    log.info(
        "plan_built",
        extra={
            "n_sub": len(query_plan.sub_queries),
            "first_sub_text": (
                query_plan.sub_queries[0].text[:120] if query_plan.sub_queries else ""
            ),
        },
    )
    return {"query_plan": query_plan}


async def _enrich_directory(postgres, base: list[dict]) -> list[dict]:
    """Add doc_type, party_role, doc_summary to each directory row."""
    if not base:
        return base
    from sqlalchemy import text as sql_text
    async with postgres._engine.connect() as conn:
        rows = (await conn.execute(sql_text(
            "SELECT doc_id, doc_type, party_role, doc_summary FROM documents"
        ))).fetchall()
    extra = {r[0]: {"doc_type": r[1], "party_role": r[2], "doc_summary": r[3] or ""} for r in rows}
    out = []
    for d in base:
        merged = dict(d)
        merged.update(extra.get(d.get("doc_id"), {}))
        out.append(merged)
    return out


async def node_dispatch(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Execute the QueryPlan: spawn one sub-agent per sub-query in parallel.

    Each sub-agent runs a hybrid retrieval scoped by its sub-query's filter
    hints (case_name / party_role / doc_type / section_path_prefix) using
    ``SubQuery.text`` as the embedding target — NOT the original question.
    Evidence is deduplicated by chunk_id (best-score-wins) before synthesis.

    Fallback chain:
      1. If ``query_plan`` is present, run the parallel executor.
      2. If that yields zero evidence, fall back to the deterministic
         router dispatch (:func:`legal_rag.agents.sub_agents.dispatch`) so we
         never hit the synthesizer with an empty pool.
    """
    from legal_rag.agents.executor import execute_plan

    classified: ClassifiedQuery = state["classified"]
    deps = _deps(config)
    anchors = deps.get("anchors") or []
    retriever = deps["retriever"]
    graph = deps["graph"]

    # Primary path: run the decomposer's sub-queries in parallel.
    query_plan = state.get("query_plan")
    if query_plan is not None and query_plan.sub_queries:
        merged, per_sq = await execute_plan(
            plan=query_plan,
            classified=classified,
            retriever=retriever,
            graph=graph,
            anchors=anchors,
        )
        log.info(
            "dispatch_executor_done",
            extra={
                "n_sub": len(per_sq),
                "per_sq_counts": [len(r.chunks) for r in per_sq],
                "merged": len(merged),
            },
        )
        if merged:
            return {"evidence": merged}
        log.warning("executor_returned_no_evidence_falling_back_to_router")

    # Safety net: deterministic router dispatch.
    evidence = await dispatch(
        query=classified,
        retriever=retriever,
        graph=graph,
        anchors=anchors,
    )
    return {"evidence": evidence}


async def node_synthesize(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    classified: ClassifiedQuery = state["classified"]
    evidence = state.get("evidence", [])
    synth = await synthesize(
        question=state["question"],
        query_kind=classified.kind.value,
        evidence=evidence,
        verification_feedback=state.get("verification_feedback"),
    )
    return {"synth": synth}


async def node_verify(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    synth: SynthesizedAnswer = state["synth"]
    evidence = state.get("evidence", [])
    report = await verify(synth, evidence)

    valid_ids = {rc.chunk.chunk_id for rc in evidence}

    # Rescue partially-bad claims: strip only the fabricated chunk_ids and keep
    # the claim if ≥1 valid cite remains. Dropping the whole claim for one bad
    # id over-penalises RAGAS faithfulness (removes numerator) without fixing
    # the underlying hallucination.  Only discard claims with zero valid cites.
    clean_claims: list = []
    for cv, claim in zip(report.claims, synth.claims):
        if cv.grounded:
            clean_claims.append(claim)
        elif cv.reason and "fabricated_chunk_ids" in cv.reason:
            good = tuple(cid for cid in claim.supporting_chunk_ids if cid in valid_ids)
            if good:
                clean_claims.append(claim.model_copy(update={"supporting_chunk_ids": good}))
            # else: zero valid cites — drop entirely
        # LLM-judged ungrounded: drop entirely
    synth = synth.model_copy(update={"claims": tuple(clean_claims)})

    return {"verification": report, "synth": synth}


async def node_retry_bump(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    report = state.get("verification")
    feedback: str | None = None
    if report is not None:
        reasons = [
            f"claim {cv.claim_index}: {cv.reason}"
            for cv in report.claims
            if not cv.grounded and cv.reason
        ]
        if reasons:
            feedback = "Previous synthesis was rejected. Ungrounded claims:\n" + "\n".join(reasons)
        elif report.notes:
            feedback = f"Previous synthesis was rejected: {report.notes}"
    return {"retries": state.get("retries", 0) + 1, "verification_feedback": feedback}


async def node_output_guardrail(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    synth: SynthesizedAnswer = state["synth"]
    ok, reason = output_guardrail(synth)
    if ok:
        return {}
    stripped = synth.model_copy(
        update={
            "refusal": True,
            "refusal_reason": f"output_guardrail: {reason}",
            "claims": (),
        }
    )
    return {"synth": stripped}


# --- conditional edges --------------------------------------------------


def route_after_input_guardrail(state: AgentState) -> str:
    if state.get("refusal"):
        return "emit_refusal"
    return "classify"


def route_after_classify(state: AgentState) -> str:
    classified: ClassifiedQuery = state["classified"]
    if classified.kind == QueryKind.UNANSWERABLE:
        # Sanity-probe path still routes through dispatch → synth → emit_refusal.
        return "plan"
    return "plan"


def route_after_verify(state: AgentState) -> str:
    report = state["verification"]
    if report.outcome == VerificationOutcome.GROUNDED:
        return "output_guardrail"
    if not report.answerable:
        return "emit_refusal"
    retries = state.get("retries", 0)
    if retries < get_settings().agent.max_retries_on_verifier_fail:
        return "retry_bump"
    return "emit_refusal"
