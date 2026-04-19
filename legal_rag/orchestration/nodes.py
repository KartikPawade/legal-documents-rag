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
    """Placeholder planner. Router-driven today; DeepAgent-driven tomorrow.

    Keeps the graph topology stable while we swap the planner implementation.
    """
    classified: ClassifiedQuery = state["classified"]
    return {"plan": [], "classified": classified}


async def node_dispatch(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Gather evidence.

    Two paths, selected by :attr:`AgentSettings.enable_deepagent_planner`:

    1. **Router-driven** (default). Deterministic, cheap, fast. Good for
       simple / known query shapes. See :func:`legal_rag.agents.sub_agents.dispatch`.
    2. **DeepAgent-driven**. Autonomous planning: the LLM picks and invokes
       sub-agents through the ``task`` tool, can use scratch FS + a todo list
       to handle multi-step queries and replan between steps. See
       :mod:`legal_rag.agents.planner`.
    """
    classified: ClassifiedQuery = state["classified"]
    deps = _deps(config)
    anchors = deps.get("anchors") or []

    settings = get_settings()
    if settings.agent.enable_deepagent_planner:
        try:
            evidence = await _deepagent_gather(
                question=state["question"],
                classified=classified,
                deps=deps,
                config=config,
                timeout_s=settings.agent.deepagent_timeout_s,
            )
            if evidence:
                return {"evidence": evidence}
            log.warning("deepagent_returned_no_evidence_falling_back_to_router")
        except Exception as exc:  # noqa: BLE001
            log.exception("deepagent_failed_falling_back_to_router", extra={"err": str(exc)})

    evidence = await dispatch(
        query=classified,
        retriever=deps["retriever"],
        graph=deps["graph"],
        anchors=anchors,
    )
    return {"evidence": evidence}


async def _deepagent_gather(
    *,
    question: str,
    classified: ClassifiedQuery,
    deps: dict[str, Any],
    config: RunnableConfig,
    timeout_s: float,
) -> list:
    """Invoke the DeepAgent planner and drain the evidence collector."""
    import asyncio

    from langchain_core.messages import HumanMessage

    from legal_rag.agents.planner import build_planner_agent

    agent = build_planner_agent()
    collector: list = []

    # Construct a concrete config for the agent: it inherits deps so our
    # tools still find them, plus the evidence_collector where retrieval
    # tools will push RetrievedChunk instances.
    agent_config = {
        "configurable": {
            **((config or {}).get("configurable", {}) or {}),
            "deps": deps,
            "evidence_collector": collector,
            # Don't propagate a thread_id into the sub-runtime — let it be its own.
        },
        "recursion_limit": 40,
    }

    prompt = (
        f"User question (classified as {classified.kind.value}): {question}\n\n"
        "Decide which sub-agent(s) to invoke via the `task` tool. Focus on "
        "retrieving evidence; do NOT try to write the final answer yourself. "
        "Stop as soon as you have enough grounded passages."
    )

    await asyncio.wait_for(
        agent.ainvoke(
            {"messages": [HumanMessage(content=prompt)]},
            config=agent_config,
        ),
        timeout=timeout_s,
    )

    # Deduplicate by chunk_id, preferring higher-scoring copies.
    from legal_rag.domain.models import merge_retrieved
    return merge_retrieved([], collector)


async def node_synthesize(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    classified: ClassifiedQuery = state["classified"]
    evidence = state.get("evidence", [])
    synth = await synthesize(
        question=state["question"],
        query_kind=classified.kind.value,
        evidence=evidence,
    )
    return {"synth": synth}


async def node_verify(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    synth: SynthesizedAnswer = state["synth"]
    report = await verify(synth, state.get("evidence", []))
    return {"verification": report}


async def node_retry_bump(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    return {"retries": state.get("retries", 0) + 1}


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
