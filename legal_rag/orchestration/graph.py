"""LangGraph assembly — explicit nodes, explicit edges, explicit routing.

Graphs that can be read as a diagram are graphs that can be debugged. Topology
(see SPEC §6.1):

    START -> input_guardrail -> classify -> plan -> dispatch -> synthesize
              -> verify -> {output_guardrail|retry_bump|emit_refusal}
              -> emit -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from legal_rag.agents.state import AgentState
from legal_rag.orchestration.nodes import (
    node_classify,
    node_dispatch,
    node_input_guardrail,
    node_output_guardrail,
    node_plan,
    node_retry_bump,
    node_synthesize,
    node_verify,
    route_after_input_guardrail,
    route_after_verify,
)


def build_graph(checkpointer=None):
    g: StateGraph = StateGraph(AgentState)

    g.add_node("input_guardrail", node_input_guardrail)
    g.add_node("classify", node_classify)
    g.add_node("plan", node_plan)
    g.add_node("dispatch", node_dispatch)
    g.add_node("synthesize", node_synthesize)
    g.add_node("verify", node_verify)
    g.add_node("retry_bump", node_retry_bump)
    g.add_node("output_guardrail", node_output_guardrail)

    # Terminal nodes are trivial; they just pass state through.
    async def emit(state):  # noqa: ANN001
        return {}

    async def emit_refusal(state):  # noqa: ANN001
        return {}

    g.add_node("emit", emit)
    g.add_node("emit_refusal", emit_refusal)

    # Edges
    g.add_edge(START, "input_guardrail")
    g.add_conditional_edges(
        "input_guardrail",
        route_after_input_guardrail,
        {"classify": "classify", "emit_refusal": "emit_refusal"},
    )
    g.add_edge("classify", "plan")
    g.add_edge("plan", "dispatch")
    g.add_edge("dispatch", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "output_guardrail": "output_guardrail",
            "retry_bump": "retry_bump",
            "emit_refusal": "emit_refusal",
        },
    )
    g.add_edge("retry_bump", "plan")  # retry loops back to planner per SPEC §6.6
    g.add_edge("output_guardrail", "emit")
    g.add_edge("emit", END)
    g.add_edge("emit_refusal", END)

    return g.compile(checkpointer=checkpointer)
