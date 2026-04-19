"""DeepAgent planner (SPEC §6.2).

Builds a :func:`deepagents.create_deep_agent` with the planner-tier LLM, our
four retrieval/citation tools, and three sub-agent specs (retrieval,
comparative, multi-hop). Invocation of each sub-agent happens through the
built-in ``task`` tool; the planner can also use ``write_todos`` to track
progress and the virtual filesystem (``write_file`` / ``read_file``) to
offload long evidence out of its own context window — the core value-add
over our deterministic router dispatcher.

Evidence capture: retrieval tools (in :mod:`legal_rag.agents.tools`) push
:class:`RetrievedChunk` instances into ``config["configurable"]["evidence_collector"]``
so the graph node can drain them into state without parsing the agent's
message history.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from deepagents import create_deep_agent

from legal_rag.agents.tools import build_tools
from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.prompts import (
    COMPARATIVE_SUB_PROMPT,
    MULTI_HOP_SUB_PROMPT,
    PLANNER_PROMPT,
    RETRIEVAL_SUB_PROMPT,
)

log = logging.getLogger(__name__)


# --- sub-agent specs ---------------------------------------------------------

# ``SubAgent`` is a TypedDict in deepagents — we use plain dicts so the
# configuration is pure data (no framework coupling in our layer).

_RETRIEVAL_SUBAGENT = {
    "name": "retrieval_agent",
    "description": (
        "Use for a single factual/definitional query that is answerable from "
        "one focused retrieval. Input: the question plus any filter hints. "
        "Output: a list of retrieved passages."
    ),
    "system_prompt": RETRIEVAL_SUB_PROMPT,
}

_COMPARATIVE_SUBAGENT = {
    "name": "comparative_agent",
    "description": (
        "Use when the user asks how two or more parties (petitioner vs "
        "respondent, one amicus vs another, SEC vs defendant) differ on an "
        "issue. Runs ONE retrieval per party_role with party_role filters "
        "pushed down; keeps the two sides separate for attribution."
    ),
    "system_prompt": COMPARATIVE_SUB_PROMPT,
}

_MULTI_HOP_SUBAGENT = {
    "name": "multi_hop_agent",
    "description": (
        "Use when answering requires following case citations across "
        "documents (e.g., 'which cases are cited by both X and Y?'). Does a "
        "seed retrieval, reads resolved citations off chunks, walks the "
        "citation graph one or two hops, and retrieves from linked documents."
    ),
    "system_prompt": MULTI_HOP_SUB_PROMPT,
}


# --- builder -----------------------------------------------------------------


@lru_cache(maxsize=1)
def build_planner_agent():
    """Return a compiled DeepAgent planner. Cached — constructed once per process.

    Raises ``RuntimeError`` if no LLM credentials are configured; callers
    should check :func:`legal_rag.llm.has_llm_credentials` first.
    """
    if not has_llm_credentials():
        raise RuntimeError("deepagent_planner_requires_llm_credentials")

    model = get_chat_model("planner")
    worker = get_chat_model("worker")

    # Sub-agents get the lighter worker model by default; override via their
    # own `model` key if needed.
    subagents = [
        {**_RETRIEVAL_SUBAGENT, "model": worker},
        {**_COMPARATIVE_SUBAGENT, "model": worker},
        {**_MULTI_HOP_SUBAGENT, "model": worker},
    ]

    agent = create_deep_agent(
        model=model,
        tools=build_tools(),
        system_prompt=PLANNER_PROMPT,
        subagents=subagents,
    )
    log.info("deepagent_planner_built", extra={"subagents": [s["name"] for s in subagents]})
    return agent
