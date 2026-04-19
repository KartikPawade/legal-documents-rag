"""LLM-based query decomposer.

Takes a user question + classified query + the corpus directory and produces
a :class:`QueryPlan` — a tuple of :class:`SubQuery` objects that will each be
executed independently (in parallel) by the sub-agent dispatcher.

The "corpus directory" is built from Postgres ``documents`` rows: one line
per doc with case_name, doc_type, party_role, and the SAC-generated
doc_summary. This lets the planner make INFORMED decisions — it sees what's
available instead of guessing.

Fallback: on LLM failure, returns a single SubQuery whose text is the
original question with no filters. Downstream behaviour then mirrors the
current router-driven path.
"""

from __future__ import annotations

import logging
from typing import Any

from legal_rag.domain import (
    ClassifiedQuery,
    DocumentType,
    PartyRole,
    QueryPlan,
    SubQuery,
)
from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.prompts import DECOMPOSER_PROMPT

log = logging.getLogger(__name__)

_MAX_SUBQUERIES = 4
_DEFAULT_TOP_K = 6


async def decompose(
    question: str,
    classified: ClassifiedQuery,
    corpus_directory: list[dict[str, Any]],
) -> QueryPlan:
    """Decompose ``question`` into a :class:`QueryPlan`.

    ``corpus_directory``: list of dicts with keys
        case_name, doc_type, party_role, doc_summary
    (one per ingested document).

    Always returns a non-empty QueryPlan. Falls back to a 1-sub-query plan
    with the original question on LLM error / missing credentials.
    """
    if not has_llm_credentials():
        return _fallback_single(question, classified)

    directory_block = _format_directory(corpus_directory)
    prompt = (
        f"{DECOMPOSER_PROMPT}\n\n"
        f"Classified kind: {classified.kind.value}\n"
        f"Hinted case names from classifier: {list(classified.case_names) or 'none'}\n"
        f"Hinted parties from classifier: "
        f"{[p.value for p in classified.parties_of_interest] or 'none'}\n\n"
        f"DIRECTORY OF AVAILABLE DOCUMENTS:\n{directory_block}\n\n"
        f"USER QUESTION:\n{question}"
    )

    try:
        model = get_chat_model("planner")
        result = await model.with_structured_output(QueryPlan).ainvoke(prompt)
        plan = result if isinstance(result, QueryPlan) else QueryPlan.model_validate(result)
    except Exception as exc:  # noqa: BLE001
        log.warning("decomposer_failed", extra={"err": str(exc)})
        return _fallback_single(question, classified)

    plan = _sanitize(plan, question)
    log.info(
        "decomposer_ok",
        extra={
            "n_sub": len(plan.sub_queries),
            "strategies": [sq.strategy for sq in plan.sub_queries],
            "filters": [
                {
                    "case": sq.case_name,
                    "party": sq.party_role.value if sq.party_role else None,
                    "doc_type": sq.doc_type.value if sq.doc_type else None,
                }
                for sq in plan.sub_queries
            ],
        },
    )
    return plan


def _format_directory(docs: list[dict[str, Any]]) -> str:
    """Render the corpus directory for the planner prompt."""
    if not docs:
        return "(corpus is empty)"
    lines: list[str] = []
    for d in docs:
        case = d.get("case_name") or "(no case name)"
        doc_type = d.get("doc_type") or "other"
        party = d.get("party_role") or "unknown"
        summary = (d.get("doc_summary") or "").strip()
        lines.append(
            f"- case_name={case!r} | doc_type={doc_type} | party_role={party}"
            + (f"\n  summary: {summary}" if summary else "")
        )
    return "\n".join(lines)


def _sanitize(plan: QueryPlan, original_question: str) -> QueryPlan:
    """Enforce invariants on the planner output.

    * Cap at ``_MAX_SUBQUERIES``.
    * Drop empty-text sub-queries.
    * Guarantee at least one sub-query (fallback to original question).
    * Clamp ``top_k`` to [3, 15].
    * Coerce invalid ``strategy`` values to ``"hybrid"``.
    """
    valid_strategies = {"hybrid", "aggregative", "multi_hop"}
    sanitized: list[SubQuery] = []
    for sq in plan.sub_queries[:_MAX_SUBQUERIES]:
        text = (sq.text or "").strip()
        if not text:
            continue
        strategy = sq.strategy if sq.strategy in valid_strategies else "hybrid"
        top_k = max(3, min(int(sq.top_k or _DEFAULT_TOP_K), 15))
        sanitized.append(sq.model_copy(update={"text": text, "strategy": strategy, "top_k": top_k}))

    if not sanitized:
        sanitized.append(
            SubQuery(text=original_question, strategy="hybrid", top_k=_DEFAULT_TOP_K,
                     rationale="fallback: planner returned empty plan")
        )
    return QueryPlan(sub_queries=tuple(sanitized), notes=plan.notes)


def _fallback_single(question: str, classified: ClassifiedQuery) -> QueryPlan:
    """Offline / LLM-missing fallback: single sub-query = original question."""
    hint_case = classified.case_names[0] if classified.case_names else None
    hint_party = (
        classified.parties_of_interest[0]
        if classified.parties_of_interest
        else None
    )
    return QueryPlan(
        sub_queries=(
            SubQuery(
                text=question,
                case_name=hint_case,
                party_role=hint_party,
                strategy="hybrid",
                top_k=_DEFAULT_TOP_K,
                rationale="fallback: single sub-query",
            ),
        ),
        notes="fallback",
    )
