"""Structured-output synthesis.

Reads the ``evidence`` pool and composes a :class:`SynthesizedAnswer` with
:class:`Claim` objects, each citing at least one chunk_id. Free-form prose is
forbidden here — that is where citation drift begins.
"""

from __future__ import annotations

import logging
from typing import Any

from legal_rag.domain import Claim, RetrievedChunk, SynthesizedAnswer
from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.prompts import SYNTHESIS_PROMPT

log = logging.getLogger(__name__)


def _format_evidence(evidence: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for rc in evidence:
        md = rc.chunk.metadata
        header = (
            f"[chunk_id={rc.chunk.chunk_id}] "
            f"case={md.case_name or '?'} | "
            f"doc_type={md.doc_type.value} | "
            f"party={md.party_role.value} | "
            f"section={'/'.join(rc.chunk.section_path) or '?'} | "
            f"pages={rc.chunk.page_start}-{rc.chunk.page_end}"
        )
        parts.append(f"{header}\n{rc.chunk.text}")
    return "\n\n---\n\n".join(parts)


async def synthesize(
    question: str,
    query_kind: str,
    evidence: list[RetrievedChunk],
    verification_feedback: str | None = None,
) -> SynthesizedAnswer:
    if not evidence:
        return SynthesizedAnswer(
            question=question,
            claims=(),
            summary="",
            refusal=True,
            refusal_reason="The corpus did not return any relevant passages for this question.",
        )

    if not has_llm_credentials():
        # Offline / tests: return a minimal structured stub that still
        # carries citations so the verifier can exercise its path.
        claims = tuple(
            Claim(
                text=f"(offline) Relevant passage found in {rc.chunk.metadata.case_name or 'document'}.",
                supporting_chunk_ids=(rc.chunk.chunk_id,),
            )
            for rc in evidence[:3]
        )
        return SynthesizedAnswer(
            question=question,
            claims=claims,
            summary="Offline stub: LLM not configured.",
        )

    model = get_chat_model("worker")

    feedback_block = (
        f"\n\nVerifier feedback from previous attempt (fix these before re-answering):\n{verification_feedback}"
        if verification_feedback
        else ""
    )
    prompt = (
        SYNTHESIS_PROMPT
        + feedback_block
        + f"\n\nQuestion ({query_kind}):\n{question}\n\n"
        + "Evidence pool:\n"
        + _format_evidence(evidence)
    )

    try:
        result: Any = await model.with_structured_output(SynthesizedAnswer).ainvoke(prompt)
        return result if isinstance(result, SynthesizedAnswer) else SynthesizedAnswer.model_validate(result)
    except Exception as exc:  # noqa: BLE001
        log.exception("synthesis_failed")
        return SynthesizedAnswer(
            question=question,
            claims=(),
            summary="",
            refusal=True,
            refusal_reason=f"Synthesis error: {exc}",
        )
