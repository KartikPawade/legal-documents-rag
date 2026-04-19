"""Grounding verifier — a SEPARATE LLM call from synthesis.

Self-checks by the same prompt chain have well-documented blind spots. We
fan out: for every :class:`Claim`, the verifier gets the claim text and the
text of the cited chunks, and returns a per-claim verdict plus an overall
answerable boolean.
"""

from __future__ import annotations

import logging

from legal_rag.domain import (
    ClaimVerification,
    RetrievedChunk,
    SynthesizedAnswer,
    VerificationOutcome,
    VerificationReport,
)
from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.prompts import VERIFIER_PROMPT

log = logging.getLogger(__name__)


async def verify(
    answer: SynthesizedAnswer,
    evidence: list[RetrievedChunk],
) -> VerificationReport:
    if answer.refusal:
        return VerificationReport(
            outcome=VerificationOutcome.UNANSWERABLE,
            claims=(),
            answerable=False,
            notes=answer.refusal_reason,
        )
    if not answer.claims:
        return VerificationReport(
            outcome=VerificationOutcome.UNGROUNDED,
            claims=(),
            answerable=False,
            notes="No claims produced.",
        )

    chunks_by_id = {rc.chunk.chunk_id: rc for rc in evidence}

    # Strict structural check: EVERY cited chunk_id must exist in the pool.
    # A single fabricated id fails the whole claim — partial credit masks
    # hallucinated paragraph-number citations (see FACT-003 failure mode).
    structural: list[ClaimVerification] = []
    for idx, claim in enumerate(answer.claims):
        if not claim.supporting_chunk_ids:
            structural.append(
                ClaimVerification(
                    claim_index=idx,
                    grounded=False,
                    reason="no_chunk_ids_cited",
                )
            )
        else:
            missing = [cid for cid in claim.supporting_chunk_ids if cid not in chunks_by_id]
            if missing:
                structural.append(
                    ClaimVerification(
                        claim_index=idx,
                        grounded=False,
                        reason=f"fabricated_chunk_ids={missing}",
                    )
                )
            else:
                structural.append(
                    ClaimVerification(claim_index=idx, grounded=True, reason=None)
                )

    if not has_llm_credentials():
        # Offline: trust the structural check.
        ungrounded = [c for c in structural if not c.grounded]
        outcome = (
            VerificationOutcome.GROUNDED
            if not ungrounded
            else VerificationOutcome.UNGROUNDED
        )
        return VerificationReport(
            outcome=outcome,
            claims=tuple(structural),
            answerable=not ungrounded,
            notes="structural_only (LLM unavailable)",
        )

    # LLM pass: ask the verifier per claim.
    model = get_chat_model("verifier")

    claims_payload = []
    for idx, claim in enumerate(answer.claims):
        cited_texts = []
        for cid in claim.supporting_chunk_ids:
            rc = chunks_by_id.get(cid)
            if rc is None:
                continue
            cited_texts.append(f"[chunk_id={cid}]\n{rc.chunk.text}")
        claims_payload.append(
            f"## Claim {idx}\n{claim.text}\n\n### Cited chunks\n"
            + ("\n\n".join(cited_texts) or "(none present in pool)")
        )

    prompt = (
        VERIFIER_PROMPT
        + f"\n\nOriginal question:\n{answer.question}\n\n"
        + "\n\n".join(claims_payload)
    )
    try:
        result = await model.with_structured_output(VerificationReport).ainvoke(prompt)
        if isinstance(result, VerificationReport):
            return result
        return VerificationReport.model_validate(result)
    except Exception as exc:  # noqa: BLE001
        log.exception("verifier_failed")
        ungrounded = [c for c in structural if not c.grounded]
        return VerificationReport(
            outcome=(
                VerificationOutcome.GROUNDED
                if not ungrounded
                else VerificationOutcome.UNGROUNDED
            ),
            claims=tuple(structural),
            answerable=not ungrounded,
            notes=f"fallback_to_structural: {exc}",
        )
