"""Output guardrail.

Enforces:
- Every substantive claim carries a citation.
- No speculative hedging ("I think", "probably") in emitted text.
- No leaked scratch-filesystem references or system-prompt fragments.
"""

from __future__ import annotations

import re

from legal_rag.domain import SynthesizedAnswer

_SPECULATIVE = re.compile(
    r"\b(?:i\s+(?:think|believe|guess|suppose)|probably|maybe|perhaps|might\s+be)\b",
    re.IGNORECASE,
)
_LEAKAGE = re.compile(r"(system prompt|scratch\.md|/agent/workspace/)", re.IGNORECASE)


def output_guardrail(answer: SynthesizedAnswer) -> tuple[bool, str]:
    """Return ``(ok, reason_if_not_ok)``."""
    if answer.refusal:
        return True, ""

    # Every claim must cite at least one chunk_id.
    for claim in answer.claims:
        if not claim.supporting_chunk_ids:
            return False, f"uncited_claim: {claim.text[:80]}..."

    full = " ".join([answer.summary or "", *(c.text for c in answer.claims)])
    if _SPECULATIVE.search(full):
        return False, "speculative_language_detected"
    if _LEAKAGE.search(full):
        return False, "internal_reference_leak"
    return True, ""
