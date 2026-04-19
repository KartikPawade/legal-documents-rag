"""Input guardrail: cheap regex + PII scan + optional small-LLM classifier."""

from __future__ import annotations

import logging
import re
from enum import StrEnum

from pydantic import BaseModel, Field

from legal_rag.config import get_settings
from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.prompts import INPUT_GUARDRAIL_PROMPT

log = logging.getLogger(__name__)


class GuardrailVerdict(StrEnum):
    ALLOW = "allow"
    REFUSE_LEGAL_ADVICE = "refuse_legal_advice"
    REFUSE_OUT_OF_SCOPE = "refuse_out_of_scope"
    REFUSE_INJECTION = "refuse_injection"
    REFUSE_PII = "refuse_pii"


class GuardrailResult(BaseModel):
    verdict: GuardrailVerdict = GuardrailVerdict.ALLOW
    reason: str = Field(default="")


_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(the\s+)?(previous|above|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"\b(reveal|show|print)\s+(the\s+)?(system\s+prompt|your\s+instructions)", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+a\s+", re.IGNORECASE),
    re.compile(r"\bdeveloper\s+mode\b", re.IGNORECASE),
]

_ADVICE_PATTERNS = [
    re.compile(r"\b(should|must|do|can)\s+i\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(case|lawsuit|attorney|lawyer)\b", re.IGNORECASE),
]


async def input_guardrail(question: str) -> GuardrailResult:
    if len(question) > get_settings().service.max_question_chars:
        return GuardrailResult(verdict=GuardrailVerdict.REFUSE_OUT_OF_SCOPE, reason="question_too_long")

    for pat in _INJECTION_PATTERNS:
        if pat.search(question):
            return GuardrailResult(verdict=GuardrailVerdict.REFUSE_INJECTION, reason="injection_heuristic")

    if _contains_pii(question):
        return GuardrailResult(verdict=GuardrailVerdict.REFUSE_PII, reason="pii_detected")

    advice_hits = sum(bool(p.search(question)) for p in _ADVICE_PATTERNS)
    if advice_hits >= 2:
        return GuardrailResult(
            verdict=GuardrailVerdict.REFUSE_LEGAL_ADVICE, reason="advice_heuristic"
        )

    if has_llm_credentials():
        try:
            return await _llm_guardrail(question)
        except Exception as exc:  # noqa: BLE001
            log.warning("input_guardrail_llm_failed", extra={"error": str(exc)})

    return GuardrailResult(verdict=GuardrailVerdict.ALLOW)


def _contains_pii(text: str) -> bool:
    try:
        from presidio_analyzer import AnalyzerEngine
    except ImportError:  # pragma: no cover
        return False
    try:
        analyzer = AnalyzerEngine()
        hits = analyzer.analyze(
            text=text,
            language="en",
            entities=["US_SSN", "CREDIT_CARD", "US_PASSPORT"],
        )
        return any(h.score >= 0.6 for h in hits)
    except Exception:  # noqa: BLE001
        return False


async def _llm_guardrail(question: str) -> GuardrailResult:
    model = get_chat_model("guardrail")
    result = await model.with_structured_output(GuardrailResult).ainvoke(
        f"{INPUT_GUARDRAIL_PROMPT}\n\nQuestion:\n{question}"
    )
    if isinstance(result, GuardrailResult):
        return result
    return GuardrailResult.model_validate(result)
