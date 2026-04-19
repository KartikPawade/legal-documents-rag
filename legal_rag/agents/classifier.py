"""Query classifier. Small LLM call, structured output."""

from __future__ import annotations

import logging

from legal_rag.domain import ClassifiedQuery, QueryKind
from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.prompts import CLASSIFIER_PROMPT

log = logging.getLogger(__name__)


async def classify(question: str) -> ClassifiedQuery:
    if not has_llm_credentials():
        log.warning("llm_credentials_missing — classifier falling back to FACTUAL")
        return ClassifiedQuery(text=question, kind=QueryKind.FACTUAL)

    try:
        model = get_chat_model("guardrail")
        result = await model.with_structured_output(ClassifiedQuery).ainvoke(
            f"{CLASSIFIER_PROMPT}\n\nQuestion:\n{question}"
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("classifier_failed", extra={"error": str(exc)})
        return ClassifiedQuery(text=question, kind=QueryKind.FACTUAL)

    if isinstance(result, ClassifiedQuery):
        return result
    return ClassifiedQuery.model_validate(result)
