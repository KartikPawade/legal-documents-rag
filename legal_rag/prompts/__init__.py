"""All prompts live in one module. Versioned; roll-back without touching logic."""

from legal_rag.prompts.templates import (
    CLASSIFIER_PROMPT,
    COMPARATIVE_SUB_PROMPT,
    INPUT_GUARDRAIL_PROMPT,
    MULTI_HOP_SUB_PROMPT,
    PLANNER_PROMPT,
    RETRIEVAL_SUB_PROMPT,
    SYNTHESIS_PROMPT,
    VERIFIER_PROMPT,
)

__all__ = [
    "CLASSIFIER_PROMPT",
    "COMPARATIVE_SUB_PROMPT",
    "INPUT_GUARDRAIL_PROMPT",
    "MULTI_HOP_SUB_PROMPT",
    "PLANNER_PROMPT",
    "RETRIEVAL_SUB_PROMPT",
    "SYNTHESIS_PROMPT",
    "VERIFIER_PROMPT",
]
