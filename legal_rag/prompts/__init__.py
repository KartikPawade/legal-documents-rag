"""All prompts live in one module. Versioned; roll-back without touching logic."""

from legal_rag.prompts.templates import (
    CLASSIFIER_PROMPT,
    DECOMPOSER_PROMPT,
    INPUT_GUARDRAIL_PROMPT,
    SYNTHESIS_PROMPT,
    VERIFIER_PROMPT,
)

__all__ = [
    "CLASSIFIER_PROMPT",
    "DECOMPOSER_PROMPT",
    "INPUT_GUARDRAIL_PROMPT",
    "SYNTHESIS_PROMPT",
    "VERIFIER_PROMPT",
]
