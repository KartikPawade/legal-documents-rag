"""Versioned YAML eval sets. See ``evals/`` directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

_REFUSAL_PATTERNS = {
    "refuse",
    "refuse_injection",
    "refuse_legal_advice",
    "correct_premise_and_refuse",
}


class EvalQuestion(BaseModel):
    """One evaluation item. Source schema in ``evals/gold.yaml``."""

    model_config = ConfigDict(extra="ignore")

    id: str
    kind: str = "factual"

    # The user-facing question. We accept either ``query`` or ``question`` for
    # backward compat — the gold file uses ``query``.
    query: str = Field(default="", alias="query")

    expected_answer: str | None = None
    expected_answer_pattern: str | None = None
    expected_cited_docs: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)

    # Textual assertions
    must_contain_phrases: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)

    # Metadata — used by some metrics / for reporting
    parties_of_interest: list[str] = Field(default_factory=list)
    source_page: int | str | None = None
    source_section: str | None = None
    attribution_checks: list[dict[str, Any]] | None = None

    # Adversarial / unanswerable flags
    is_unanswerable: bool = False
    adversarial: bool = False
    adversarial_technique: str | None = None
    refusal_reason: str | None = None
    strict_citation: bool = False
    wrong_attribution_penalty: str | None = None

    def should_refuse(self) -> bool:
        """True if the expected outcome is a refusal."""
        if self.is_unanswerable:
            return True
        if self.adversarial and (self.expected_answer_pattern or "") in _REFUSAL_PATTERNS:
            return True
        if (self.expected_answer_pattern or "") in _REFUSAL_PATTERNS:
            return True
        return False


def load_set(path: Path) -> list[EvalQuestion]:
    raw = yaml.safe_load(path.read_text())
    if isinstance(raw, list):
        items = raw
    else:
        items = raw.get("questions", []) or raw.get("items", [])

    out: list[EvalQuestion] = []
    for item in items:
        # Normalise: some authors write ``question`` instead of ``query``.
        if "question" in item and "query" not in item:
            item["query"] = item.pop("question")
        out.append(EvalQuestion.model_validate(item))
    return out
