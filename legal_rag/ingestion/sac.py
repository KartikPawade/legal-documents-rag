"""Summary-Augmented Chunking (SAC).

Generates a factual 1-sentence document summary at ingest time. The summary is
prepended to every chunk's ``embed_text`` so that chunks from different docs
with boilerplate-identical prose (e.g. both quoting Section 10(b) verbatim)
embed into distinct regions of the vector space.

Stanford research ("Legal RAG Reliability", 2024) shows SAC halves Document
Retrieval Mismatch (DRM) — i.e. the retriever pulling the wrong doc's chunk
when multiple docs share the same surface language.

We cap the summary at 200 chars so the embed_text token budget stays tight.
"""

from __future__ import annotations

import logging

from legal_rag.domain import DocumentMetadata, RawDocument
from legal_rag.llm import get_chat_model, has_llm_credentials

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You write ultra-concise one-sentence summaries of legal documents for a "
    "retrieval system. The summary MUST fit in 180 characters and contain:\n"
    "  - The document type (SEC complaint, SCOTUS opinion, petitioner brief, …)\n"
    "  - The case name or parties involved\n"
    "  - The core legal issue (one clause, e.g. 'challenging risk-factor disclosures')\n\n"
    "Do NOT include headings, markdown, or quotation marks. Respond with ONLY "
    "the one-sentence summary, nothing else."
)


async def generate_doc_summary(raw: RawDocument, metadata: DocumentMetadata) -> str:
    """Return a ≤200-char factual summary. Empty string if LLM unavailable.

    Uses the guardrail-tier model (Haiku) because this is a short, bounded call
    — not worth worker-tier latency.
    """
    if not has_llm_credentials():
        return _heuristic_summary(metadata)

    try:
        model = get_chat_model("guardrail")
        preview = raw.full_text[:3500]
        user_prompt = (
            f"{_SYSTEM_PROMPT}\n\n"
            f"Document type hint: {metadata.doc_type.value}\n"
            f"Case name hint: {metadata.case_name or '(unknown)'}\n\n"
            f"Document excerpt:\n{preview}"
        )
        result = await model.ainvoke(user_prompt)
        text = (getattr(result, "content", None) or str(result)).strip()
        # Drop any leading "Summary:" / quotes the model might add
        text = text.strip("\"'` ").removeprefix("Summary:").strip()
        # Collapse whitespace and truncate
        text = " ".join(text.split())
        if len(text) > 200:
            text = text[:197].rsplit(" ", 1)[0] + "…"
        if not text:
            return _heuristic_summary(metadata)
        return text
    except Exception as exc:  # noqa: BLE001
        log.warning("doc_summary_failed", extra={"err": str(exc)})
        return _heuristic_summary(metadata)


def _heuristic_summary(md: DocumentMetadata) -> str:
    """Fallback summary from metadata alone. Keeps the pipeline deterministic offline."""
    parts = []
    if md.doc_type:
        parts.append(md.doc_type.value.replace("_", " "))
    if md.case_name:
        parts.append(f"in {md.case_name}")
    out = " ".join(parts).strip()
    if len(out) > 200:
        out = out[:197] + "…"
    return out
