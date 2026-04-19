"""Compose the ``embed_text`` that gets sent to the dense embedder.

Format:

    [doc_summary] | [context_sentence] | [chunk_text]

Only the pieces that exist are included. The bars keep the boundaries visible
to the model — any consistent separator works as long as it's stable.

This is the ONLY place embed_text is assembled for ingestion v2. chunker.py
emits chunks with ``embed_text=""``; pipeline.py calls :func:`compose` once
the SAC summary + per-chunk contexts are ready.
"""

from __future__ import annotations

from legal_rag.domain import Chunk


def compose(
    chunk: Chunk,
    *,
    doc_summary: str,
    chunk_context: str,
) -> str:
    """Return the embed_text for a chunk. Never empty — falls back to chunk.text."""
    parts: list[str] = []
    if doc_summary:
        parts.append(doc_summary.strip())
    if chunk_context:
        parts.append(chunk_context.strip())
    body = chunk.text.strip()
    if body:
        parts.append(body)
    if not parts:
        return ""
    return " | ".join(parts)


def apply_to_all(
    chunks: list[Chunk],
    *,
    doc_summary: str,
    contexts: dict[str, str],
) -> list[Chunk]:
    """Return a new list with embed_text populated on every chunk.

    Parents whose children carry the vectors still get an embed_text — cheap
    and means a standalone parent (no children) can still be dense-embedded
    by the pipeline without branching.
    """
    out: list[Chunk] = []
    for c in chunks:
        et = compose(
            c,
            doc_summary=doc_summary,
            chunk_context=contexts.get(c.chunk_id, ""),
        )
        out.append(c.model_copy(update={"embed_text": et}))
    return out
