"""Proposition extractor — surfaces load-bearing legal sentences as chunks.

Holdings, conclusions, and issue statements are the *answer* for most factual
legal questions. Keeping them buried in 500-token chunks dilutes the embedding
with surrounding prose. This module:

  1. Flags any chunk whose text contains a proposition marker.
  2. Emits ADDITIONAL small chunks (1-3 sentences) containing just the
     proposition text, tagged ``is_proposition=True`` and inheriting the
     parent_chunk_id of the surrounding chunk (so they expand to the same
     parent at retrieval time).

Typical markers:
  - "HELD:" (SCOTUS syllabus holding)
  - "We hold that..." / "We conclude that..."
  - "The question presented is..." / "Question Presented:"
  - "Accordingly, we..."
  - "It is so ordered."

Works only on text already present in chunks — no LLM call. Deterministic.
"""

from __future__ import annotations

import logging
import re

from legal_rag.domain import Chunk, ChunkZone
from legal_rag.domain.models import compute_chunk_id

log = logging.getLogger(__name__)

# Patterns that anchor a proposition. Capture-group 0 = start of the sentence.
_PROPOSITION_ANCHORS = [
    # All-caps "HELD:" (SCOTUS syllabi)
    re.compile(r"\bHELD[:\.]\s+"),
    # "We hold that ..." / "We conclude that ..."
    re.compile(r"\bWe (?:hold|conclude|find|decide|determine) that\b", re.IGNORECASE),
    # "The Court holds ..." / "The Court concludes ..."
    re.compile(r"\bThe Court (?:holds|concludes|finds|rules)\b", re.IGNORECASE),
    # "The question presented is ..."
    re.compile(r"\bThe question presented is\b", re.IGNORECASE),
    # "Accordingly, we ..."
    re.compile(r"\bAccordingly,\s+we\b", re.IGNORECASE),
    # SCOTUS "It is so ordered." — terminal holding
    re.compile(r"\bIt is so ordered\b", re.IGNORECASE),
    # "Held, that ..." (older style)
    re.compile(r"\bHeld,?\s+that\b", re.IGNORECASE),
]

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# A proposition chunk spans from the marker up to the end of the current
# sentence AND the next sentence (so we always have a subject + verb + object).
_PROPOSITION_MAX_CHARS = 800


def extract_propositions(chunks: list[Chunk]) -> list[Chunk]:
    """Return new proposition chunks discovered in ``chunks``.

    Does NOT mutate the input list. Caller should append the returned chunks
    to whatever list gets persisted / embedded.

    Only scans *indexable* chunks (children + standalone parents). Parents
    that have children are skipped because their text is already covered by
    the children — scanning both produces duplicate propositions.
    """
    parents_with_children = {
        c.parent_chunk_id for c in chunks
        if c.chunk_level == 1 and c.parent_chunk_id
    }
    out: list[Chunk] = []
    seen_text_per_doc: set[tuple[str, str]] = set()
    for src in chunks:
        # Skip zones where propositions don't live.
        if src.zone in {ChunkZone.FOOTNOTE, ChunkZone.APPENDIX, ChunkZone.SIGNATURE}:
            continue
        # Skip parents-with-children: their children carry the same text.
        if src.chunk_level == 0 and src.chunk_id in parents_with_children:
            continue
        for prop_text, offset_in_src in _find_proposition_spans(src.text):
            if len(prop_text) < 20:
                continue  # too short to be meaningful
            dedup_key = (src.doc_id, prop_text)
            if dedup_key in seen_text_per_doc:
                continue
            seen_text_per_doc.add(dedup_key)
            # Deterministic child-of-child id
            prop_id = compute_chunk_id(
                src.doc_id,
                src.section_path + (f"P{len(out)}",),
                src.start_offset + offset_in_src,
            )
            out.append(
                src.model_copy(
                    update={
                        "chunk_id": prop_id,
                        "text": prop_text,
                        "embed_text": "",  # recomposed by pipeline
                        "token_count": max(1, len(prop_text) // 4),
                        "is_proposition": True,
                        "chunk_level": 1,  # indexed, small, retrieval-time
                        # Inherit parent linkage: if the source was a child,
                        # use its parent; if the source was a standalone
                        # parent, point back to it.
                        "parent_chunk_id": (
                            src.parent_chunk_id
                            if src.chunk_level == 1
                            else src.chunk_id
                        ),
                        # Narrow offsets to the proposition span.
                        "start_offset": src.start_offset + offset_in_src,
                        "end_offset": src.start_offset + offset_in_src + len(prop_text),
                    }
                )
            )
    if out:
        log.info("proposition_extraction", extra={"new_chunks": len(out)})
    return out


def _find_proposition_spans(text: str) -> list[tuple[str, int]]:
    """Return ``(proposition_text, offset_in_input)`` for each marker hit.

    Span = from the matched anchor up to the end of the NEXT sentence boundary
    past ``target_chars/2``, capped at ``_PROPOSITION_MAX_CHARS``.
    """
    spans: list[tuple[str, int]] = []
    for pattern in _PROPOSITION_ANCHORS:
        for m in pattern.finditer(text):
            start = m.start()
            # Take at least 2 sentences after the marker to capture the
            # full proposition (subject + holding).
            rest = text[start:start + _PROPOSITION_MAX_CHARS]
            sent_ends = [me.end() for me in _SENTENCE_END_RE.finditer(rest)]
            if len(sent_ends) >= 2:
                end_in_rest = sent_ends[1]
            elif sent_ends:
                end_in_rest = sent_ends[0]
            else:
                end_in_rest = len(rest)
            snippet = rest[:end_in_rest].strip()
            if snippet:
                spans.append((snippet, start))
    # Deduplicate overlapping hits (same start offset from multiple patterns).
    seen_starts: set[int] = set()
    deduped: list[tuple[str, int]] = []
    for snippet, off in sorted(spans, key=lambda x: x[1]):
        if off in seen_starts:
            continue
        seen_starts.add(off)
        deduped.append((snippet, off))
    return deduped
