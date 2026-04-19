"""Shared ingestion utilities.

Helpers for translating between per-page text and global offsets in
``RawDocument.full_text`` — consumed by the segmenter, chunker, and the
proposition extractor.
"""

from __future__ import annotations

from legal_rag.domain import RawDocument


def build_page_offsets(raw: RawDocument) -> list[tuple[int, int]]:
    """Return ``(start, end)`` offsets into ``raw.full_text`` for each page.

    The pipeline joins page texts with a single ``\n`` separator, so the
    cumulative offsets here must use the same separator length.
    """
    offsets: list[tuple[int, int]] = []
    cursor = 0
    sep_len = len("\n")
    for i, p in enumerate(raw.pages):
        start = cursor
        end = cursor + len(p.text)
        offsets.append((start, end))
        cursor = end + (sep_len if i < len(raw.pages) - 1 else 0)
    return offsets


def page_index_for_offset(offsets: list[tuple[int, int]], pos: int) -> int:
    """Return the 0-based page index that contains ``pos``."""
    for i, (s, e) in enumerate(offsets):
        if s <= pos <= e:
            return i
    return len(offsets) - 1
