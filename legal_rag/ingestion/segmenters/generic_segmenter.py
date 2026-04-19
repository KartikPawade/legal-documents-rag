"""Fallback segmenter — one body section spanning the whole document.

Used when no specific schema matches. Ensures ingestion of unfamiliar formats
still succeeds; the chunker will slice the body by paragraphs.
"""

from __future__ import annotations

from legal_rag.domain import ChunkZone, RawDocument, Section, SegmentedDocument
from legal_rag.ingestion.segmenters._common import strip_page_chrome


class GenericSegmenter:
    @staticmethod
    def applies_when(raw: RawDocument) -> bool:  # pragma: no cover
        return True  # matches everything; register last

    def segment(self, raw: RawDocument) -> SegmentedDocument:
        cleaned = strip_page_chrome(list(raw.pages))
        cleaned_raw = raw.model_copy(
            update={"pages": cleaned, "full_text": "\n".join(p.text for p in cleaned)}
        )
        sections = (
            Section(
                path=("Body",),
                title="Body",
                zone=ChunkZone.BODY,
                page_start=0,
                page_end=max(len(cleaned_raw.pages) - 1, 0),
                start_offset=0,
                end_offset=len(cleaned_raw.full_text),
            ),
        )
        return SegmentedDocument(raw=cleaned_raw, sections=sections)
