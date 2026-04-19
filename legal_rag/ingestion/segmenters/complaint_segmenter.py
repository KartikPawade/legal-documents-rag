"""Segmenter for SEC enforcement complaints.

Numbered paragraphs (¶1, ¶2, ...) are the unit of segmentation; each becomes
its own :class:`Section` (and later, its own chunk).
"""

from __future__ import annotations

import re

from legal_rag.domain import ChunkZone, RawDocument, Section, SegmentedDocument
from legal_rag.ingestion.segmenters._common import (
    build_page_offsets,
    page_index_for_offset,
    strip_page_chrome,
)

_SEC_SIGNALS = re.compile(
    r"SECURITIES AND EXCHANGE COMMISSION|"
    r"COMPLAINT FOR (?:CIVIL )?(?:VIOLATIONS|INJUNCTIVE RELIEF)|"
    r"Plaintiff,\s*\n\s*v\."
)
_PARA_RE = re.compile(r"(?m)^\s*(\d{1,3})\.\s")


class ComplaintSegmenter:
    @staticmethod
    def applies_when(raw: RawDocument) -> bool:
        head = raw.full_text[:6000]
        return bool(_SEC_SIGNALS.search(head))

    def segment(self, raw: RawDocument) -> SegmentedDocument:
        cleaned = strip_page_chrome(list(raw.pages))
        cleaned_raw = raw.model_copy(
            update={"pages": cleaned, "full_text": "\n".join(p.text for p in cleaned)}
        )
        text = cleaned_raw.full_text
        offsets = build_page_offsets(cleaned_raw)

        matches = list(_PARA_RE.finditer(text))
        sections: list[Section] = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            num = m.group(1)
            ps = page_index_for_offset(offsets, start)
            pe = page_index_for_offset(offsets, max(end - 1, start))
            sections.append(
                Section(
                    path=(f"¶{num}",),
                    title=f"Paragraph {num}",
                    zone=ChunkZone.PARAGRAPH,
                    page_start=ps,
                    page_end=pe,
                    start_offset=start,
                    end_offset=end,
                )
            )

        if not sections:  # fall back to a single body section
            sections = [
                Section(
                    path=("Body",),
                    title="Body",
                    zone=ChunkZone.BODY,
                    page_start=0,
                    page_end=max(len(cleaned_raw.pages) - 1, 0),
                    start_offset=0,
                    end_offset=len(text),
                )
            ]

        return SegmentedDocument(raw=cleaned_raw, sections=tuple(sections))
