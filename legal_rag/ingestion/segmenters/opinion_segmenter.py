"""Segmenter for Supreme Court / appellate judicial opinions.

Boundary detection is ordered:

1. **Primary**: the Opinion title page pattern, which consists of a
   ``Cite as: <vol> U. S. ____ (<year>)`` line followed within two lines by
   a ``Opinion of the Court`` running header. This is the real Opinion zone
   boundary — everything above it belongs to the Syllabus/preamble, and
   everything from the ``Cite as:`` line onward is the Court's opinion.

2. **Fallback**: the ``Justice <NAME> delivered the opinion of the Court``
   line. Used only when the title page pattern is absent (some older slip
   opinions don't use the running-head convention).

The earlier implementation placed the boundary at the "Justice X delivered"
line, which sits several lines INTO the Opinion zone. That caused the slip-
opinion title-page chrome (``Cite as:...``, ``SUPREME COURT OF THE UNITED
STATES``, ``No. 22–1165``, ``[April 12, 2024]``) to be absorbed into the
Syllabus section and tagged ``is_syllabus=True`` — feeding the synthesizer
non-syllabus text under the syllabus label. This version fixes that.

Dissents/concurrences are detected after the opinion of the Court.
"""

from __future__ import annotations

import re

from legal_rag.domain import ChunkZone, RawDocument, Section, SegmentedDocument
from legal_rag.ingestion.segmenters._common import (
    build_page_offsets,
    page_index_for_offset,
    strip_page_chrome,
)

_SYLLABUS_RE = re.compile(r"^\s*Syllabus\s*$", re.MULTILINE)

# Primary: "Cite as: <vol> U. S. ____ (<year>)" followed within 0-2 lines by
# "Opinion of the Court" — a running header printed on every opinion-zone page.
_OPINION_TITLE_PAGE_RE = re.compile(
    r"^\s*Cite as:\s+\d+\s+U\.?\s*S\.?\s+_+\s*\(\d{4}\)\s*\n"
    r"(?:[^\n]*\n){0,3}?\s*Opinion of the Court\s*$",
    re.MULTILINE,
)

# Fallback: the delivery line. Used only if the title-page pattern doesn't match.
_OPINION_DELIVERY_RE = re.compile(
    r"^\s*(?:JUSTICE|Justice|CHIEF JUSTICE)\s+[A-Z][A-Za-z]+"
    r"(?:,\s*with whom.*)?\s+delivered the opinion of the Court\.?\s*$",
    re.MULTILINE,
)

_DISSENT_CONCUR_RE = re.compile(
    r"^\s*(?:JUSTICE|Justice|CHIEF JUSTICE)\s+[A-Z][A-Za-z]+,\s*"
    r"(?:dissenting|concurring)(?:\s+in\s+part)?\.?\s*$",
    re.MULTILINE,
)

_OPINION_SIGNALS = re.compile(
    r"\b(Syllabus|Opinion of the Court|SUPREME COURT OF THE UNITED STATES)\b"
)


class OpinionSegmenter:
    @staticmethod
    def applies_when(raw: RawDocument) -> bool:
        head = raw.full_text[:8000]
        return bool(_OPINION_SIGNALS.search(head))

    def segment(self, raw: RawDocument) -> SegmentedDocument:
        cleaned = strip_page_chrome(list(raw.pages))
        cleaned_raw = raw.model_copy(
            update={"pages": cleaned, "full_text": "\n".join(p.text for p in cleaned)}
        )
        text = cleaned_raw.full_text
        offsets = build_page_offsets(cleaned_raw)

        boundaries: list[tuple[int, ChunkZone, str]] = [(0, ChunkZone.BODY, "Preamble")]

        syl = _SYLLABUS_RE.search(text)
        if syl:
            boundaries.append((syl.start(), ChunkZone.SYLLABUS, "Syllabus"))

        # Prefer the title-page boundary; fall back to the delivery line.
        title_page = _OPINION_TITLE_PAGE_RE.search(text)
        if title_page:
            boundaries.append(
                (title_page.start(), ChunkZone.OPINION, "Opinion of the Court")
            )
        else:
            delivered = _OPINION_DELIVERY_RE.search(text)
            if delivered:
                boundaries.append(
                    (delivered.start(), ChunkZone.OPINION, "Opinion of the Court")
                )

        for m in _DISSENT_CONCUR_RE.finditer(text):
            boundaries.append((m.start(), ChunkZone.OPINION, m.group().strip()))

        boundaries.sort()

        sections: list[Section] = []
        for i, (start, zone, title) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
            ps = page_index_for_offset(offsets, start)
            pe = page_index_for_offset(offsets, max(end - 1, start))
            sections.append(
                Section(
                    path=(title,),
                    title=title,
                    zone=zone,
                    page_start=ps,
                    page_end=pe,
                    start_offset=start,
                    end_offset=end,
                )
            )
        return SegmentedDocument(raw=cleaned_raw, sections=tuple(sections))
