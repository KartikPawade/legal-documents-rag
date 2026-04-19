"""Segmenter for appellate / SCOTUS / cert-petition briefs.

Top-level headings drive the section tree (Question Presented, Statement,
Argument, Conclusion, ...). Inside each section, sub-headings of the form
``A. ...`` / ``B. ...`` and ``1. ...`` / ``2. ...`` are detected and nested
under the parent so ``section_path`` becomes a meaningful multi-segment path
like ``("Argument", "A", "1")``. That path is what retrieval uses to
distinguish "the first numbered point in Argument I.A" from "the summary at
the top of Argument." Without it, every Argument chunk is keyed under the
single label ``("Argument",)`` and comparative retrieval cannot tell the
chunks apart.

TOC and TOA are detected but emitted as non-retrievable zones; the chunker
skips them. Footnotes are handled by :mod:`legal_rag.ingestion.footnote_linker`
before this segmenter runs.
"""

from __future__ import annotations

import re

from legal_rag.domain import ChunkZone, RawDocument, Section, SegmentedDocument
from legal_rag.ingestion.segmenters._common import (
    build_page_offsets,
    page_index_for_offset,
    strip_page_chrome,
)

# Top-level (all-caps) headings. Order matters: more specific first.
_HEADINGS: list[tuple[re.Pattern[str], ChunkZone, str]] = [
    (re.compile(r"^\s*QUESTION(?:S)?\s+PRESENTED\s*$", re.MULTILINE),
     ChunkZone.QUESTION_PRESENTED, "Question Presented"),
    (re.compile(r"^\s*TABLE\s+OF\s+CONTENTS\s*$", re.MULTILINE),
     ChunkZone.BODY, "Table of Contents"),
    (re.compile(r"^\s*TABLE\s+OF\s+AUTHORITIES\s*$", re.MULTILINE),
     ChunkZone.BODY, "Table of Authorities"),
    # "INTEREST OF THE UNITED STATES" / "INTEREST OF AMICUS CURIAE" etc.
    (re.compile(r"^\s*INTEREST\s+OF\s+(?:THE\s+)?[A-Z][A-Z .,&-]{2,60}$", re.MULTILINE),
     ChunkZone.INTEREST, "Interest"),
    (re.compile(r"^\s*INTRODUCTION\s*$", re.MULTILINE),
     ChunkZone.STATEMENT, "Introduction"),
    (re.compile(r"^\s*STATEMENT\s+OF\s+JURISDICTION\s*$", re.MULTILINE),
     ChunkZone.STATEMENT, "Statement of Jurisdiction"),
    (re.compile(r"^\s*ISSUES\s+ON\s+APPEAL\s*$", re.MULTILINE),
     ChunkZone.STATEMENT, "Issues on Appeal"),
    (re.compile(r"^\s*STATEMENT(?:\s+OF\s+THE\s+CASE)?\s*$", re.MULTILINE),
     ChunkZone.STATEMENT, "Statement"),
    (re.compile(r"^\s*REASONS\s+FOR\s+GRANTING\s+THE\s+PETITION\s*$", re.MULTILINE),
     ChunkZone.ARGUMENT, "Reasons for Granting the Petition"),
    (re.compile(r"^\s*SUMMARY\s+OF\s+(?:THE\s+)?ARGUMENT\s*$", re.MULTILINE),
     ChunkZone.ARGUMENT, "Summary of Argument"),
    (re.compile(r"^\s*ARGUMENT\s*$", re.MULTILINE),
     ChunkZone.ARGUMENT, "Argument"),
    (re.compile(r"^\s*CONCLUSION\s*$", re.MULTILINE),
     ChunkZone.CONCLUSION, "Conclusion"),
    (re.compile(r"^\s*APPENDIX\s*$", re.MULTILINE),
     ChunkZone.APPENDIX, "Appendix"),
]

# Sub-headings inside a section. Three levels:
#   Level 1: Roman "I." / "II." / "III." — argument points
#   Level 2: Letter "A." / "B." / "C." / "D." — sub-points
#   Level 3: Arabic "1." / "2." — items under a letter sub-point
_ROMAN_RE = re.compile(r"^\s*([IVX]{1,4})\.\s+[A-Z][^\n]{4,160}$", re.MULTILINE)
_LETTER_RE = re.compile(r"^\s*([A-D])\.\s+[A-Z][^\n]{4,160}$", re.MULTILINE)
_NUMBER_RE = re.compile(r"^\s*(\d{1,2})\.\s+[a-zA-Z][^\n]{4,160}$", re.MULTILINE)

_BRIEF_SIGNALS = re.compile(
    r"\b(QUESTION(?:S)? PRESENTED|TABLE OF AUTHORITIES|SUMMARY OF (?:THE )?ARGUMENT|"
    r"INTEREST OF (?:THE )?[A-Z]|REASONS FOR GRANTING)"
)


class BriefSegmenter:
    """Detects brief-style structure with nested sub-sections."""

    @staticmethod
    def applies_when(raw: RawDocument) -> bool:
        head = raw.full_text[:8000].upper()
        hits = len(_BRIEF_SIGNALS.findall(head))
        return hits >= 2

    def segment(self, raw: RawDocument) -> SegmentedDocument:
        cleaned_pages = strip_page_chrome(list(raw.pages))
        cleaned_raw = raw.model_copy(
            update={
                "pages": cleaned_pages,
                "full_text": "\n".join(p.text for p in cleaned_pages),
            }
        )
        text = cleaned_raw.full_text
        offsets = build_page_offsets(cleaned_raw)

        # Step 1 — top-level heading hits.
        top_hits: list[tuple[int, ChunkZone, str]] = []
        for pat, zone, title in _HEADINGS:
            for m in pat.finditer(text):
                top_hits.append((m.start(), zone, title))
        top_hits.sort(key=lambda x: x[0])

        sections: list[Section] = []
        for i, (start, zone, title) in enumerate(top_hits):
            end = top_hits[i + 1][0] if i + 1 < len(top_hits) else len(text)
            parent = Section(
                path=(title,),
                title=title,
                zone=zone,
                page_start=page_index_for_offset(offsets, start),
                page_end=page_index_for_offset(offsets, max(end - 1, start)),
                start_offset=start,
                end_offset=end,
            )
            sections.append(parent)
            # Step 2 — expand nested sub-sections within this section only.
            sections.extend(
                _expand_subsections(text, parent, offsets)
            )

        if not sections:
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


# --- subsection expansion ----------------------------------------------------


def _expand_subsections(
    full_text: str, parent: Section, offsets: list[tuple[int, int]]
) -> list[Section]:
    """Detect I/II, A/B, 1/2 headings inside ``parent`` and return nested sections.

    Uses a single sorted sweep of all sub-heading matches and a level stack to
    close-and-open sections at the right boundaries. Result is a flat list
    where each item has a multi-segment ``path`` like ``("Argument", "I", "A", "1")``.
    """
    body = full_text[parent.start_offset : parent.end_offset]
    hits: list[tuple[int, int, str, str]] = []  # (start, level, label, kind)
    for m in _ROMAN_RE.finditer(body):
        hits.append((m.start(), 1, m.group(1), "roman"))
    for m in _LETTER_RE.finditer(body):
        hits.append((m.start(), 2, m.group(1), "letter"))
    for m in _NUMBER_RE.finditer(body):
        hits.append((m.start(), 3, m.group(1), "number"))
    hits.sort(key=lambda x: x[0])
    if not hits:
        return []

    # De-dup: if two regexes match at the same offset, keep the highest-level
    # one (roman > letter > number).
    filtered: list[tuple[int, int, str, str]] = []
    last_offset = -1
    for h in hits:
        if h[0] == last_offset:
            if h[1] < filtered[-1][1]:
                filtered[-1] = h
            continue
        filtered.append(h)
        last_offset = h[0]

    out: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, label) for active ancestors

    for i, (local_start, level, label, _kind) in enumerate(filtered):
        # Pop any ancestors at >= this level.
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, label))
        path = tuple([parent.title] + [lbl for _, lbl in stack])

        global_start = parent.start_offset + local_start
        # End at next sub-heading of same-or-higher rank, or parent end.
        end_local = parent.end_offset - parent.start_offset
        for j in range(i + 1, len(filtered)):
            if filtered[j][1] <= level:
                end_local = filtered[j][0]
                break
        global_end = parent.start_offset + end_local

        out.append(
            Section(
                path=path,
                title=label,
                zone=parent.zone,
                page_start=page_index_for_offset(offsets, global_start),
                page_end=page_index_for_offset(offsets, max(global_end - 1, global_start)),
                start_offset=global_start,
                end_offset=global_end,
            )
        )
    return out
