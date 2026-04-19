"""Element-based segmenter.

Uses the typed element list from unstructured (Title, NarrativeText, ListItem …)
instead of regex boundary detection.  The core insight is that unstructured
already classifies element types with higher fidelity than our v1 regex
segmenters:

  - Header / Footer        → already stripped by parser.py
  - Title                  → section boundary (maps to Section)
  - NarrativeText / Text   → body content
  - ListItem               → numbered paragraphs in complaints / list items in briefs
  - Table                  → structured table content

Doc-type detection uses the same signals as v1 triage (text patterns in the
first ~6 KB) to decide how aggressively to split and which zones to assign.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from legal_rag.domain import ChunkZone, RawDocument, Section, SegmentedDocument
from legal_rag.ingestion.utils import build_page_offsets, page_index_for_offset

log = logging.getLogger(__name__)

# ---- doc-type detection signals ------------------------------------------------

_DC_OPINION_RE = re.compile(
    r"MEMORANDUM\s+(?:OPINION|AND\s+ORDER)|IN THE UNITED STATES DISTRICT COURT",
    re.IGNORECASE,
)
_SCOTUS_OPINION_RE = re.compile(
    r"(?:Slip Opinion|OCTOBER TERM|SUPREME COURT OF THE UNITED STATES)",
    re.IGNORECASE,
)
# Complaint requires both SEC + explicit complaint word — avoids matching briefs
# that merely discuss SEC rules in their first few pages.
_COMPLAINT_RE = re.compile(
    r"(?:SECURITIES AND EXCHANGE COMMISSION|SEC)\s*[,\n].*?(?:COMPLAINT|Plaintiff)",
    re.IGNORECASE | re.DOTALL,
)
_BRIEF_RE = re.compile(
    r"BRIEF FOR THE (?:PETITIONER|RESPONDENT|UNITED STATES|AMICI?)",
    re.IGNORECASE,
)

# ---- zone mapping for legal section titles ------------------------------------

_ZONE_PATTERNS: list[tuple[re.Pattern[str], ChunkZone]] = [
    (re.compile(r"^syllabus$", re.IGNORECASE), ChunkZone.SYLLABUS),
    (re.compile(r"question presented", re.IGNORECASE), ChunkZone.QUESTION_PRESENTED),
    (re.compile(r"table of contents", re.IGNORECASE), ChunkZone.BODY),
    (re.compile(r"table of authorities", re.IGNORECASE), ChunkZone.BODY),
    (re.compile(r"^statement", re.IGNORECASE), ChunkZone.STATEMENT),
    (re.compile(r"summary of the argument", re.IGNORECASE), ChunkZone.ARGUMENT),
    (re.compile(r"^argument$", re.IGNORECASE), ChunkZone.ARGUMENT),
    (re.compile(r"^conclusion$", re.IGNORECASE), ChunkZone.CONCLUSION),
    (re.compile(r"^introduction$", re.IGNORECASE), ChunkZone.BODY),
    (re.compile(r"^preamble$", re.IGNORECASE), ChunkZone.BODY),
    (re.compile(r"factual\s+(?:background|allegations|history)", re.IGNORECASE), ChunkZone.BODY),
    (re.compile(r"^(?:background|discussion|analysis|findings)", re.IGNORECASE), ChunkZone.BODY),
    (re.compile(r"opinion of the court", re.IGNORECASE), ChunkZone.OPINION),
    (re.compile(r"(?:dissenting|concurring) opinion", re.IGNORECASE), ChunkZone.OPINION),
    (re.compile(r"claims for relief|causes of action", re.IGNORECASE), ChunkZone.ARGUMENT),
]

# Title text patterns that should be SKIPPED as section boundaries
_SKIP_TITLE_RE = re.compile(
    r"^(?:"
    r"v\.$"                             # "v." separator in case captions
    r"|Defendants?\.$"
    r"|Plaintiffs?\.$"
    r"|Respondents?\.$"
    r"|Petitioners?\.$"
    r"|Counsel of Record"
    r"|(?:Deputy\s+)?Solicitor(?:\s+General)?"
    r"|(?:Deputy\s+)?Attorney General"
    r"|Assistant\s+(?:to the\s+)?(?:Solicitor|General|Attorney)"
    r"|Senior\s+Appellate\s+Counsel"
    r"|No\.\s+\d"                       # case number line
    r"|(?:OCTOBER|NOVEMBER|DECEMBER|JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER)\s+(?:TERM|\d{4})"
    r"|\([Ss]lip [Oo]pinion\)"
    r"|JURY TRIAL DEMANDED"
    r"|Suite\s+\d"                      # address line
    r"|Washington,\s+D\.?C"
    r"|General$"                        # standalone "General" from broken counsel line
    r"|Commission$"                     # standalone "Commission"
    r")",
    re.IGNORECASE,
)

# Title elements that qualify as genuine legal section headings
_LEGAL_HEADING_RE = re.compile(
    r"^(?:"
    # Known section keyword headings (all-caps or title-case)
    r"(?:QUESTION|QUESTIONS)\s+PRESENTED"
    r"|TABLE\s+OF\s+(?:CONTENTS|AUTHORITIES)"
    r"|(?:SUMMARY\s+OF\s+(?:THE\s+)?)?ARGUMENT"
    r"|CONCLUSION"
    r"|STATEMENT(?:\s+OF\s+(?:THE\s+CASE|FACTS))?"
    r"|INTRODUCTION"
    r"|INTEREST\s+OF\s+(?:THE\s+)?(?:UNITED\s+STATES|AMICI)"
    r"|PARTIES\s+TO\s+THE"
    r"|OPINIONS\s+BELOW"
    r"|JURISDICTION"
    r"|STATUTORY\s+AND\s+REGULATORY"
    r"|BACKGROUND"
    r"|DISCUSSION"
    r"|ANALYSIS"
    r"|FINDINGS"
    r"|STANDARD\s+OF\s+REVIEW"
    r"|LEGAL\s+(?:STANDARD|ANALYSIS|FRAMEWORK)"
    r"|PROCEDURAL\s+(?:BACKGROUND|HISTORY)"
    r"|APPLICABLE\s+LAW"
    r"|MEMORANDUM\s+OPINION"
    r"|OPINION\s+OF\s+THE\s+COURT"
    r"|(?:DISSENTING|CONCURRING)\s+OPINION"
    r"|SYLLABUS"
    r"|SUMMARY"
    r"|VIOLATIONS?"
    r"|RELIEF\s+REQUESTED|PRAYER\s+FOR\s+RELIEF"
    r"|FIRST\s+AMENDED\s+COMPLAINT|AMENDED\s+COMPLAINT|COMPLAINT"
    r"|JURISDICTION\s+AND\s+VENUE"
    r"|PARTIES"
    r"|FACTUAL\s+ALLEGATIONS"
    r"|CLAIMS?\s+FOR\s+RELIEF"
    # Roman numeral headings: I. Background, II. Analysis, etc.
    r"|[IVXLC]+\.\s+\S"
    # Letter sub-sections: A. ..., B. ...
    r"|[A-Z]\.\s+\S"
    # Case name lines used as section starts (e.g. Macquarie v. Moab → syllabus preamble)
    r"|[A-Z][A-Z\s]+\s+v\.\s+[A-Z]"
    r")",
    re.IGNORECASE,
)

# Minimum body chars to keep a section as its own (rather than fold into previous)
_MIN_SECTION_CHARS = 100

# Target chars per packed-paragraph group in complaints
_COMPLAINT_TARGET_CHARS = 500 * 4  # ~500 tokens × 4 chars/token


def _detect_zone(title: str) -> ChunkZone:
    for pattern, zone in _ZONE_PATTERNS:
        if pattern.search(title.strip()):
            return zone
    # Roman numeral or letter subsections → ARGUMENT or BODY depending on context
    if re.match(r"^\s*[IVXLC]+\.\s", title):
        return ChunkZone.BODY
    if re.match(r"^\s*[A-Z]\.\s", title):
        return ChunkZone.ARGUMENT
    return ChunkZone.BODY


def _is_numbered_paragraph(text: str) -> bool:
    """True if text looks like a complaint numbered paragraph: '1. ...' or '42. ...'"""
    return bool(re.match(r"^\s*\d{1,3}\.\s+\S", text))


class ElementSegmenter:
    """Converts unstructured content elements into a :class:`SegmentedDocument`.

    Dispatches internally by detected doc type:
    - SCOTUS opinion → syllabus + opinion sections
    - District court opinion → Roman-numeral sections
    - Brief / amicus → outline hierarchy from Title elements
    - Complaint → numbered paragraph groups (like v1 complaint_segmenter)
    - Generic → Title-boundary sections with BODY zone
    """

    def segment(
        self,
        raw: RawDocument,
        elements: list[Any],
    ) -> SegmentedDocument:
        head = raw.full_text[:6000]

        # Brief / amicus checked FIRST — a brief about SEC law mentions
        # "Securities and Exchange Commission" but is NOT a complaint.
        if _BRIEF_RE.search(head):
            log.debug("segmenter_dispatch: brief")
            return self._segment_title_based(raw, elements, skip_small=False)

        if _COMPLAINT_RE.search(head):
            log.debug("segmenter_dispatch: complaint")
            return self._segment_complaint(raw, elements)

        if _DC_OPINION_RE.search(head):
            log.debug("segmenter_dispatch: district_court")
            return self._segment_title_based(raw, elements, skip_small=True)

        if _SCOTUS_OPINION_RE.search(head):
            log.debug("segmenter_dispatch: scotus_opinion")
            return self._segment_title_based(raw, elements, skip_small=True)

        log.debug("segmenter_dispatch: generic")
        return self._segment_title_based(raw, elements, skip_small=True)

    # ------------------------------------------------------------------ #
    # Title-boundary segmentation (opinions, briefs, district court)      #
    # ------------------------------------------------------------------ #

    def _segment_title_based(
        self,
        raw: RawDocument,
        elements: list[Any],
        *,
        skip_small: bool,
    ) -> SegmentedDocument:
        from collections import Counter
        text = raw.full_text
        offsets = build_page_offsets(raw)

        # Detect running headers: same title text on 3+ different pages → chrome.
        # Count unique page numbers per title to distinguish legitimate repeated
        # headings (e.g. "Syllabus" only on page 1) from running headers.
        from collections import defaultdict as _dd
        title_pages: dict[str, set[int]] = _dd(set)
        for e in elements:
            if type(e).__name__ == "Title":
                t = (e.text or "").strip()
                pg = getattr(e.metadata, "page_number", None) or 0
                if t:
                    title_pages[t].add(pg)
        # Running headers: repeated on 3+ different pages AND not a recognised
        # legal section heading (e.g. "Opinion of the Court" repeats as a page
        # header in SCOTUS opinions but IS a legitimate section boundary).
        running_headers = {
            t for t, pgs in title_pages.items()
            if len(pgs) >= 3 and not _LEGAL_HEADING_RE.match(t)
        }

        # Collect candidate boundaries from Title elements that match legal headings
        boundaries: list[tuple[int, str, ChunkZone]] = [(0, "Preamble", ChunkZone.BODY)]

        search_cursor = 0
        for elem in elements:
            if type(elem).__name__ != "Title":
                continue
            title_text = (elem.text or "").strip()
            if not title_text or len(title_text) < 4:
                continue
            if _SKIP_TITLE_RE.match(title_text):
                continue
            if title_text in running_headers:
                continue
            if not _LEGAL_HEADING_RE.match(title_text):
                continue  # not a recognisable legal section heading

            # Find this title in the full text (search forward to handle repeats)
            escaped = re.escape(title_text[:60])
            m = re.search(escaped, text[search_cursor:], re.IGNORECASE)
            if not m:
                continue
            pos = search_cursor + m.start()
            zone = _detect_zone(title_text)
            boundaries.append((pos, title_text, zone))
            search_cursor = pos  # advance cursor past this hit

        # Deduplicate by position, keep last title at each position
        seen: dict[int, tuple[str, ChunkZone]] = {}
        for pos, title, zone in boundaries:
            seen[pos] = (title, zone)
        boundaries = sorted((p, t, z) for p, (t, z) in seen.items())

        sections = self._boundaries_to_sections(boundaries, text, offsets, skip_small=skip_small)

        if not sections:
            return _single_body(raw)

        return SegmentedDocument(raw=raw, sections=tuple(sections))

    # ------------------------------------------------------------------ #
    # Complaint segmentation — numbered ¶ groups                          #
    # ------------------------------------------------------------------ #

    def _segment_complaint(
        self,
        raw: RawDocument,
        elements: list[Any],
    ) -> SegmentedDocument:
        """Build sections from ListItem + NarrativeText numbered paragraphs.

        Individual numbered paragraphs are detected via ListItem elements and
        NarrativeText elements whose text starts with ``\\d+.``. They are then
        packed into groups up to _COMPLAINT_TARGET_CHARS to match v1 behaviour.
        Title elements become named section headings before the ¶ groups.
        """
        text = raw.full_text
        offsets = build_page_offsets(raw)

        # Two passes: collect named section headings AND numbered paragraphs
        named_boundaries: list[tuple[int, str, ChunkZone]] = [(0, "Preamble", ChunkZone.BODY)]
        para_boundaries: list[tuple[int, str]] = []

        search_cursor = 0
        for elem in elements:
            etype = type(elem).__name__
            etext = (elem.text or "").strip()
            if not etext:
                continue

            if etype == "Title" and not _SKIP_TITLE_RE.match(etext):
                escaped = re.escape(etext[:60])
                m = re.search(escaped, text[search_cursor:], re.IGNORECASE)
                if m:
                    pos = search_cursor + m.start()
                    named_boundaries.append((pos, etext, _detect_zone(etext)))
                    search_cursor = pos

            elif etype in ("ListItem", "NarrativeText") and _is_numbered_paragraph(etext):
                escaped = re.escape(etext[:60])
                m = re.search(escaped, text[search_cursor:], re.IGNORECASE)
                if m:
                    pos = search_cursor + m.start()
                    num_match = re.match(r"^\s*(\d{1,3})\.", etext)
                    label = f"¶{num_match.group(1)}" if num_match else f"¶?"
                    para_boundaries.append((pos, label))
                    search_cursor = pos

        if not para_boundaries:
            # No numbered paragraphs found — fall back to title-based segmentation
            return self._segment_title_based(raw, elements, skip_small=True)

        # Build individual paragraph sections
        all_paras: list[Section] = []
        for i, (start, label) in enumerate(para_boundaries):
            end = para_boundaries[i + 1][0] if i + 1 < len(para_boundaries) else len(text)
            ps = page_index_for_offset(offsets, start)
            pe = page_index_for_offset(offsets, max(end - 1, start))
            all_paras.append(Section(
                path=(label,),
                title=f"Paragraph {label[1:]}",
                zone=ChunkZone.PARAGRAPH,
                page_start=ps,
                page_end=pe,
                start_offset=start,
                end_offset=end,
            ))

        # Pack paragraphs into groups (same logic as v1 complaint_segmenter)
        packed_paras = _pack_paragraphs(all_paras)

        # Merge named sections + packed paragraphs, sorted by offset
        named_sections = self._boundaries_to_sections(
            named_boundaries, text, offsets, skip_small=True
        )

        # Keep named sections that appear BEFORE the first paragraph
        first_para_start = para_boundaries[0][0] if para_boundaries else len(text)
        pre_sections = [s for s in named_sections if s.start_offset < first_para_start]

        all_sections = sorted(
            pre_sections + packed_paras,
            key=lambda s: s.start_offset,
        )

        if not all_sections:
            return _single_body(raw)

        return SegmentedDocument(raw=raw, sections=tuple(all_sections))

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _boundaries_to_sections(
        self,
        boundaries: list[tuple[int, str, ChunkZone]],
        text: str,
        offsets: list[tuple[int, int]],
        *,
        skip_small: bool,
    ) -> list[Section]:
        sections: list[Section] = []
        for i, (start, title, zone) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
            body = text[start:end].strip()
            if skip_small and len(body) < _MIN_SECTION_CHARS and i < len(boundaries) - 1:
                continue
            ps = page_index_for_offset(offsets, start)
            pe = page_index_for_offset(offsets, max(end - 1, start))
            sections.append(Section(
                path=(title,),
                title=title,
                zone=zone,
                page_start=ps,
                page_end=pe,
                start_offset=start,
                end_offset=end,
            ))
        return sections


# ---- complaint paragraph packing -------------------------------------------


def _pack_paragraphs(sections: list[Section]) -> list[Section]:
    """Merge consecutive ¶ sections up to _COMPLAINT_TARGET_CHARS."""
    packed: list[Section] = []
    group: list[Section] = []
    group_chars = 0

    for sec in sections:
        sec_chars = sec.end_offset - sec.start_offset
        if group and group_chars + sec_chars > _COMPLAINT_TARGET_CHARS:
            packed.append(_fuse(group))
            group = [sec]
            group_chars = sec_chars
        else:
            group.append(sec)
            group_chars += sec_chars

    if group:
        packed.append(_fuse(group))
    return packed


def _fuse(group: list[Section]) -> Section:
    if len(group) == 1:
        return group[0]
    first, last = group[0], group[-1]
    label = f"{first.path[0]}-{last.path[0]}"
    return Section(
        path=(label,),
        title=f"Paragraphs {label}",
        zone=ChunkZone.PARAGRAPH,
        page_start=first.page_start,
        page_end=last.page_end,
        start_offset=first.start_offset,
        end_offset=last.end_offset,
    )


def _single_body(raw: RawDocument) -> SegmentedDocument:
    return SegmentedDocument(
        raw=raw,
        sections=(Section(
            path=("Body",),
            title="Body",
            zone=ChunkZone.BODY,
            page_start=0,
            page_end=max(len(raw.pages) - 1, 0),
            start_offset=0,
            end_offset=len(raw.full_text),
        ),),
    )
