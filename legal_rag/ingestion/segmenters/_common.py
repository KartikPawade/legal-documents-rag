"""Shared helpers used by every segmenter."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from legal_rag.domain import RawDocument, RawPage


@dataclass(frozen=True)
class PageSpan:
    """A zone located by page+offset, resolved to global offsets on full_text."""

    page_start: int
    page_end: int
    start_offset: int
    end_offset: int


def build_page_offsets(raw: RawDocument) -> list[tuple[int, int]]:
    """Return ``(start, end)`` offsets into ``raw.full_text`` for each page."""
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
    for i, (s, e) in enumerate(offsets):
        if s <= pos <= e:
            return i
    return len(offsets) - 1


_PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")
# Lines like "Slip Opinion" + page-numbering glyphs leaked through pdfplumber.
_TRIVIAL_CHROME_RE = re.compile(
    r"^\s*(?:Slip Opinion|Cite as:|Page \d+ of \d+|\d{1,4}\s*[/|]\s*\d{1,4})\s*$",
    re.IGNORECASE,
)


def strip_page_chrome(pages: list[RawPage]) -> list[RawPage]:
    """Strip page chrome in two always-running passes.

    Pass 1 (always): remove bare page numbers and trivial running-glyph lines
    — applies regardless of whether repeated-chrome detection fires, so
    corpora that happen to lack common headers still get cleaned.

    Pass 2 (≥4 pages): detect lines appearing as the first or last non-empty
    line on ≥25% of pages and remove them. Legal docs frequently use
    alternating-page running heads, so the 25% threshold is more permissive
    than the earlier 40%.
    """
    pages = [_strip_trivial(p) for p in pages]

    if len(pages) >= 4:
        chrome = _detect_repeated_chrome(pages, share=0.25)
        if chrome:
            pages = [_strip_chrome_lines(p, chrome) for p in pages]
    return pages


def _strip_trivial(p: RawPage) -> RawPage:
    kept = [
        ln for ln in p.text.splitlines()
        if not _PAGE_NUM_RE.match(ln) and not _TRIVIAL_CHROME_RE.match(ln)
    ]
    return p.model_copy(update={"text": "\n".join(kept)})


def _detect_repeated_chrome(pages: list[RawPage], share: float) -> set[str]:
    first_counter: Counter[str] = Counter()
    last_counter: Counter[str] = Counter()
    for p in pages:
        lines = [ln.strip() for ln in p.text.splitlines() if ln.strip()]
        if not lines:
            continue
        first_counter[lines[0]] += 1
        last_counter[lines[-1]] += 1
    threshold = max(2, int(len(pages) * share))
    return (
        {ln for ln, c in first_counter.items() if c >= threshold}
        | {ln for ln, c in last_counter.items() if c >= threshold}
    )


def _strip_chrome_lines(p: RawPage, chrome: set[str]) -> RawPage:
    filtered = [ln for ln in p.text.splitlines() if ln.strip() not in chrome]
    return p.model_copy(update={"text": "\n".join(filtered)})


HEADING_NUMERIC = re.compile(r"^\s*(?:[IVXLC]+\.|[A-Z]\.|\d+\.)\s+.+$", re.MULTILINE)
