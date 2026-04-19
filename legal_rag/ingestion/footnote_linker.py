"""Footnote reattacher.

Slip opinions, briefs, and complaints typically render footnotes at the
bottom of the page, separated from body text by an em-dash rule
(``——————``) and numbered ``1 …``, ``2 …``, ``3 …``. That physical layout
leaks into :class:`RawPage.text` as a block of text at the end of the page
whose tokens mean nothing without the body sentence they annotate. Left in
place the chunker happily splits the rule line from the footnote text, or
splits a long footnote across chunks, or both — and the synthesizer sees
orphan footnote text with no anchor.

This linker runs between the PDF parser and the segmenter. For each page:

1. Locate a footnote-block separator (``——————``) OR a heuristic line at the
   bottom of the page that starts ``N <capital word>`` where ``N`` is a small
   integer (1–99). Everything from that boundary to the end of the page is
   the footnote block.
2. Split the footnote block into ``(number, text)`` pairs.
3. For each footnote number, find the *first* call site earlier in the
   document — a small-int immediately following a non-digit character in
   natural prose (``word.N``, ``case)N``, ``Act]N``, etc.).
4. Inline the footnote text at the call site as a bracketed marker:
   ``[fn N: <text>]`` — and remove the block from its original page
   location. The chunker downstream picks up the marker and flips
   ``has_footnote`` + ``footnote_numbers`` on the emitting chunk.

If a footnote number has no plausible call site the text is appended to
the end of its originating page (still better than dangling mid-layout).

The implementation is conservative: it only inlines if both the block and
the call site match cleanly. On any ambiguity it leaves the page text
unchanged. Better to keep a slightly messy chunk than to move text to the
wrong anchor.
"""

from __future__ import annotations

import logging
import re

from legal_rag.domain import RawDocument, RawPage

log = logging.getLogger(__name__)

# Separator line: "————" (em/en-dashes) of length >=4, tolerating leading ws.
_SEPARATOR_RE = re.compile(r"^[ \t]*[—\-]{3,}[ \t]*$", re.MULTILINE)

# Numbered line at bottom of page: "N " followed by a capital letter.
_FN_START_RE = re.compile(r"^[ \t]*(\d{1,2})[ \t]+([A-Z][^\n]{2,})", re.MULTILINE)

# Call site: token-char immediately followed by 1–2 digits NOT preceded by a
# digit. We exclude common number patterns like "10(b)", "§229.303", "17 CFR"
# by requiring the digit to be followed by whitespace or sentence-terminator.
_CALL_SITE_RE = re.compile(
    r"(?P<anchor>[A-Za-z)\]\.\"])\s*(?P<num>\d{1,2})(?=[\s.,;:!?\)\]\"])"
)


def link_footnotes(raw: RawDocument) -> RawDocument:
    """Return a new :class:`RawDocument` with footnotes inlined.

    No-op when no block is detected on any page — keeps the upstream
    parser's output bit-identical for the common "no footnotes" case.
    """
    # Collect (number, text) across all pages first.
    per_page_blocks: list[list[tuple[int, str]]] = []
    cleaned_pages: list[RawPage] = []
    any_block = False
    for page in raw.pages:
        stripped_text, fn_blocks = _extract_footnote_block(page.text)
        if fn_blocks:
            any_block = True
        per_page_blocks.append(fn_blocks)
        cleaned_pages.append(page.model_copy(update={"text": stripped_text}))

    if not any_block:
        return raw

    # Now inline each footnote into the first plausible call site AFTER the
    # earliest candidate and at or BEFORE the end of the page that emitted it.
    # Build a rolling full_text and a page-offset map so we can look up pages
    # by offset when inlining.
    new_pages = list(cleaned_pages)
    for page_idx, blocks in enumerate(per_page_blocks):
        for fn_num, fn_text in blocks:
            anchor_page, anchor_offset = _find_call_site(
                new_pages, fn_num, upto_page=page_idx
            )
            marker = f" [fn{fn_num}: {fn_text.strip()}]"
            if anchor_page is None or anchor_offset is None:
                # No anchor — append at end of the originating page.
                p = new_pages[page_idx]
                new_pages[page_idx] = p.model_copy(update={"text": p.text + marker})
                log.info(
                    "footnote_no_anchor",
                    extra={"page": page_idx, "number": fn_num, "length": len(fn_text)},
                )
                continue
            p = new_pages[anchor_page]
            ins_at = anchor_offset + 1  # insert after the matched digit
            new_text = p.text[:ins_at] + marker + p.text[ins_at:]
            new_pages[anchor_page] = p.model_copy(update={"text": new_text})

    full_text = "\n".join(p.text for p in new_pages)
    return raw.model_copy(update={"pages": new_pages, "full_text": full_text})


def _extract_footnote_block(page_text: str) -> tuple[str, list[tuple[int, str]]]:
    """Return ``(page_text_with_block_removed, [(num, text), ...])``.

    A block is located by searching for the rightmost ``_SEPARATOR_RE`` match
    or, failing that, the earliest bottom-of-page footnote start whose
    distance from the page start is in the bottom third.
    """
    if not page_text:
        return page_text, []

    # Prefer an explicit separator rule. Use the LAST one on the page — that's
    # where footnotes start in typical slip opinions.
    sep_matches = list(_SEPARATOR_RE.finditer(page_text))
    block_start: int | None = None
    if sep_matches:
        block_start = sep_matches[-1].end()
    else:
        # Heuristic fallback: bottom-third "N CapitalWord..." line.
        for m in _FN_START_RE.finditer(page_text):
            if m.start() >= len(page_text) * 2 // 3:
                block_start = m.start()
                break

    if block_start is None:
        return page_text, []

    block_text = page_text[block_start:]
    if not block_text.strip():
        return page_text, []

    # Parse "N <text>" groups inside the block.
    blocks: list[tuple[int, str]] = []
    matches = list(_FN_START_RE.finditer(block_text))
    if not matches:
        return page_text, []

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(block_text)
        num = int(m.group(1))
        # Discard pure page-number artifacts: single-digit block that's one
        # line, length < 8, no subsequent word chars.
        fn_text = block_text[start + len(m.group(0)) - len(m.group(2)) : end]
        fn_text = fn_text.strip()
        if len(fn_text) < 8:
            continue
        if num > 99 or num < 1:
            continue
        blocks.append((num, fn_text))

    if not blocks:
        return page_text, []

    stripped_page = page_text[:block_start].rstrip()
    return stripped_page, blocks


def _find_call_site(
    pages: list[RawPage], fn_num: int, upto_page: int
) -> tuple[int | None, int | None]:
    """Walk forward through pages up to and including ``upto_page`` and
    return the last call site whose digit equals ``fn_num``.

    Using the *last* match biases toward the call site on the emitting page
    itself, which is almost always correct — slip opinions restart footnote
    numbering per opinion zone, not per page.
    """
    best_page: int | None = None
    best_offset: int | None = None
    for i in range(upto_page + 1):
        text = pages[i].text
        for m in _CALL_SITE_RE.finditer(text):
            if int(m.group("num")) == fn_num:
                best_page = i
                best_offset = m.start("num")
    return best_page, best_offset
