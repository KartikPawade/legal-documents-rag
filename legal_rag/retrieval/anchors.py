"""Anchor extraction.

Given a natural-language question, return ``doc_id`` values in the ingested
corpus that the question plausibly anchors on. Used by the citation-graph
retrieval path — lever 1.

Strategy is conservative and dependency-light:

1. Pull the corpus's ``(doc_id, case_name, case_number, title)`` rows from
   Postgres once (cached).
2. For each question, match against:
   * case_name tokens (``MACQUARIE``, ``UPRIGHT``, ``FACEBOOK``, etc.)
   * case_number string (``22-1165``, ``23-980``)
   * distinctive title words (``petbrief``, ``amicus``)
3. Return matched doc_ids in order of match confidence.

LLM-based extraction is a future upgrade — the deterministic matcher is
enough for the 5-doc seed corpus and catches the cases any entity-linker
would also catch.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocAnchor:
    doc_id: str
    case_name: str | None
    case_number: str | None
    title: str | None


def _distinctive_tokens(anchor: DocAnchor) -> set[str]:
    """Return query tokens distinctive enough to anchor on this doc.

    We lowercase and filter out generic words. A token is "distinctive" if it
    is >=4 chars and not a stopword. Case-number strings are kept verbatim.
    """
    out: set[str] = set()
    stop = {
        "the", "of", "and", "for", "inc", "corp", "ltd", "llc",
        "brief", "court", "case", "complaint", "opinion", "united",
        "states", "supreme", "petition", "respondent", "amicus",
    }
    sources = [anchor.case_name or "", anchor.title or ""]
    for s in sources:
        for tok in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", s.lower()):
            if tok in stop:
                continue
            out.add(tok)
    if anchor.case_number:
        out.add(anchor.case_number.lower())
    return out


def extract_doc_anchors(
    question: str, corpus: list[DocAnchor]
) -> list[str]:
    """Return doc_ids whose distinctive tokens appear in the question.

    Order is (a) exact case-number match, then (b) by count of distinctive
    token hits. Returns at most 5 doc_ids.
    """
    q_low = question.lower()
    scored: list[tuple[int, bool, str]] = []  # (hits, has_case_number, doc_id)
    for anchor in corpus:
        tokens = _distinctive_tokens(anchor)
        if not tokens:
            continue
        hits = sum(1 for t in tokens if t in q_low)
        has_num = bool(
            anchor.case_number
            and anchor.case_number.lower() in q_low
        )
        if hits or has_num:
            scored.append((hits, has_num, anchor.doc_id))
    scored.sort(key=lambda t: (t[1], t[0]), reverse=True)
    return [d for _, _, d in scored[:5]]
