"""Entity and citation extraction.

Uses ``eyecite`` for case citations, deterministic regex for statutes and
regulations, and a small LLM pass for party / court / judge resolution. The
enricher is domain-specific (US securities law here) and should be swapped
wholesale when targeting a different domain.
"""

from __future__ import annotations

import logging
import re

from legal_rag.domain import (
    Citation,
    EnrichedDocument,
    Entity,
    SegmentedDocument,
)

log = logging.getLogger(__name__)

_STATUTE_RE = re.compile(r"\b(\d{1,3})\s*U\.?S\.?C\.?\s*§+\s*(\d+[a-z]?(?:[-.]\d+)*)")
# "15 U.S.C. 78j(b)" without § sign, as used in some briefs.
_USC_BARE_RE = re.compile(
    r"\b(\d{1,3})\s+U\.?S\.?C\.?\s+(\d+[a-z]?(?:[\(\)\w\-\.]+)?)"
)
# "Section 10(b) of the Exchange Act" / "Section 17(a)(2) of the Securities Act"
_SECTION_OF_ACT_RE = re.compile(
    r"Section\s+(\d+(?:\(\w+\))*)\s+of\s+the\s+"
    r"(Exchange|Securities|Investment\s+Company|Advisers)\s+Act"
)
_CFR_RE = re.compile(r"\b(\d{1,3})\s*C\.?F\.?R\.?\s*§+\s*(\d+\.\d+(?:\([a-z0-9]+\))*)")
_REG_S_K_RE = re.compile(r"Item\s+\d+\s+of\s+Regulation\s+S-K", re.IGNORECASE)
_RULE_10B5_RE = re.compile(r"Rule\s+10b-5", re.IGNORECASE)

# Map from (section, act) → canonical U.S.C. reference, used to dedupe.
_ACT_TO_USC = {
    "Exchange": "15 U.S.C.",        # Exchange Act (1934)
    "Securities": "15 U.S.C.",      # Securities Act (1933)
    "Investment Company": "15 U.S.C.",
    "Advisers": "15 U.S.C.",
}


class EyeciteEnricher:
    """Primary enricher for US legal documents."""

    async def enrich(self, seg: SegmentedDocument) -> EnrichedDocument:
        text = seg.raw.full_text
        citations = self._extract_case_citations(text)
        statutes = self._extract_statutes(text)
        regulations = self._extract_regulations(text)
        entities = tuple(statutes) + tuple(regulations)
        return EnrichedDocument(
            segmented=seg,
            entities=entities,
            citations=tuple(citations),
        )

    # --- cases ---

    def _extract_case_citations(self, text: str) -> list[Citation]:
        try:
            from eyecite import get_citations
            from eyecite.models import CaseCitation
        except ImportError:  # pragma: no cover
            log.warning("eyecite unavailable; skipping case citation extraction")
            return []

        out: list[Citation] = []
        for c in get_citations(text):
            if not isinstance(c, CaseCitation):
                continue
            groups = c.groups or {}
            # ``matched_text()`` returns the actual substring as it appears
            # in the source — the string the chunker's substring scan uses
            # to find occurrences. ``str(c)`` returns eyecite's repr, which
            # never matches anything in the text.
            matched = c.matched_text() if hasattr(c, "matched_text") else None
            if not matched:
                continue
            try:
                volume = int(groups.get("volume")) if groups.get("volume") else None
            except (TypeError, ValueError):
                volume = None
            try:
                page = int(groups.get("page")) if groups.get("page") else None
            except (TypeError, ValueError):
                page = None
            out.append(
                Citation(
                    raw=matched,
                    canonical=matched,
                    reporter=groups.get("reporter"),
                    volume=volume,
                    page=page,
                )
            )
        return _dedupe_citations(out)

    # --- statutes ---

    def _extract_statutes(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        seen_canonical: set[str] = set()

        def _emit(raw: str, canonical: str, resolved_id: str) -> None:
            if canonical in seen_canonical:
                return
            seen_canonical.add(canonical)
            out.append(
                Entity(
                    kind="statute",
                    raw=raw,
                    canonical=canonical,
                    resolved_id=resolved_id,
                )
            )

        # "15 U.S.C. § 78j(b)" — canonical form
        for m in _STATUTE_RE.finditer(text):
            canonical = f"{m.group(1)} U.S.C. § {m.group(2)}"
            _emit(m.group(0), canonical, f"statute:{canonical}")

        # "15 U.S.C. 78j(b)" — same thing without §
        for m in _USC_BARE_RE.finditer(text):
            canonical = f"{m.group(1)} U.S.C. § {m.group(2)}"
            _emit(m.group(0), canonical, f"statute:{canonical}")

        # "Section 10(b) of the Exchange Act" — human form. Canonicalize as
        # "Section 10(b) (Exchange Act)" so it dedupes with itself but not
        # with the Act-agnostic "15 U.S.C. § 78j(b)" form (which is the
        # underlying citation — we keep both, they're distinct references).
        for m in _SECTION_OF_ACT_RE.finditer(text):
            section = m.group(1)
            act = re.sub(r"\s+", " ", m.group(2))
            canonical = f"Section {section} ({act} Act)"
            _emit(m.group(0), canonical, f"statute:{canonical}")

        for m in _RULE_10B5_RE.finditer(text):
            _emit(m.group(0), "Rule 10b-5", "statute:17-cfr-240.10b-5")

        return out

    def _extract_regulations(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        seen: set[str] = set()
        for m in _CFR_RE.finditer(text):
            raw = m.group(0)
            canonical = f"{m.group(1)} C.F.R. § {m.group(2)}"
            if canonical in seen:
                continue
            seen.add(canonical)
            out.append(
                Entity(
                    kind="regulation",
                    raw=raw,
                    canonical=canonical,
                    resolved_id=f"regulation:{canonical}",
                )
            )
        for m in _REG_S_K_RE.finditer(text):
            canonical = re.sub(r"\s+", " ", m.group(0))
            if canonical in seen:
                continue
            seen.add(canonical)
            out.append(
                Entity(
                    kind="regulation",
                    raw=m.group(0),
                    canonical=canonical,
                    resolved_id=f"regulation:{canonical.lower().replace(' ', '-')}",
                )
            )
        return out


def _dedupe_citations(citations: list[Citation]) -> list[Citation]:
    seen: set[tuple[str | None, int | None, int | None]] = set()
    out: list[Citation] = []
    for c in citations:
        key = (c.reporter, c.volume, c.page)
        if key in seen and key != (None, None, None):
            continue
        seen.add(key)
        out.append(c)
    return out
