"""Fuzzy case-name resolver.

Maps short classifier mentions (e.g. "Macquarie", "Facebook v. Amalgamated")
to canonical case names stored in the corpus. Used by the router to populate
``RetrievalFilters.case_names`` as a soft-boost ``should`` condition in Qdrant,
so retrieval is guided toward the named case without hard-excluding other results.

Design constraints:
* Pure computation over in-memory data — no I/O, no LLM.
* Silently drops mentions that don't meet the confidence threshold rather than
  pushing a wrong filter that would exclude every relevant chunk.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz, process

_MIN_SCORE = 80  # below this the match is unreliable; drop rather than filter wrong


def resolve_case_names(
    mentions: tuple[str, ...],
    canonical_names: list[str],
) -> tuple[str, ...]:
    """Return canonical case names that best fuzzy-match each mention.

    Args:
        mentions: short-form names extracted by the classifier (e.g. ``("Macquarie",)``).
        canonical_names: authoritative names from the corpus (e.g.
            ``"MACQUARIE INFRASTRUCTURE CORP. v. MOAB PARTNERS, L. P."``).

    Returns:
        Deduplicated tuple of matched canonical names in mention order.
        Empty tuple if no mention reaches the confidence threshold.
    """
    if not mentions or not canonical_names:
        return ()

    norm_to_canon = {_normalize(c): c for c in canonical_names}
    norm_list = list(norm_to_canon.keys())

    resolved: list[str] = []
    for mention in mentions:
        match = process.extractOne(
            _normalize(mention),
            norm_list,
            scorer=fuzz.partial_ratio,
            score_cutoff=_MIN_SCORE,
        )
        if match is not None:
            resolved.append(norm_to_canon[match[0]])

    # Deduplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for name in resolved:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[,;.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
