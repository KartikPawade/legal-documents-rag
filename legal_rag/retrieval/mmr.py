"""Maximal Marginal Relevance diversification.

Reranker outputs are optimised for per-candidate relevance. For questions
whose answer legitimately spans multiple documents or sub-sections
(comparative, multi-hop, aggregative), the reranker can pack the top-k with
near-synonymous chunks from the strongest doc and starve the other docs
that the answer needs. MMR pushes diversity into the top-k while keeping
relevance dominant.

This implementation uses a **text-based Jaccard on 3-word shingles** as the
candidate-similarity proxy. That avoids any extra embedding call per query
and is accurate enough — two chunks that discuss the same cited case in
similar language score high, two chunks that cite completely different
sources score low. We already compute the same shingles at ingest time for
MinHash dedup, so the implementation is consistent.
"""

from __future__ import annotations

import re
from functools import lru_cache

from legal_rag.domain import RetrievedChunk

_WORD_RE = re.compile(r"\w+")


@lru_cache(maxsize=2048)
def _shingles(text: str, n: int = 3) -> frozenset[str]:
    words = _WORD_RE.findall(text.lower())
    return frozenset(
        " ".join(words[i : i + n]) for i in range(max(0, len(words) - n + 1))
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def mmr_rerank(
    candidates: list[RetrievedChunk],
    *,
    k: int,
    lambda_: float = 0.6,
) -> list[RetrievedChunk]:
    """Return the top ``k`` by MMR.

    ``lambda_ = 1`` is pure relevance (standard rerank order). ``lambda_ = 0``
    is pure diversity. 0.6 is relevance-dominant with meaningful diversity
    pressure — tune on your eval set.

    Uses each chunk's ``rerank_score`` (falling back to ``score``) as the
    relevance signal, and 3-shingle Jaccard on chunk text for similarity.
    """
    if not candidates:
        return []
    if k >= len(candidates):
        return list(candidates)

    def _relevance(rc: RetrievedChunk) -> float:
        return float(rc.rerank_score if rc.rerank_score is not None else rc.score)

    # Pre-shingle each candidate.
    shingles: list[frozenset[str]] = [_shingles(c.chunk.text) for c in candidates]

    selected: list[int] = []
    remaining = list(range(len(candidates)))

    while len(selected) < k and remaining:
        best_score = float("-inf")
        best_i = remaining[0]
        best_pos = 0
        for pos, i in enumerate(remaining):
            rel = _relevance(candidates[i])
            if not selected:
                score = rel
            else:
                max_sim = max(_jaccard(shingles[i], shingles[j]) for j in selected)
                score = lambda_ * rel - (1 - lambda_) * max_sim
            if score > best_score:
                best_score = score
                best_i = i
                best_pos = pos
        selected.append(best_i)
        remaining.pop(best_pos)

    return [candidates[i] for i in selected]
