from __future__ import annotations

from legal_rag.domain import (
    ClassifiedQuery,
    PartyRole,
    QueryKind,
    RetrievalStrategy,
    RetrievedChunk,
)
from legal_rag.retrieval.hybrid import rrf_fuse
from legal_rag.retrieval.router import route


def _rc(chunk_id: str, score: float, sample_retrieved: RetrievedChunk) -> RetrievedChunk:
    chunk = sample_retrieved.chunk.model_copy(update={"chunk_id": chunk_id})
    return sample_retrieved.model_copy(update={"chunk": chunk, "score": score})


def test_rrf_fuses_two_lists(sample_retrieved: RetrievedChunk) -> None:
    dense = [_rc("a", 0.9, sample_retrieved), _rc("b", 0.7, sample_retrieved)]
    sparse = [_rc("b", 0.8, sample_retrieved), _rc("c", 0.6, sample_retrieved)]
    fused = rrf_fuse(dense, sparse, k=60)
    ids = [rc.chunk.chunk_id for rc in fused]
    assert set(ids) == {"a", "b", "c"}
    # 'b' appears in both and should rank first.
    assert ids[0] == "b"


def test_rrf_handles_empty_lists() -> None:
    assert rrf_fuse([], []) == []


def test_router_comparative_splits_by_party() -> None:
    q = ClassifiedQuery(
        text="how do petitioners and respondents differ on X?",
        kind=QueryKind.COMPARATIVE,
        parties_of_interest=(PartyRole.PETITIONER, PartyRole.RESPONDENT),
    )
    plans = route(q)
    assert len(plans) == 2
    assert all(p.strategy == RetrievalStrategy.HYBRID for p in plans)
    roles = {p.filters.party_roles for p in plans}
    assert (PartyRole.PETITIONER,) in roles
    assert (PartyRole.RESPONDENT,) in roles


def test_router_unanswerable_uses_sanity_probe() -> None:
    q = ClassifiedQuery(text="irrelevant question", kind=QueryKind.UNANSWERABLE)
    plans = route(q)
    assert len(plans) == 1
    assert plans[0].strategy == RetrievalStrategy.SANITY_PROBE


def test_router_multi_hop_strategy() -> None:
    q = ClassifiedQuery(text="citation chain", kind=QueryKind.MULTI_HOP)
    plans = route(q)
    assert plans[0].strategy == RetrievalStrategy.HYBRID_PLUS_GRAPH
