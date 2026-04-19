from __future__ import annotations

import pytest

from legal_rag.domain import Chunk, DocumentMetadata, DocumentType, PartyRole
from legal_rag.domain.models import (
    compute_chunk_id,
    compute_doc_id,
    merge_retrieved,
)


def test_doc_id_is_deterministic() -> None:
    a = compute_doc_id(b"hello world", schema_version=1)
    b = compute_doc_id(b"hello world", schema_version=1)
    assert a == b
    assert compute_doc_id(b"hello world", schema_version=2) != a


def test_chunk_id_is_deterministic() -> None:
    a = compute_chunk_id("doc", ("A", "1"), 100)
    b = compute_chunk_id("doc", ("A", "1"), 100)
    assert a == b
    assert compute_chunk_id("doc", ("A", "2"), 100) != a


def test_models_are_frozen(sample_chunk: Chunk) -> None:
    with pytest.raises(Exception):
        sample_chunk.text = "mutated"  # type: ignore[misc]


def test_metadata_default_unknown() -> None:
    md = DocumentMetadata()
    assert md.doc_type is DocumentType.OTHER
    assert md.party_role is PartyRole.UNKNOWN


def test_merge_retrieved_dedupes_and_keeps_higher_score(sample_retrieved) -> None:
    lower = sample_retrieved.model_copy(update={"score": 0.3})
    higher = sample_retrieved.model_copy(update={"score": 0.9})
    out = merge_retrieved([lower], [higher])
    assert len(out) == 1
    assert out[0].score == 0.9
