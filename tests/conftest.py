"""Shared fixtures."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from legal_rag.domain import (
    Chunk,
    ChunkZone,
    DocumentMetadata,
    DocumentType,
    PartyRole,
    RetrievedChunk,
)


@pytest.fixture
def sample_metadata() -> DocumentMetadata:
    return DocumentMetadata(
        title="Brief for Petitioner",
        doc_type=DocumentType.PETITIONER_BRIEF,
        party_role=PartyRole.PETITIONER,
        case_name="Facebook, Inc. v. Amalgamated Bank",
        case_number="23-980",
        court="Supreme Court of the United States",
        mime_type="application/pdf",
    )


@pytest.fixture
def sample_chunk(sample_metadata: DocumentMetadata) -> Chunk:
    return Chunk(
        chunk_id="abcdef0123456789",
        doc_id="d" * 32,
        text="Risk-factor disclosures may imply that the risk has not yet materialized.",
        section_path=("Argument", "A", "1"),
        zone=ChunkZone.ARGUMENT,
        page_start=12,
        page_end=12,
        start_offset=1000,
        end_offset=1100,
        token_count=20,
        is_syllabus=False,
        metadata=sample_metadata,
        schema_version=1,
    )


@pytest.fixture
def sample_retrieved(sample_chunk: Chunk) -> RetrievedChunk:
    return RetrievedChunk(chunk=sample_chunk, score=0.9, dense_score=0.9, sparse_score=None)


@pytest.fixture
def now_utc() -> datetime:
    return datetime.now(timezone.utc)
