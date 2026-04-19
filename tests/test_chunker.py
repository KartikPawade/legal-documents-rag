"""Tests for the parent/child chunker."""

from __future__ import annotations

from legal_rag.domain import (
    ChunkZone,
    DocumentMetadata,
    DocumentType,
    EnrichedDocument,
    RawDocument,
    RawPage,
    Section,
    SegmentedDocument,
)
from legal_rag.ingestion.chunker import ParentChildChunker


def _make_enriched(body: str, zone: ChunkZone = ChunkZone.BODY) -> EnrichedDocument:
    raw = RawDocument(
        doc_id="a" * 32,
        metadata=DocumentMetadata(
            mime_type="application/pdf",
            case_name="Test v. Case",
            doc_type=DocumentType.SUPREME_COURT_OPINION,
        ),
        pages=[RawPage(page_number=0, text=body)],
        full_text=body,
    )
    seg = SegmentedDocument(
        raw=raw,
        sections=(
            Section(
                path=("Body",),
                title="Body",
                zone=zone,
                page_start=0,
                page_end=0,
                start_offset=0,
                end_offset=len(body),
            ),
        ),
    )
    return EnrichedDocument(segmented=seg)


def test_small_section_yields_single_standalone_chunk() -> None:
    enriched = _make_enriched("Short standalone section that fits in one chunk.")
    chunks = ParentChildChunker().chunk(enriched)
    assert len(chunks) == 1
    assert chunks[0].chunk_level == 0
    assert chunks[0].parent_chunk_id is None


def test_long_section_yields_parent_plus_children() -> None:
    # ~6000 chars → well above the 450-token standalone ceiling.
    body = ("The Court considered the question at length. " * 150)
    enriched = _make_enriched(body)
    chunks = ParentChildChunker().chunk(enriched)

    parents = [c for c in chunks if c.chunk_level == 0]
    children = [c for c in chunks if c.chunk_level == 1]
    assert parents, "expected at least one parent"
    assert children, "expected at least one child"

    parent_ids = {p.chunk_id for p in parents}
    for child in children:
        assert child.parent_chunk_id in parent_ids


def test_paragraph_zone_splits_by_numbered_paragraph() -> None:
    body = (
        "1. The defendant is a resident of New York.\n"
        "2. The defendant engaged in fraudulent conduct.\n"
        "3. The plaintiff seeks injunctive relief.\n"
        "4. The plaintiff seeks disgorgement of ill-gotten gains.\n"
    ) * 30  # inflate so the section exceeds the standalone ceiling

    raw = RawDocument(
        doc_id="b" * 32,
        metadata=DocumentMetadata(
            mime_type="application/pdf",
            doc_type=DocumentType.SEC_COMPLAINT,
        ),
        pages=[RawPage(page_number=0, text=body)],
        full_text=body,
    )
    seg = SegmentedDocument(
        raw=raw,
        sections=(
            Section(
                path=("¶1-¶4",),
                title="Paragraphs 1-4",
                zone=ChunkZone.PARAGRAPH,
                page_start=0,
                page_end=0,
                start_offset=0,
                end_offset=len(body),
            ),
        ),
    )
    enriched = EnrichedDocument(segmented=seg)
    chunks = ParentChildChunker().chunk(enriched)
    # At least one child should begin with a numbered-paragraph marker.
    children = [c for c in chunks if c.chunk_level == 1]
    assert any(c.text.lstrip().startswith(tuple(f"{n}." for n in range(1, 20))) for c in children)
