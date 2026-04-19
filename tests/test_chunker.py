from __future__ import annotations

from legal_rag.domain import (
    ChunkZone,
    DocumentMetadata,
    DocumentType,
    EnrichedDocument,
    PartyRole,
    RawDocument,
    RawPage,
    Section,
    SegmentedDocument,
)
from legal_rag.ingestion.chunker import SectionAwareChunker


def _make_enriched(text: str) -> EnrichedDocument:
    md = DocumentMetadata(
        doc_type=DocumentType.PETITIONER_BRIEF,
        party_role=PartyRole.PETITIONER,
        mime_type="application/pdf",
    )
    raw = RawDocument(
        doc_id="d" * 32,
        metadata=md,
        pages=[RawPage(page_number=0, text=text)],
        full_text=text,
    )
    seg = SegmentedDocument(
        raw=raw,
        sections=(
            Section(
                path=("Argument",),
                title="Argument",
                zone=ChunkZone.ARGUMENT,
                page_start=0,
                page_end=0,
                start_offset=0,
                end_offset=len(text),
            ),
        ),
    )
    return EnrichedDocument(segmented=seg)


def test_chunker_respects_paragraphs() -> None:
    para = "This is a sentence. " * 20
    text = "\n\n".join([para, para, para])
    chunks = SectionAwareChunker().chunk(_make_enriched(text))
    assert len(chunks) >= 1
    # No chunk should be grossly larger than 1.5x target (default 500 * 4 = 2000 chars).
    assert all(len(c.text) <= 3200 for c in chunks)


def test_chunker_skips_table_of_authorities() -> None:
    md = DocumentMetadata(mime_type="application/pdf")
    text = "Some content here.\n\nMore content."
    raw = RawDocument(
        doc_id="d" * 32, metadata=md,
        pages=[RawPage(page_number=0, text=text)], full_text=text,
    )
    seg = SegmentedDocument(
        raw=raw,
        sections=(
            Section(
                path=("Table of Authorities",),
                title="Table of Authorities",
                zone=ChunkZone.BODY,
                page_start=0, page_end=0,
                start_offset=0, end_offset=len(text),
            ),
        ),
    )
    chunks = SectionAwareChunker().chunk(EnrichedDocument(segmented=seg))
    assert chunks == []


def test_chunker_tags_syllabus(sample_metadata: DocumentMetadata) -> None:
    text = "This is the syllabus text. " * 10
    raw = RawDocument(
        doc_id="d" * 32, metadata=sample_metadata,
        pages=[RawPage(page_number=0, text=text)], full_text=text,
    )
    seg = SegmentedDocument(
        raw=raw,
        sections=(
            Section(
                path=("Syllabus",), title="Syllabus", zone=ChunkZone.SYLLABUS,
                page_start=0, page_end=0, start_offset=0, end_offset=len(text),
            ),
        ),
    )
    chunks = SectionAwareChunker().chunk(EnrichedDocument(segmented=seg))
    assert all(c.is_syllabus for c in chunks)
