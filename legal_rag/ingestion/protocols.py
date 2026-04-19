"""Pluggable interfaces for the four ingestion stages.

The pipeline driver depends only on these Protocols; implementations are wired
in at registration time. That is what makes adding a new format (Parser) or a
new schema (Segmenter) a local change rather than a rewrite.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from legal_rag.domain import (
    Chunk,
    EnrichedDocument,
    RawDocument,
    SegmentedDocument,
)


@runtime_checkable
class DocumentSource(Protocol):
    """Something that yields bytes and a declared MIME type.

    Implementations: ``FileSource``, ``HttpSource``, ``InMemorySource``.
    """

    mime_type: str
    name: str

    async def read_bytes(self) -> bytes: ...


@runtime_checkable
class Parser(Protocol):
    """Format-specific. PDF, DOCX, HTML, MD, EPUB, URL -> RawDocument."""

    handles_mime_types: frozenset[str]

    async def parse(self, source: DocumentSource) -> RawDocument: ...


@runtime_checkable
class Segmenter(Protocol):
    """Schema-specific. Brief-segmenter, complaint-segmenter, contract-segmenter, ..."""

    applies_when: Callable[[RawDocument], bool]

    def segment(self, raw: RawDocument) -> SegmentedDocument: ...


@runtime_checkable
class Enricher(Protocol):
    """Domain-specific. Extracts entities + resolves citations."""

    async def enrich(self, seg: SegmentedDocument) -> EnrichedDocument: ...


@runtime_checkable
class Chunker(Protocol):
    """Schema-aware. Produces retrievable Chunks that respect structure."""

    def chunk(self, enriched: EnrichedDocument) -> list[Chunk]: ...
