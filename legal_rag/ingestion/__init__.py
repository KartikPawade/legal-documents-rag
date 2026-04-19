"""Ingestion tier.

Format-agnostic at the outer boundary (``Parser``), schema-aware at the inner
one (``Segmenter``). See SPEC §4.
"""

from legal_rag.ingestion.protocols import (
    Chunker,
    DocumentSource,
    Enricher,
    Parser,
    Segmenter,
)

__all__ = ["Chunker", "DocumentSource", "Enricher", "Parser", "Segmenter"]
