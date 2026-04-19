"""Ingestion tier.

Single-pipeline architecture — see :class:`~legal_rag.ingestion.pipeline.IngestionPipeline`.
Key stages: parse (unstructured) → triage → SAC → footnote-link → segment
(element-based) → enrich → chunk (parent/child) → propositions → contextual
→ embed → persist (Postgres + Qdrant + citation graph).
"""

from legal_rag.ingestion.pipeline import IngestionPipeline
from legal_rag.ingestion.protocols import (
    Chunker,
    DocumentSource,
    Enricher,
    Parser,
    Segmenter,
)

__all__ = [
    "Chunker",
    "DocumentSource",
    "Enricher",
    "IngestionPipeline",
    "Parser",
    "Segmenter",
]
