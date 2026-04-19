"""Schema-specific segmenters. One file per schema."""

from legal_rag.ingestion.segmenters.brief_segmenter import BriefSegmenter
from legal_rag.ingestion.segmenters.complaint_segmenter import ComplaintSegmenter
from legal_rag.ingestion.segmenters.generic_segmenter import GenericSegmenter
from legal_rag.ingestion.segmenters.opinion_segmenter import OpinionSegmenter
from legal_rag.ingestion.segmenters.registry import SegmenterRegistry, default_registry

__all__ = [
    "BriefSegmenter",
    "ComplaintSegmenter",
    "GenericSegmenter",
    "OpinionSegmenter",
    "SegmenterRegistry",
    "default_registry",
]
