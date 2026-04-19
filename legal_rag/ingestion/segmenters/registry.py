"""Segmenter registry — dispatches by schema via ``applies_when``."""

from __future__ import annotations

from legal_rag.domain import RawDocument
from legal_rag.ingestion.protocols import Segmenter
from legal_rag.ingestion.segmenters.brief_segmenter import BriefSegmenter
from legal_rag.ingestion.segmenters.complaint_segmenter import ComplaintSegmenter
from legal_rag.ingestion.segmenters.generic_segmenter import GenericSegmenter
from legal_rag.ingestion.segmenters.opinion_segmenter import OpinionSegmenter


class SegmenterRegistry:
    """Picks the first registered segmenter whose ``applies_when`` returns True.

    Order matters: register more specific segmenters first.
    """

    def __init__(self) -> None:
        self._segmenters: list[Segmenter] = []

    def register(self, segmenter: Segmenter) -> None:
        self._segmenters.append(segmenter)

    def resolve(self, raw: RawDocument) -> Segmenter:
        for seg in self._segmenters:
            if seg.applies_when(raw):
                return seg
        raise LookupError("No segmenter matched the document; register a fallback GenericSegmenter")


def default_registry() -> SegmenterRegistry:
    reg = SegmenterRegistry()
    # Most specific first
    reg.register(OpinionSegmenter())
    reg.register(ComplaintSegmenter())
    reg.register(BriefSegmenter())
    # Fallback
    reg.register(GenericSegmenter())
    return reg
