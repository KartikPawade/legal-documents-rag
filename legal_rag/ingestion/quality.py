"""Per-document ingestion quality gates.

Emits a report per document and per batch. The pipeline logs these; the
observability layer publishes them to Prometheus and the admin UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from legal_rag.domain import Chunk, EnrichedDocument


@dataclass(frozen=True)
class QualityReport:
    doc_id: str
    page_count: int
    non_empty_page_ratio: float
    section_count: int
    chunk_count: int
    citation_count: int
    resolved_citation_ratio: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def passes_minimums(self, page_cov: float = 0.95, citation_res: float = 0.80) -> bool:
        """Page coverage + citation-count expectation + citation-resolution.

        The citation-count expectation catches silent enricher failures: a
        40-page brief that extracts zero citations has definitely broken.
        We scale the minimum to the document's length so short docs aren't
        unfairly penalized — roughly 1 citation per 5 pages beyond the
        first 5 for docs longer than 20 pages.
        """
        passes_pages = self.non_empty_page_ratio >= page_cov

        expected_min_cites = max(0, (self.page_count - 5) // 5) if self.page_count > 20 else 0
        passes_cite_count = self.citation_count >= expected_min_cites

        passes_cite_resolution = (
            self.citation_count == 0 or self.resolved_citation_ratio >= citation_res
        )
        return passes_pages and passes_cite_count and passes_cite_resolution


def compute(enriched: EnrichedDocument, chunks: list[Chunk]) -> QualityReport:
    raw = enriched.segmented.raw
    non_empty_pages = sum(1 for p in raw.pages if p.text.strip())
    ratio = non_empty_pages / max(len(raw.pages), 1)
    resolved = sum(1 for c in enriched.citations if c.resolved_id)
    citation_res = resolved / max(len(enriched.citations), 1) if enriched.citations else 1.0

    warnings: list[str] = []
    if ratio < 0.9:
        warnings.append(f"low_page_coverage={ratio:.2f}")
    if not chunks:
        warnings.append("no_chunks_produced")
    if enriched.citations and citation_res < 0.5:
        warnings.append(f"low_citation_resolution={citation_res:.2f}")

    return QualityReport(
        doc_id=raw.doc_id,
        page_count=len(raw.pages),
        non_empty_page_ratio=ratio,
        section_count=len(enriched.segmented.sections),
        chunk_count=len(chunks),
        citation_count=len(enriched.citations),
        resolved_citation_ratio=citation_res,
        warnings=tuple(warnings),
    )
