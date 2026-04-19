"""PDF parser using unstructured.io.

Replaces pdfplumber. Uses ``partition_pdf(strategy="fast")`` which runs pdfminer
under the hood but adds NLP-based element classification (Title, NarrativeText,
Header, Footer, ListItem, Table, …).

Key improvements over v1:
- Headers and Footers are identified and returned as distinct element types,
  not detected post-hoc via repeated-line heuristics.
- ListItem elements correctly capture numbered paragraphs in complaints.
- Tables are preserved as Table elements (not mashed into NarrativeText).
- Reading order is handled by unstructured's layout analysis.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from legal_rag.config import get_settings
from legal_rag.domain import DocumentMetadata, RawDocument, RawPage
from legal_rag.domain.models import compute_doc_id

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

# Element category → whether to keep in page text or discard as chrome
_CHROME_CATEGORIES = frozenset({"Header", "Footer", "PageBreak"})
_CONTENT_CATEGORIES = frozenset({
    "Title", "NarrativeText", "Text", "ListItem",
    "FigureCaption", "Table", "Address", "EmailAddress",
})


def partition_pdf(path: str | Path) -> list[Any]:
    """Partition a PDF using unstructured fast strategy.

    ``strategy="fast"`` uses pdfminer for text extraction and spaCy for
    element classification — no poppler, no ML layout model, no internet.
    Returns a flat list of elements in reading order.
    """
    from unstructured.partition.pdf import partition_pdf as _partition

    elements = _partition(
        str(path),
        strategy="fast",
        include_page_breaks=False,
        languages=["eng"],
    )
    log.debug(
        "unstructured_partition",
        extra={
            "path": str(path),
            "total": len(elements),
            "chrome": sum(1 for e in elements if type(e).__name__ in _CHROME_CATEGORIES),
        },
    )
    return elements


def elements_to_raw_document(
    elements: list[Any],
    path: str | Path,
    raw_bytes: bytes,
) -> tuple[RawDocument, list[Any]]:
    """Convert unstructured elements into a ``RawDocument`` + filtered elements.

    Returns ``(raw_doc, content_elements)`` where content_elements has all
    Header/Footer/PageBreak stripped out. The caller passes content_elements
    directly to :class:`~legal_rag.ingestion.segmenter.ElementSegmenter`
    so it can use the original type information (Title, ListItem, etc.).
    """
    settings = get_settings()
    schema_version = settings.ingestion.schema_version

    chrome_elements = [e for e in elements if type(e).__name__ in _CHROME_CATEGORIES]
    content_elements = [e for e in elements if type(e).__name__ not in _CHROME_CATEGORIES]

    log.debug(
        "chrome_filtered",
        extra={"chrome_count": len(chrome_elements), "content_count": len(content_elements)},
    )

    # Group content elements by page number → RawPage objects
    pages_dict: dict[int, list[Any]] = defaultdict(list)
    for elem in content_elements:
        pg = getattr(elem.metadata, "page_number", None) or 1
        pages_dict[pg].append(elem)

    max_page = max(pages_dict.keys(), default=1)
    pages: list[RawPage] = []
    for pg_num in range(1, max_page + 1):
        page_elems = pages_dict.get(pg_num, [])
        page_text = "\n".join(e.text for e in page_elems if e.text and e.text.strip())
        pages.append(RawPage(page_number=pg_num - 1, text=page_text))

    # Join pages with double newline to mirror v1 full_text construction
    full_text = "\n\n".join(p.text for p in pages if p.text.strip())

    doc_id = compute_doc_id(raw_bytes, schema_version)
    metadata = DocumentMetadata(
        mime_type="application/pdf",
        source_path=str(path),
    )

    raw = RawDocument(
        doc_id=doc_id,
        metadata=metadata,
        pages=pages,
        full_text=full_text,
    )
    return raw, content_elements
