"""PDF parser: pdfplumber (primary) + PyMuPDF (coords/images) + OCR fallback.

Does NOT segment. Produces a ``RawDocument`` with per-page text and optional
character bounding boxes. Layout decisions (column detection, TOC/TOA zones,
header/footer stripping) are delegated to the segmenter; this parser's job is
to get clean-ish text off the page.
"""

from __future__ import annotations

import io
import logging
import re
from typing import TYPE_CHECKING

from legal_rag.config import get_settings
from legal_rag.domain import (
    DocumentMetadata,
    RawDocument,
    RawPage,
)
from legal_rag.domain.models import compute_doc_id
from legal_rag.ingestion.protocols import DocumentSource

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

_DICT_WORD_RE = re.compile(r"\b[a-zA-Z]{3,}\b")


class PdfParser:
    """Primary PDF parser.

    Strategy:
    1. Try ``pdfplumber`` for text + per-char coords per page.
    2. If extracted text is below the OCR threshold or garbled, fall through
       to OCR (rapidocr on a PyMuPDF-rendered image).
    3. ``pypdf`` is used for document-level metadata (title, author).
    """

    handles_mime_types = frozenset({"application/pdf"})

    async def parse(self, source: DocumentSource) -> RawDocument:
        data = await source.read_bytes()
        settings = get_settings()
        schema_version = settings.ingestion.schema_version
        threshold = settings.ingestion.ocr_fallback_threshold_chars
        min_ratio = settings.ingestion.dict_word_ratio_min

        pages = self._extract_with_pdfplumber(data)

        # AND (not OR): only trigger OCR if BOTH char count is tiny and dict
        # ratio is low. Citation-dense pages (Tables of Authorities) have
        # lots of "v.", "F.3d", "U. S.", reporter abbreviations — they score
        # very low on dict_ratio but have plenty of extractable text.
        # Triggering OCR there overwrites good pdfplumber output with
        # worse OCR guesses.
        needs_ocr_pages = [
            i
            for i, p in enumerate(pages)
            if len(p.text.strip()) < threshold and _dict_ratio(p.text) < min_ratio
        ]
        if needs_ocr_pages:
            log.info(
                "ocr_fallback_triggered",
                extra={"source": source.name, "pages": needs_ocr_pages},
            )
            ocr_pages = self._ocr_pages(data, needs_ocr_pages)
            for idx, text in ocr_pages.items():
                pages[idx] = pages[idx].model_copy(update={"text": text})

        title = self._extract_title(data) or source.name
        metadata = DocumentMetadata(
            title=title,
            mime_type="application/pdf",
            source_path=source.name,
        )
        full_text = "\n".join(p.text for p in pages)
        doc_id = compute_doc_id(data, schema_version)
        return RawDocument(
            doc_id=doc_id,
            metadata=metadata,
            pages=pages,
            full_text=full_text,
        )

    # --- primary extraction ---

    def _extract_with_pdfplumber(self, data: bytes) -> list[RawPage]:
        import pdfplumber

        out: list[RawPage] = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = _extract_with_column_detection(page)
                char_boxes: list[tuple[float, float, float, float]] = []
                for ch in page.chars or []:
                    char_boxes.append(
                        (float(ch["x0"]), float(ch["top"]), float(ch["x1"]), float(ch["bottom"]))
                    )
                out.append(
                    RawPage(
                        page_number=i,
                        text=text,
                        char_boxes=char_boxes or None,
                        width=float(page.width) if page.width else None,
                        height=float(page.height) if page.height else None,
                    )
                )
        return out

    # --- OCR fallback ---

    def _ocr_pages(self, data: bytes, page_indices: list[int]) -> dict[int, str]:
        try:
            import fitz  # PyMuPDF
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:  # pragma: no cover
            log.warning("OCR dependencies missing; skipping OCR fallback")
            return {}

        ocr = RapidOCR()
        out: dict[int, str] = {}
        doc = fitz.open(stream=data, filetype="pdf")
        try:
            for idx in page_indices:
                if idx >= len(doc):
                    continue
                page = doc[idx]
                pix = page.get_pixmap(dpi=200)
                img_bytes = pix.tobytes("png")
                result, _ = ocr(img_bytes)
                if result:
                    out[idx] = "\n".join(r[1] for r in result)
        finally:
            doc.close()
        return out

    # --- metadata ---

    def _extract_title(self, data: bytes) -> str | None:
        try:
            import pypdf

            reader = pypdf.PdfReader(io.BytesIO(data))
            meta = reader.metadata
            if meta and meta.title:
                return str(meta.title).strip() or None
        except Exception:  # noqa: BLE001 — best-effort
            return None
        return None


def _extract_with_column_detection(page) -> str:
    """Extract text with a cheap bimodal-x test for two-column pages.

    Default ``page.extract_text()`` reads left-to-right line-by-line, which
    scrambles multi-column layouts (signature blocks, some appendices). We
    peek at the x0 distribution of characters; if there's a substantial gap
    strictly inside the page's horizontal extent, crop into two halves and
    extract each.

    Single-column pages fall through to the vanilla extractor with no cost
    beyond the O(chars) histogram walk.
    """
    chars = page.chars or []
    if not chars or not page.width:
        return page.extract_text() or ""

    xs = sorted({round(float(c["x0"])) for c in chars})
    if len(xs) < 2:
        return page.extract_text() or ""

    # Find the single largest gap in x0 coverage.
    biggest_gap = 0.0
    gap_at = None
    for j in range(len(xs) - 1):
        gap = xs[j + 1] - xs[j]
        if gap > biggest_gap:
            biggest_gap = gap
            gap_at = xs[j]

    page_w = float(page.width)
    # Heuristic: treat as two columns only if the gap is wide enough AND sits
    # in the middle band (30–70% of the page width). Gaps near the margins
    # are just normal text indentation or hanging margins.
    if biggest_gap >= 50 and gap_at is not None and 0.30 < (gap_at / page_w) < 0.70:
        split_x = gap_at + biggest_gap / 2
        try:
            left = page.crop((0, 0, split_x, page.height)).extract_text() or ""
            right = page.crop((split_x, 0, page_w, page.height)).extract_text() or ""
        except Exception:  # noqa: BLE001 — crop can raise on degenerate layouts
            return page.extract_text() or ""
        if left.strip() and right.strip():
            return left.rstrip() + "\n" + right.rstrip()
    return page.extract_text() or ""


def _dict_ratio(text: str) -> float:
    if not text:
        return 1.0  # empty page is handled by length threshold, not this
    tokens = _DICT_WORD_RE.findall(text)
    if not tokens:
        return 0.0
    # Proxy: a page of real English prose has >70% alphabetic tokens >=3 chars.
    approx_total = max(len(text.split()), 1)
    return len(tokens) / approx_total
