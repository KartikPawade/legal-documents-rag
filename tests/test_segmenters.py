from __future__ import annotations

from legal_rag.domain import ChunkZone, DocumentMetadata, RawDocument, RawPage
from legal_rag.ingestion.segmenters import BriefSegmenter, ComplaintSegmenter


def _raw(text: str) -> RawDocument:
    return RawDocument(
        doc_id="d" * 32,
        metadata=DocumentMetadata(mime_type="application/pdf"),
        pages=[RawPage(page_number=0, text=text)],
        full_text=text,
    )


def test_brief_segmenter_applies_on_brief_signals() -> None:
    text = """
    QUESTION PRESENTED
    Whether a corporate issuer is required to disclose...

    TABLE OF AUTHORITIES
    Basic v. Levinson, 485 U.S. 224 (1988)

    SUMMARY OF THE ARGUMENT
    The petitioners argue that...

    ARGUMENT
    I. The first argument.
    """
    assert BriefSegmenter.applies_when(_raw(text))


def test_brief_segmenter_creates_sections() -> None:
    text = """
    QUESTION PRESENTED
    Whether X.

    TABLE OF AUTHORITIES
    Stuff.

    STATEMENT
    A factual recitation.

    ARGUMENT
    I. The first point.

    CONCLUSION
    Reverse.
    """
    seg = BriefSegmenter().segment(_raw(text))
    titles = {s.title for s in seg.sections}
    assert "Question Presented" in titles
    assert "Table of Authorities" in titles
    assert "Argument" in titles
    assert "Conclusion" in titles


def test_complaint_segmenter_uses_numbered_paragraphs() -> None:
    text = """
    SECURITIES AND EXCHANGE COMMISSION, Plaintiff,
    v.
    John Doe, Defendant.

    1. The Commission brings this action.
    2. Defendant is a resident of New York.
    3. Defendant engaged in fraudulent conduct.
    """
    assert ComplaintSegmenter.applies_when(_raw(text))
    seg = ComplaintSegmenter().segment(_raw(text))
    titles = [s.title for s in seg.sections]
    assert any("Paragraph 1" in t for t in titles)
    assert all(s.zone == ChunkZone.PARAGRAPH for s in seg.sections if "Paragraph" in s.title)
