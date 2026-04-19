from __future__ import annotations

from datetime import datetime, timezone

from legal_rag.domain import Citation, Document, DocumentMetadata
from legal_rag.storage import InMemoryCitationGraph


def _doc(doc_id: str, case_name: str) -> Document:
    return Document(
        doc_id=doc_id,
        metadata=DocumentMetadata(case_name=case_name, mime_type="application/pdf"),
        page_count=10,
        chunk_ids=(),
        created_at=datetime.now(timezone.utc),
        schema_version=1,
    )


def test_graph_records_edges() -> None:
    g = InMemoryCitationGraph()
    doc_a = _doc("doc-a", "A v. B")
    doc_b = _doc("doc-b", "C v. D")
    g.ingest(
        doc_a,
        [
            Citation(raw="485 U.S. 224", canonical="Basic v. Levinson", resolved_id="doc-b"),
            Citation(raw="999 U.S. 1", canonical="Unknown v. Unknown"),
        ],
    )
    g.ingest(doc_b, [])
    neigh = g.neighbors("doc-a")
    assert "doc-b" in neigh
    assert any(n.startswith("external:") for n in neigh)


def test_graph_common_citations() -> None:
    g = InMemoryCitationGraph()
    doc_a = _doc("a", "X")
    doc_b = _doc("b", "Y")
    g.ingest(doc_a, [Citation(raw="1", resolved_id="target")])
    g.ingest(doc_b, [Citation(raw="2", resolved_id="target")])
    assert g.common_citations(["a", "b"]) == ["target"]
