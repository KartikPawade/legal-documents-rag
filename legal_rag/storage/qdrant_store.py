"""Qdrant chunk store.

One collection, two named vectors — ``dense`` (Voyage voyage-law-2) and
``sparse`` (BM42 via fastembed). Payload indexes for every filter the router
pushes down: ``party_role``, ``doc_type``, ``case_name``, ``is_syllabus``,
``zone``, ``schema_version``, ``page_start``.
"""

from __future__ import annotations

import logging
from typing import Any

from legal_rag.config import get_settings
from legal_rag.domain import Chunk, RetrievedChunk
from legal_rag.domain.models import DocumentMetadata

log = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"


class QdrantChunkStore:
    def __init__(self, client) -> None:
        self._client = client
        self._settings = get_settings()
        self._collection = self._settings.qdrant.collection
        self._dim = self._settings.embedding.dimensions
        self._sparse_model = "Qdrant/bm42-all-minilm-l6-v2-attentions"
        # Cached BM42 model instance — loading the ONNX weights on every call
        # added 200–800ms p95 latency. Initialised lazily on first use.
        self._sparse_model_instance: Any | None = None

    @classmethod
    async def connect(cls) -> QdrantChunkStore:
        from qdrant_client import AsyncQdrantClient

        s = get_settings()
        client = AsyncQdrantClient(
            url=s.qdrant.url,
            api_key=s.qdrant.api_key.get_secret_value() if s.qdrant.api_key else None,
            timeout=s.qdrant.timeout_s,
            prefer_grpc=False,
        )
        store = cls(client)
        await store.ensure_collection()
        return store

    async def ensure_collection(self) -> None:
        from qdrant_client.http import models as rest

        exists = await self._client.collection_exists(self._collection)
        if exists:
            return

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR: rest.VectorParams(size=self._dim, distance=rest.Distance.COSINE),
            },
            sparse_vectors_config={
                SPARSE_VECTOR: rest.SparseVectorParams(modifier=rest.Modifier.IDF),
            },
        )
        # Payload indexes for push-down filtering.
        for field, kind in [
            ("party_role", rest.PayloadSchemaType.KEYWORD),
            ("doc_type", rest.PayloadSchemaType.KEYWORD),
            ("case_name", rest.PayloadSchemaType.KEYWORD),
            ("case_number", rest.PayloadSchemaType.KEYWORD),
            ("court", rest.PayloadSchemaType.KEYWORD),
            ("is_syllabus", rest.PayloadSchemaType.BOOL),
            ("zone", rest.PayloadSchemaType.KEYWORD),
            ("schema_version", rest.PayloadSchemaType.INTEGER),
            ("page_start", rest.PayloadSchemaType.INTEGER),
            ("doc_id", rest.PayloadSchemaType.KEYWORD),
            # Joined form "Argument/B/3" — enables prefix-style filters for
            # planner-driven section_path hints.
            ("section_path_joined", rest.PayloadSchemaType.KEYWORD),
            # Parent/child + proposition flags for small-to-big retrieval.
            ("chunk_level", rest.PayloadSchemaType.INTEGER),
            ("parent_chunk_id", rest.PayloadSchemaType.KEYWORD),
            ("is_proposition", rest.PayloadSchemaType.BOOL),
        ]:
            await self._client.create_payload_index(
                collection_name=self._collection,
                field_name=field,
                field_schema=kind,
            )

    # --- write path -----------------------------------------------------

    async def upsert_chunks(
        self, chunks: list[Chunk], dense_vectors: list[list[float]]
    ) -> None:
        from qdrant_client.http import models as rest

        if not chunks:
            return
        if len(chunks) != len(dense_vectors):
            raise ValueError("chunks and vectors length mismatch")

        # Sparse vectors via fastembed (BM42).
        # Use embed_text (contextual prefix) for consistency with dense index.
        sparse_vectors = await self._compute_sparse(
            [c.embed_text or c.text for c in chunks], is_query=False
        )

        points = []
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            vec_map: dict[str, Any] = {DENSE_VECTOR: dense}
            if sparse is not None:
                vec_map[SPARSE_VECTOR] = sparse
            points.append(
                rest.PointStruct(
                    id=_chunk_point_id(chunk.chunk_id),
                    vector=vec_map,
                    payload=_payload(chunk),
                )
            )

        await self._client.upsert(
            collection_name=self._collection, points=points, wait=True
        )

    async def _compute_sparse(
        self, texts: list[str], *, is_query: bool = False
    ) -> list[Any | None]:
        try:
            from fastembed import SparseTextEmbedding
        except ImportError:  # pragma: no cover
            return [None] * len(texts)

        # Lazy-init: avoid reloading the ONNX model on every call.
        if self._sparse_model_instance is None:
            self._sparse_model_instance = SparseTextEmbedding(model_name=self._sparse_model)

        from qdrant_client.http import models as rest

        # BM42 has asymmetric encodings: query_embed for queries, embed for documents.
        embed_fn = (
            self._sparse_model_instance.query_embed
            if is_query
            else self._sparse_model_instance.embed
        )
        out: list[Any | None] = []
        for emb in embed_fn(texts):
            out.append(
                rest.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())
            )
        return out

    # --- read path ------------------------------------------------------

    async def search_dense(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        qdrant_filter=None,
    ) -> list[RetrievedChunk]:
        resp = await self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            using=DENSE_VECTOR,
            limit=top_k,
            with_payload=True,
            query_filter=qdrant_filter,
        )
        return [_to_retrieved(p, dense_score=p.score) for p in resp.points]

    async def search_sparse(
        self,
        *,
        query_text: str,
        top_k: int,
        qdrant_filter=None,
    ) -> list[RetrievedChunk]:
        sparse = await self._compute_sparse([query_text], is_query=True)
        if not sparse or sparse[0] is None:
            return []
        resp = await self._client.query_points(
            collection_name=self._collection,
            query=sparse[0],
            using=SPARSE_VECTOR,
            limit=top_k,
            with_payload=True,
            query_filter=qdrant_filter,
        )
        return [_to_retrieved(p, sparse_score=p.score) for p in resp.points]

    async def search_by_doc_ids(
        self,
        *,
        query_vector: list[float],
        doc_ids: list[str],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Dense retrieval restricted to a set of ``doc_id`` values.

        Used by the citation-graph retrieval path: the graph gives us which
        documents to look in, and then we run dense search within them.
        """
        if not doc_ids:
            return []
        from qdrant_client.http import models as rest

        qfilter = rest.Filter(
            should=[
                rest.FieldCondition(key="doc_id", match=rest.MatchValue(value=d))
                for d in doc_ids
            ]
        )
        resp = await self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            using=DENSE_VECTOR,
            limit=top_k,
            with_payload=True,
            query_filter=qfilter,
        )
        return [_to_retrieved(p, dense_score=p.score) for p in resp.points]

    async def backfill_section_path_joined(self) -> int:
        """One-shot: populate ``section_path_joined`` on existing points.

        Returns the number of points updated. Skips points that already have
        the field. Runs in batches of 256.
        """
        from qdrant_client.http import models as rest

        updated = 0
        offset = None
        while True:
            resp = await self._client.scroll(
                collection_name=self._collection,
                limit=256,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            points, offset = resp
            if not points:
                break
            for pt in points:
                pl = pt.payload or {}
                if "section_path_joined" in pl:
                    continue
                parts = pl.get("section_path") or []
                joined = "/".join(parts)
                await self._client.set_payload(
                    collection_name=self._collection,
                    payload={"section_path_joined": joined},
                    points=[pt.id],
                    wait=False,
                )
                updated += 1
            if offset is None:
                break
        return updated

    async def delete_by_doc_id(self, doc_id: str) -> None:
        from qdrant_client.http import models as rest

        await self._client.delete(
            collection_name=self._collection,
            points_selector=rest.FilterSelector(
                filter=rest.Filter(
                    must=[rest.FieldCondition(key="doc_id", match=rest.MatchValue(value=doc_id))]
                )
            ),
            wait=True,
        )


# --- helpers -----------------------------------------------------------


def _chunk_point_id(chunk_id: str) -> int:
    """Qdrant requires int or UUID point ids; the 16-char chunk_id fits in 64 bits."""
    return int(chunk_id, 16)


def _payload(chunk: Chunk) -> dict[str, Any]:
    md: DocumentMetadata = chunk.metadata
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "section_path": list(chunk.section_path),
        "section_path_joined": "/".join(chunk.section_path),
        "zone": chunk.zone.value,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "token_count": chunk.token_count,
        "is_syllabus": chunk.is_syllabus,
        "has_footnote": chunk.has_footnote,
        "footnote_numbers": list(chunk.footnote_numbers),
        "schema_version": chunk.schema_version,
        "doc_type": md.doc_type.value,
        "party_role": md.party_role.value,
        "case_name": md.case_name,
        "case_number": md.case_number,
        "court": md.court,
        "jurisdiction": md.jurisdiction,
        "title": md.title,
        "source_path": md.source_path,
        "citations": [
            {"raw": c.raw, "canonical": c.canonical, "resolved_id": c.resolved_id}
            for c in chunk.citations
        ],
        "entities": [
            {"kind": e.kind, "canonical": e.canonical, "resolved_id": e.resolved_id}
            for e in chunk.entities
        ],
        # Parent/child + proposition flags for small-to-big retrieval.
        "parent_chunk_id": chunk.parent_chunk_id,
        "chunk_level": chunk.chunk_level,
        "is_proposition": chunk.is_proposition,
        "doc_summary": md.doc_summary or "",
    }


def _to_retrieved(point, *, dense_score=None, sparse_score=None) -> RetrievedChunk:
    from legal_rag.domain import Chunk, ChunkZone, Citation, DocumentMetadata, Entity
    from legal_rag.domain.enums import DocumentType, PartyRole

    pl = point.payload or {}
    md = DocumentMetadata(
        title=pl.get("title"),
        doc_type=DocumentType(pl.get("doc_type", "other")),
        party_role=PartyRole(pl.get("party_role", "unknown")),
        case_name=pl.get("case_name"),
        case_number=pl.get("case_number"),
        court=pl.get("court"),
        jurisdiction=pl.get("jurisdiction"),
        source_path=pl.get("source_path"),
        mime_type="application/pdf",
        doc_summary=pl.get("doc_summary") or "",
    )
    chunk = Chunk(
        chunk_id=pl["chunk_id"],
        doc_id=pl["doc_id"],
        text=pl["text"],
        section_path=tuple(pl.get("section_path") or ()),
        zone=ChunkZone(pl.get("zone", "body")),
        page_start=pl.get("page_start", 0),
        page_end=pl.get("page_end", 0),
        start_offset=0,
        end_offset=len(pl["text"]),
        token_count=pl.get("token_count", 0),
        is_syllabus=pl.get("is_syllabus", False),
        has_footnote=pl.get("has_footnote", False),
        footnote_numbers=tuple(pl.get("footnote_numbers") or ()),
        entities=tuple(
            Entity(kind=e["kind"], raw=e.get("canonical") or "", canonical=e.get("canonical"), resolved_id=e.get("resolved_id"))
            for e in (pl.get("entities") or [])
        ),
        citations=tuple(
            Citation(raw=c["raw"], canonical=c.get("canonical"), resolved_id=c.get("resolved_id"))
            for c in (pl.get("citations") or [])
        ),
        metadata=md,
        schema_version=pl.get("schema_version", 1),
        parent_chunk_id=pl.get("parent_chunk_id"),
        chunk_level=pl.get("chunk_level", 0),
        is_proposition=pl.get("is_proposition", False),
    )
    score = point.score if hasattr(point, "score") else 0.0
    return RetrievedChunk(
        chunk=chunk,
        score=score,
        dense_score=dense_score,
        sparse_score=sparse_score,
    )
