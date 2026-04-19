"""Translate :class:`RetrievalFilters` into a Qdrant Filter object.

Semantics (fixed 2026-04-19):

  * Within a field (e.g. party_roles=[petitioner, respondent]) values are
    OR-ed — the chunk matches if ANY of the listed values match.
  * Across fields (e.g. party_role=X AND case_name=Y) conditions are AND-ed
    — the chunk must satisfy BOTH.

The previous implementation lumped everything into one ``should`` list,
making all constraints OR-equivalent. That let a ``case_name=FACEBOOK``
hint pull chunks from the petitioner brief even when the caller also
specified ``party_role=amicus_for_respondent``.

Push-down only: all filtering happens inside the vector index. Post-filter
retrieval destroys recall.
"""

from __future__ import annotations

from legal_rag.domain.models import RetrievalFilters


def to_qdrant_filter(f: RetrievalFilters | None):
    if f is None:
        return None
    from qdrant_client.http import models as rest

    must: list = []

    def _any_of(field: str, values: list[str]):
        """Return a Filter that matches when the payload field equals ANY of values."""
        conds = [
            rest.FieldCondition(key=field, match=rest.MatchValue(value=v))
            for v in values
        ]
        return rest.Filter(should=conds)

    if f.doc_types:
        must.append(_any_of("doc_type", [dt.value for dt in f.doc_types]))
    if f.party_roles:
        must.append(_any_of("party_role", [pr.value for pr in f.party_roles]))
    if f.case_names:
        must.append(_any_of("case_name", list(f.case_names)))
    if f.case_numbers:
        must.append(_any_of("case_number", list(f.case_numbers)))
    if f.zones:
        must.append(_any_of("zone", [z.value for z in f.zones]))
    if f.is_syllabus is not None:
        must.append(
            rest.FieldCondition(
                key="is_syllabus",
                match=rest.MatchValue(value=f.is_syllabus),
            )
        )
    if f.section_path_prefix:
        prefix_joined = "/".join(f.section_path_prefix)
        must.append(
            rest.FieldCondition(
                key="section_path_joined",
                match=rest.MatchText(text=prefix_joined),
            )
        )

    if not must:
        return None
    return rest.Filter(must=must)
