"""Sanity-check retrieval: 2-3 targeted queries per document.

Goal: verify that when a query is about ONE document, retrieval brings back
chunks from that document (not confused ones from sibling docs). This
isolates chunking/embedding/retrieval quality from the multi-hop /
comparative orchestration layer.

For each query we report:
  - Top-1 case_name + section
  - What fraction of the top-K hits come from the expected document
  - Score of the top hit vs the top hit from any OTHER document
"""

from __future__ import annotations

import asyncio

from legal_rag.domain.models import RetrievalFilters
from legal_rag.embeddings import get_embedder
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.parent_expander import ParentExpander
from legal_rag.retrieval.reranker import default_reranker
from legal_rag.storage import PostgresDocumentStore, QdrantChunkStore


# (expected_doc_label, query)
QUERIES: list[tuple[str, str]] = [
    # --- 1. Macquarie Infrastructure Corp. v. Moab Partners (SCOTUS opinion) ---
    ("Macquarie", "What did the Supreme Court hold about pure omissions under Rule 10b-5(b) in Macquarie?"),
    ("Macquarie", "Why did the Supreme Court reverse the Second Circuit in Macquarie?"),
    ("Macquarie", "What is IMO 2020 and how did it affect Macquarie's storage business?"),

    # --- 2. SEC v. Upright Financial (SEC complaint) ---
    ("Upright",   "What does paragraph 10 of the SEC complaint against Upright Financial allege?"),
    ("Upright",   "How did Defendants violate the Upright Growth Fund's concentration policy?"),
    ("Upright",   "What ticker symbol did the Upright Growth Fund trade under?"),

    # --- 3. Facebook petitioners' brief ---
    ("FacebookPet", "What is the question presented in Facebook's petitioners' brief?"),
    ("FacebookPet", "How do petitioners argue that risk-factor disclosures are forward-looking?"),
    ("FacebookPet", "What does Facebook say about Item 105 of Regulation S-K?"),

    # --- 4. United States amicus brief (amicus for respondents) ---
    ("Amicus",    "What is the United States' interest in Facebook v. Amalgamated Bank?"),
    ("Amicus",    "How does the amicus brief argue that risk-factor warnings can falsely imply risks have not materialized?"),
    ("Amicus",    "Why does the United States say petitioners' categorical rule is unsound?"),

    # --- 5. Last Atlantis Capital LLC v. AGS Specialist Partners (district court) ---
    ("LastAtlantis", "What was Knight Financial Products' motion for summary judgment about in Last Atlantis?"),
    ("LastAtlantis", "Did the court find a fiduciary duty between specialists and public customers?"),
    ("LastAtlantis", "How does the district court analyze Rule 10b-5(a) and (c) claims in Last Atlantis?"),
]


# Label → substrings that SHOULD appear in metadata.case_name of expected doc
EXPECTED_CASE_HINTS: dict[str, list[str]] = {
    "Macquarie":    ["Macquarie", "Moab"],
    "Upright":      ["Upright", "Chiueh"],
    "FacebookPet":  ["FACEBOOK", "Facebook", "Amalgamated"],
    "Amicus":       ["FACEBOOK", "Facebook", "Amalgamated"],   # same case, disambiguated by party_role
    "LastAtlantis": ["LAST ATLANTIS", "Last Atlantis", "AGS"],
}

# For briefs (which share a case_name), also check party_role to tell them apart.
PARTY_HINT: dict[str, str] = {
    "FacebookPet": "petitioner",
    "Amicus":      "amicus_for_respondent",
}


def matches_expected(chunk, label: str) -> bool:
    case = chunk.metadata.case_name or ""
    hints = EXPECTED_CASE_HINTS[label]
    if not any(h.lower() in case.lower() for h in hints):
        return False
    if label in PARTY_HINT:
        want = PARTY_HINT[label]
        if chunk.metadata.party_role.value != want:
            return False
    return True


async def main() -> None:
    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    embedder = get_embedder()
    retriever = HybridRetriever(
        vector_store=qdrant, embedder=embedder,
        reranker=default_reranker(),
        parent_expander=ParentExpander(postgres=postgres),
    )

    overall_total = 0
    overall_correct_top1 = 0
    overall_sum_precision_at_5 = 0.0

    for i, (label, query) in enumerate(QUERIES):
        # Cohere trial keys cap at 10 rerank calls/min; each retrieve_hybrid
        # issues one. Pace at 7s/query → <9 calls/min sustained.
        if i > 0:
            await asyncio.sleep(7)
        hits = await retriever.retrieve_hybrid(query, RetrievalFilters(), top_k=5)
        if not hits:
            print(f"[{label:14s}] NO HITS | {query[:70]}")
            continue

        top = hits[0]
        top_ok = matches_expected(top.chunk, label)
        correct_count = sum(1 for h in hits if matches_expected(h.chunk, label))
        precision_at_5 = correct_count / len(hits)

        overall_total += 1
        if top_ok:
            overall_correct_top1 += 1
        overall_sum_precision_at_5 += precision_at_5

        # Best score from the WRONG doc (to see how sharp the separation is)
        wrong_scores = [h.score for h in hits if not matches_expected(h.chunk, label)]
        best_wrong = max(wrong_scores) if wrong_scores else None
        gap = (top.score - best_wrong) if (top_ok and best_wrong is not None) else None

        mark = "✓" if top_ok else "✗"
        top_case = (top.chunk.metadata.case_name or "?")[:28]
        top_party = top.chunk.metadata.party_role.value
        top_section = "/".join(top.chunk.section_path)[:30]
        print(
            f"[{label:14s}] {mark} top1={top.score:.3f} {top_case:28s} "
            f"party={top_party:22s} §{top_section:30s} P@5={precision_at_5:.2f}"
            + (f" gap={gap:+.3f}" if gap is not None else "")
        )
        if not top_ok:
            print(f"                 Q: {query}")
            print(f"                 text: {top.chunk.text[:120]!r}")

    print()
    print("-" * 90)
    print(f"top-1 accuracy:  {overall_correct_top1}/{overall_total} = {overall_correct_top1/overall_total:.2%}")
    print(f"mean P@5:        {overall_sum_precision_at_5/overall_total:.2%}")


if __name__ == "__main__":
    asyncio.run(main())
