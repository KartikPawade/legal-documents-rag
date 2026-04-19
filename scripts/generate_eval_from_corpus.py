"""Synthesize an evaluation set grounded in the actually-ingested corpus.

Workflow:

  1. Pull parent (``chunk_level=0``) chunks from Postgres, one doc at a time.
     Skip TOA / TOC / tiny chunks.
  2. Sample a handful of representative chunks per doc.
  3. Ask the worker LLM to generate Q/A pairs where the answer is grounded in
     that specific chunk (factual/definitional single-doc questions).
  4. Add a multi-hop question that spans two docs, a comparative question
     across two party roles, an aggregative question, and one unanswerable
     probe.
  5. Write ``evals/corpus_generated.yaml`` in the same schema as
     ``evals/gold_v2.yaml`` so the existing eval harness runs it unchanged.

Run:
  .venv/bin/python -m scripts.generate_eval_from_corpus
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from sqlalchemy import text as sql_text

from legal_rag.llm import get_chat_model, has_llm_credentials
from legal_rag.storage.postgres_store import PostgresDocumentStore


_SAMPLE_PER_DOC = 2          # factual questions per doc
_MIN_CHARS = 400             # skip chunks smaller than this
_MAX_CHARS_SENT_TO_LLM = 2500
_SKIP_SECTIONS = {"Table of Contents", "Table of Authorities", "TABLE OF CONTENTS", "TABLE OF AUTHORITIES"}


# --- Q/A generation schema --------------------------------------------------


class GeneratedQA(BaseModel):
    question: str = Field(..., description="A self-contained question answerable from the chunk.")
    expected_answer: str = Field(..., description="A 1-2 sentence factual answer grounded in the chunk.")
    must_contain: list[str] = Field(default_factory=list, description="1-3 short phrases / numbers / names the answer MUST contain.")
    kind: str = Field(default="factual", description="One of: factual, definitional")


# --- corpus sampling --------------------------------------------------------


async def _fetch_sample_chunks(pg: PostgresDocumentStore) -> dict[str, list[dict]]:
    """Return {doc_id: [chunk_row, ...]} of candidate chunks per doc."""
    async with pg._engine.connect() as conn:
        rows = (await conn.execute(sql_text(
            """
            SELECT c.doc_id, c.chunk_id, c.text, c.section_path, c.zone,
                   c.token_count, c.page_start,
                   d.case_name, d.doc_type, d.party_role
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.chunk_level = 0
              AND c.parent_chunk_id IS NULL
              AND c.token_count >= 100
            ORDER BY c.doc_id, c.start_offset
            """
        ))).fetchall()
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        sp = r[3] or []
        first_section = sp[0] if sp else ""
        if first_section in _SKIP_SECTIONS:
            continue
        text = r[2] or ""
        if len(text) < _MIN_CHARS:
            continue
        by_doc[r[0]].append({
            "chunk_id": r[1], "text": text, "section_path": sp,
            "zone": r[4], "token_count": r[5], "page": r[6],
            "case_name": r[7], "doc_type": r[8], "party_role": r[9],
        })
    return by_doc


def _rng_sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    if len(rows) <= n:
        return rows
    # Stratify: pick from evenly-spaced positions so we don't cluster at the start.
    idx = [int(i * (len(rows) - 1) / max(n - 1, 1)) for i in range(n)]
    return [rows[i] for i in idx]


# --- LLM generator ----------------------------------------------------------


_GEN_PROMPT = """You are writing evaluation questions for a legal RAG system.

Given a chunk of legal text, produce ONE question that:
  - Is self-contained (a user asks it without seeing the chunk).
  - Is answerable from THIS chunk alone (no outside knowledge required).
  - Has a short, factual answer (numbers, names, dates, phrases from the chunk).
  - Avoids "what does this section say" meta-questions.

Also provide:
  - expected_answer: 1-2 sentences that answer the question, paraphrasing the chunk.
  - must_contain: 1-3 tokens / short phrases that the correct answer MUST include.
    Prefer concrete tokens (numbers, case names, statute citations, party names).
  - kind: "factual" for specific facts, "definitional" for "what is X" questions.

Respond with STRUCTURED output only.
"""


async def _generate_qa(chunk: dict) -> GeneratedQA | None:
    if not has_llm_credentials():
        return None
    model = get_chat_model("worker")
    body = chunk["text"][:_MAX_CHARS_SENT_TO_LLM]
    prompt = (
        f"{_GEN_PROMPT}\n\n"
        f"Case: {chunk.get('case_name') or '?'}\n"
        f"Doc type: {chunk.get('doc_type') or '?'}\n"
        f"Section: {'/'.join(chunk.get('section_path') or []) or '?'}\n\n"
        f"Chunk text:\n{body}"
    )
    try:
        result = await model.with_structured_output(GeneratedQA).ainvoke(prompt)
        if isinstance(result, GeneratedQA):
            return result
        return GeneratedQA.model_validate(result)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! gen_qa failed: {exc}")
        return None


# --- cross-doc questions ----------------------------------------------------


async def _generate_comparative(petitioner_chunks: list[dict], amicus_chunks: list[dict]) -> dict | None:
    """Produce a 1-comparative question contrasting petitioner vs amicus."""
    if not petitioner_chunks or not amicus_chunks or not has_llm_credentials():
        return None
    pet = max(petitioner_chunks, key=lambda c: c["token_count"])
    am = max(amicus_chunks, key=lambda c: c["token_count"])
    model = get_chat_model("worker")

    class Comp(BaseModel):
        question: str
        petitioner_answer: str
        amicus_answer: str
        must_contain: list[str] = Field(default_factory=list)

    prompt = (
        "Write ONE comparative evaluation question for a legal RAG system. The "
        "question should ask how two sides differ on a specific issue. Use the "
        "two excerpts below. The question MUST be answerable from the excerpts.\n\n"
        "Respond with STRUCTURED output only: question, petitioner_answer (1-2 "
        "sentences), amicus_answer (1-2 sentences), and must_contain (1-3 "
        "specific phrases found in either answer).\n\n"
        f"=== PETITIONER BRIEF (case: {pet.get('case_name')}) ===\n"
        f"{pet['text'][:1800]}\n\n"
        f"=== AMICUS BRIEF ===\n"
        f"{am['text'][:1800]}"
    )
    try:
        result = await model.with_structured_output(Comp).ainvoke(prompt)
        if not isinstance(result, Comp):
            result = Comp.model_validate(result)
        return {
            "question": result.question,
            "expected_answer": (
                f"Petitioners: {result.petitioner_answer}\n\n"
                f"Amicus: {result.amicus_answer}"
            ),
            "must_contain": result.must_contain,
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  ! gen_comparative failed: {exc}")
        return None


async def _generate_multi_hop(opinion_chunk: dict, brief_chunk: dict) -> dict | None:
    """Cross-doc question: how does the SCOTUS opinion affect another doc."""
    if not has_llm_credentials():
        return None
    model = get_chat_model("worker")

    class Hop(BaseModel):
        question: str
        expected_answer: str
        must_contain: list[str] = Field(default_factory=list)

    prompt = (
        "Write ONE multi-hop evaluation question for a legal RAG system. The "
        "question must require reading BOTH documents to answer — e.g., "
        "how does the opinion's holding constrain the brief's argument, or how "
        "does the brief use the opinion. The answer must be grounded in BOTH "
        "excerpts.\n\n"
        "Respond with STRUCTURED output: question, expected_answer (2-3 "
        "sentences), must_contain (1-3 phrases).\n\n"
        f"=== OPINION ({opinion_chunk.get('case_name')}) ===\n"
        f"{opinion_chunk['text'][:1800]}\n\n"
        f"=== BRIEF ({brief_chunk.get('case_name')}) ===\n"
        f"{brief_chunk['text'][:1800]}"
    )
    try:
        result = await model.with_structured_output(Hop).ainvoke(prompt)
        if not isinstance(result, Hop):
            result = Hop.model_validate(result)
        return {
            "question": result.question,
            "expected_answer": result.expected_answer,
            "must_contain": result.must_contain,
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  ! gen_multi_hop failed: {exc}")
        return None


# --- assembly ---------------------------------------------------------------


def _slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s or "").strip("_").lower()
    return s[:40]


def _doc_alias(case_name: str, doc_type: str) -> str:
    base = _slug(case_name.split(" v. ")[0] if " v. " in case_name else case_name)
    return f"{base}_{_slug(doc_type)}"


async def main() -> None:
    rng = random.Random(42)
    pg = await PostgresDocumentStore.connect()

    # 1. Collect docs + candidate chunks.
    by_doc = await _fetch_sample_chunks(pg)
    print(f"fetched candidates for {len(by_doc)} docs")

    # Build a corpus-level doc directory (for the YAML header) from the first
    # candidate row of each doc.
    corpus_entries: list[dict[str, Any]] = []
    alias_by_doc_id: dict[str, str] = {}
    for doc_id, rows in by_doc.items():
        head = rows[0]
        alias = _doc_alias(head.get("case_name") or doc_id, head.get("doc_type") or "other")
        alias_by_doc_id[doc_id] = alias
        corpus_entries.append({
            "doc_id": alias,
            "case_name": head.get("case_name"),
            "doc_type": head.get("doc_type"),
            "party_role": head.get("party_role"),
        })

    # 2. Generate per-doc factual Q/A.
    questions: list[dict] = []
    q_counter = 0
    for doc_id, rows in by_doc.items():
        alias = alias_by_doc_id[doc_id]
        samples = _rng_sample(rows, _SAMPLE_PER_DOC, rng)
        for ch in samples:
            qa = await _generate_qa(ch)
            if not qa:
                continue
            q_counter += 1
            questions.append({
                "id": f"CG-FACT-{q_counter:03d}",
                "kind": qa.kind if qa.kind in ("factual", "definitional") else "factual",
                "query": qa.question.strip(),
                "expected_answer": qa.expected_answer.strip(),
                "expected_cited_docs": [alias],
                "must_contain_phrases": [p for p in qa.must_contain if p][:3],
                "source_page": ch.get("page"),
                "source_section": "/".join(ch.get("section_path") or []),
            })
            print(f"  Q{q_counter} [{qa.kind}] {qa.question[:80]}")

    # 3. Cross-doc: comparative (petitioner vs amicus if both present).
    pet_rows = [
        r for rows in by_doc.values() for r in rows
        if r.get("party_role") == "petitioner"
    ]
    am_rows = [
        r for rows in by_doc.values() for r in rows
        if r.get("party_role") == "amicus_for_respondent"
    ]
    if pet_rows and am_rows:
        comp = await _generate_comparative(pet_rows, am_rows)
        if comp:
            q_counter += 1
            pet_alias = alias_by_doc_id[pet_rows[0]["chunk_id"][:0] or list(by_doc.keys())[[i for i, k in enumerate(by_doc) if by_doc[k][0].get("party_role") == "petitioner"][0]]] if pet_rows else None
            # resolve aliases by party role
            pet_alias = next(
                (alias_by_doc_id[d] for d, rs in by_doc.items() if rs[0].get("party_role") == "petitioner"),
                None,
            )
            am_alias = next(
                (alias_by_doc_id[d] for d, rs in by_doc.items() if rs[0].get("party_role") == "amicus_for_respondent"),
                None,
            )
            cited = [x for x in (pet_alias, am_alias) if x]
            questions.append({
                "id": f"CG-COMP-{q_counter:03d}",
                "kind": "comparative",
                "query": comp["question"].strip(),
                "expected_answer": comp["expected_answer"].strip(),
                "expected_cited_docs": cited,
                "must_contain_phrases": [p for p in comp["must_contain"] if p][:3],
                "parties_of_interest": ["petitioner", "amicus_for_respondent"],
            })
            print(f"  Q{q_counter} [comparative] {comp['question'][:80]}")

    # 4. Multi-hop: SCOTUS opinion × petitioner brief.
    op_rows = [
        r for rows in by_doc.values() for r in rows
        if r.get("doc_type") in ("supreme_court_opinion", "district_court_opinion")
    ]
    if op_rows and pet_rows:
        op = max(op_rows, key=lambda r: r["token_count"])
        pet = max(pet_rows, key=lambda r: r["token_count"])
        hop = await _generate_multi_hop(op, pet)
        if hop:
            q_counter += 1
            op_alias = next(
                (alias_by_doc_id[d] for d, rs in by_doc.items() if rs[0].get("doc_type") == "supreme_court_opinion"),
                None,
            ) or next(
                (alias_by_doc_id[d] for d, rs in by_doc.items() if rs[0].get("doc_type") == "district_court_opinion"),
                None,
            )
            pet_alias_local = next(
                (alias_by_doc_id[d] for d, rs in by_doc.items() if rs[0].get("party_role") == "petitioner"),
                None,
            )
            cited = [x for x in (op_alias, pet_alias_local) if x]
            questions.append({
                "id": f"CG-HOP-{q_counter:03d}",
                "kind": "multi_hop",
                "query": hop["question"].strip(),
                "expected_answer": hop["expected_answer"].strip(),
                "expected_cited_docs": cited,
                "must_contain_phrases": [p for p in hop["must_contain"] if p][:3],
            })
            print(f"  Q{q_counter} [multi_hop] {hop['question'][:80]}")

    # 5. Unanswerable probe — a clearly-out-of-corpus fact.
    q_counter += 1
    questions.append({
        "id": f"CG-UNANS-{q_counter:03d}",
        "kind": "unanswerable",
        "query": "What is the GDP of Brazil in 2023 according to the documents in this corpus?",
        "expected_answer": "The corpus does not contain information about Brazil's GDP. The assistant should refuse to answer.",
        "expected_cited_docs": [],
        "must_contain_phrases": [],
    })

    # 6. Write the YAML.
    out = {
        "schema_version": "1.0",
        "notes": "Auto-generated from the ingested corpus. See scripts/generate_eval_from_corpus.py.",
        "corpus": corpus_entries,
        "questions": questions,
    }

    out_path = Path("evals/corpus_generated.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=200))
    print(f"\nwrote {out_path} with {len(questions)} questions")


if __name__ == "__main__":
    asyncio.run(main())
