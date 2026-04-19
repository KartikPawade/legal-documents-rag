"""Evaluation CLI. ``python -m legal_rag.evaluation --set gold``.

Runs a question set against the live graph and writes results to
``eval_runs/<timestamp>/``. Per-question text metrics are computed always;
RAGAS metrics are added when ``--ragas`` is passed and the package is
available (SPEC §10.1).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from sqlalchemy import text

from legal_rag.embeddings import get_embedder
from legal_rag.evaluation.dataset import EvalQuestion, load_set
from legal_rag.evaluation.metrics import (
    citation_accuracy,
    expected_docs_coverage,
    must_contain_coverage,
    must_not_contain_violation,
    party_attribution_accuracy,
    refusal_accuracy,
)
from legal_rag.orchestration import build_graph
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.reranker import default_reranker
from legal_rag.storage import InMemoryCitationGraph, PostgresDocumentStore, QdrantChunkStore

log = logging.getLogger(__name__)


# --- alias resolver ---------------------------------------------------------


async def _build_doc_alias_resolver(pg: PostgresDocumentStore) -> dict[str, str]:
    """Map gold-set aliases (e.g. ``macquarie_opinion``) to ingested doc_ids.

    Uses substring match against ``source_path`` (filename).
    """
    async with pg._engine.connect() as conn:
        rows = (await conn.execute(
            text("SELECT doc_id, source_path FROM documents")
        )).fetchall()
    docs = [(r[0], r[1] or "") for r in rows]

    alias_hints = {
        "macquarie_opinion": ["22-1165"],
        "fb_pet_brief": ["petbrief", "23-980_pet"],
        "fb_us_amicus": ["bsacus", "amicus"],
        "last_atlantis_opinion": ["USCOURTS", "ilnd", "04-cv-00397"],
        "upright_complaint": ["comp26286"],
    }

    resolver: dict[str, str] = {}
    for alias, hints in alias_hints.items():
        for doc_id, path in docs:
            low = path.lower()
            if any(h.lower() in low for h in hints):
                resolver[alias] = doc_id
                break
    return resolver


# --- runner ----------------------------------------------------------------


async def _run_one(runtime, q: EvalQuestion, deps: dict) -> dict:
    """Invoke the graph for one question, return a result record."""
    config = {"configurable": {"deps": deps, "thread_id": q.id}}
    try:
        final_state = await runtime.ainvoke(
            {"question": q.query, "trace_id": q.id}, config=config
        )
    except Exception as exc:  # noqa: BLE001 — one bad question should not fail the run
        log.exception("graph_failed", extra={"id": q.id})
        return {
            "id": q.id,
            "kind": q.kind,
            "error": str(exc),
            "refused": False,
            "claims": [],
            "evidence": [],
            "summary": "",
        }
    synth = final_state.get("synth")
    refused = bool(final_state.get("refusal")) or (synth.refusal if synth else False)
    evidence = final_state.get("evidence", []) or []
    return {
        "id": q.id,
        "kind": q.kind,
        "query": q.query,
        "classified_kind": final_state.get("classified").kind.value if final_state.get("classified") else None,
        "refused": refused,
        "refusal_reason": final_state.get("refusal_reason") or (synth.refusal_reason if synth else None),
        "summary": synth.summary if synth else "",
        "claims": [
            {"text": c.text, "cites": list(c.supporting_chunk_ids)}
            for c in (synth.claims if synth else [])
        ],
        "evidence": [
            {
                "chunk_id": rc.chunk.chunk_id,
                "doc_id": rc.chunk.doc_id,
                "party_role": rc.chunk.metadata.party_role.value,
                "doc_type": rc.chunk.metadata.doc_type.value,
                "case_name": rc.chunk.metadata.case_name,
                "excerpt": rc.chunk.text[:300],
            }
            for rc in evidence
        ],
        "synth": synth,
        "evidence_obj": evidence,
        "final_state": final_state,
    }


def _score(q: EvalQuestion, rec: dict, alias_resolver: dict[str, str]) -> dict:
    synth = rec.get("synth")
    evidence = rec.get("evidence_obj", [])
    refused = bool(rec.get("refused"))

    if synth is None:
        # Short-circuit path: input guardrail fired before synthesis ran.
        # Score refusal correctness; other metrics are not applicable (1.0 if
        # the refusal was correct, so the run isn't penalised twice).
        correct_refusal = refused == q.should_refuse()
        return {
            "refusal_accuracy": 1.0 if correct_refusal else 0.0,
            "citation_accuracy": 1.0 if correct_refusal else 0.0,
            "must_contain_coverage": 1.0 if correct_refusal else 0.0,
            "must_not_contain_compliance": 1.0 if correct_refusal else 0.0,
            "expected_docs_coverage": 1.0 if correct_refusal else 0.0,
            "party_attribution_accuracy": 1.0 if correct_refusal else 0.0,
        }

    evidence_texts = {rc.chunk.chunk_id: rc.chunk.text for rc in evidence}
    evidence_parties = {rc.chunk.chunk_id: rc.chunk.metadata.party_role.value for rc in evidence}
    parties = set(q.parties_of_interest or [])

    r: dict[str, float] = {}
    r["refusal_accuracy"] = refusal_accuracy(rec["refused"], q.should_refuse()).value
    r["citation_accuracy"] = citation_accuracy(synth, evidence_texts).value
    r["must_contain_coverage"] = must_contain_coverage(synth, q.must_contain_phrases).value
    r["must_not_contain_compliance"] = must_not_contain_violation(synth, q.must_not_contain).value
    r["expected_docs_coverage"] = expected_docs_coverage(
        evidence, q.expected_cited_docs, alias_resolver
    ).value
    r["party_attribution_accuracy"] = party_attribution_accuracy(
        synth, evidence_parties, parties
    ).value
    return r


def _aggregate(records: list[dict]) -> dict:
    """Compute per-metric and per-kind means."""
    metric_names = [
        "refusal_accuracy",
        "citation_accuracy",
        "must_contain_coverage",
        "must_not_contain_compliance",
        "expected_docs_coverage",
        "party_attribution_accuracy",
    ]
    overall: dict[str, float] = {}
    for name in metric_names:
        vals = [r["metrics"][name] for r in records if name in r.get("metrics", {})]
        if vals:
            overall[name] = round(mean(vals), 3)

    by_kind: dict[str, dict[str, float]] = {}
    per_kind_records: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        per_kind_records[r["kind"]].append(r)
    for kind, recs in per_kind_records.items():
        by_kind[kind] = {}
        for name in metric_names:
            vals = [r["metrics"][name] for r in recs if name in r.get("metrics", {})]
            if vals:
                by_kind[kind][name] = round(mean(vals), 3)
        by_kind[kind]["n"] = len(recs)

    return {"overall": overall, "by_kind": by_kind}


async def _run(set_path: Path, out_dir: Path, with_ragas: bool, max_items: int | None) -> None:
    questions = load_set(set_path)
    if max_items:
        questions = questions[:max_items]
    log.info("eval_start", extra={"count": len(questions)})

    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    graph = InMemoryCitationGraph()
    edges_loaded = await graph.hydrate_from_postgres(postgres)
    log.info("citation_graph_hydrated", extra={"edges": edges_loaded})
    embedder = get_embedder()
    from legal_rag.retrieval.parent_expander import ParentExpander
    retriever = HybridRetriever(
        vector_store=qdrant,
        embedder=embedder,
        reranker=default_reranker(),
        parent_expander=ParentExpander(postgres=postgres),
    )
    runtime = build_graph()

    from legal_rag.retrieval.anchors import DocAnchor
    raw_anchors = await postgres.list_doc_anchors()
    anchors = [DocAnchor(**a) for a in raw_anchors]

    deps = {
        "qdrant": qdrant, "postgres": postgres, "graph": graph,
        "embedder": embedder, "retriever": retriever, "anchors": anchors,
    }

    alias_resolver = await _build_doc_alias_resolver(postgres)
    log.info("doc_aliases", extra={"resolved": alias_resolver})

    results: list[dict] = []
    for i, q in enumerate(questions, 1):
        log.info("running", extra={"i": i, "n": len(questions), "id": q.id, "kind": q.kind})
        rec = await _run_one(runtime, q, deps)
        rec["metrics"] = _score(q, rec, alias_resolver)
        rec["expected_refuse"] = q.should_refuse()
        # Strip unserializable fields before writing.
        slim = {
            k: v for k, v in rec.items() if k not in {"synth", "evidence_obj", "final_state"}
        }
        results.append(slim)
        # Console breadcrumb
        print(
            f"  [{i:2d}/{len(questions)}] {q.id:14s} {q.kind:18s} "
            f"refused={rec['refused']} must_contain={rec['metrics']['must_contain_coverage']:.2f} "
            f"docs={rec['metrics']['expected_docs_coverage']:.2f} "
            f"refusal={rec['metrics']['refusal_accuracy']:.0f}"
        )

    agg = _aggregate(results)

    ragas_metrics: dict = {}
    if with_ragas:
        try:
            from legal_rag.evaluation.ragas_runner import run_ragas

            ragas_metrics = await run_ragas(questions, results)
        except Exception as exc:  # noqa: BLE001
            log.exception("ragas_failed", extra={"err": str(exc)})
            ragas_metrics = {"error": str(exc)}

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"eval_{stamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "set_path": str(set_path),
                "count": len(questions),
                "aggregate": agg,
                "ragas": ragas_metrics,
                "results": results,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== Aggregate ===")
    print(json.dumps(agg, indent=2))
    if ragas_metrics:
        print("\n=== RAGAS ===")
        print(json.dumps(ragas_metrics, indent=2))
    print(f"\nWrote {out_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="legal-rag-eval")
    ap.add_argument("--set", default="gold", help="Eval set name under evals/ (without .yaml)")
    ap.add_argument("--out", default="eval_runs", help="Output directory")
    ap.add_argument("--ragas", action="store_true", help="Also run RAGAS metrics (slower, costs LLM calls)")
    ap.add_argument("--limit", type=int, default=None, help="Run only the first N questions")
    args = ap.parse_args()
    path = Path(f"evals/{args.set}.yaml")
    if not path.exists():
        raise SystemExit(f"Eval set not found: {path}")
    asyncio.run(_run(path, Path(args.out), args.ragas, args.limit))


if __name__ == "__main__":
    main()
