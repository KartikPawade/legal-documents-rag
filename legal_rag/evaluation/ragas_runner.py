"""RAGAS metrics wrapper.

Takes the already-computed per-question results from the main eval runner
(question, generated answer, retrieved contexts, reference answer) and runs
the RAGAS metric suite. The LLM judge is driven by the same provider the
application uses (OpenAI or Anthropic, via our factory).
"""

from __future__ import annotations

import logging
from typing import Any

from legal_rag.evaluation.dataset import EvalQuestion
from legal_rag.llm import get_chat_model

log = logging.getLogger(__name__)


async def run_ragas(
    questions: list[EvalQuestion],
    results: list[dict],
) -> dict[str, Any]:
    """Score the non-refusal questions with RAGAS. Returns aggregate scores.

    Why non-refusal only: RAGAS's faithfulness/answer_correctness expect a
    generated answer string and a reference answer; they are not meaningful
    for refusals where both are empty.
    """
    from openai import AsyncOpenAI, OpenAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    from legal_rag.config import get_settings

    # Index results by id for alignment.
    res_by_id = {r["id"]: r for r in results}

    samples: list = []
    for q in questions:
        r = res_by_id.get(q.id)
        if r is None:
            continue
        if r.get("refused"):
            continue  # skip refusals — they produce no answer to judge
        if not q.expected_answer:
            continue  # no reference, RAGAS can't judge correctness

        answer_text = r.get("summary") or " ".join(
            c.get("text", "") for c in (r.get("claims") or [])
        )
        if not answer_text.strip():
            continue
        contexts = [e["excerpt"] for e in r.get("evidence", []) if e.get("excerpt")]
        if not contexts:
            continue

        samples.append(
            SingleTurnSample(
                user_input=q.query,
                response=answer_text,
                retrieved_contexts=contexts,
                reference=q.expected_answer,
            )
        )

    if not samples:
        return {"note": "no eligible samples for RAGAS (all refused or missing references)"}

    log.info("ragas_start", extra={"samples": len(samples)})

    # RAGAS collections metrics need an instructor-wrapped LLM; build one
    # against whichever provider is configured (OpenAI here).
    settings = get_settings()
    if settings.llm.provider.lower() != "openai" or settings.openai_api_key is None:
        return {"note": "RAGAS scoring requires an OpenAI key in current config"}

    # Async client required — RAGAS collections metrics use agenerate().
    openai_client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    judge_llm = llm_factory(
        model=settings.llm.verifier_model,
        provider="openai",
        client=openai_client,
    )
    # Embedder for AnswerRelevancy and AnswerCorrectness semantic similarity.
    embedder = embedding_factory(
        provider="openai",
        model="text-embedding-3-small",
        client=openai_client,
    )

    faithfulness_m = Faithfulness(llm=judge_llm)
    answer_rel_m = AnswerRelevancy(llm=judge_llm, embeddings=embedder)
    ctx_prec_m = ContextPrecision(llm=judge_llm)
    ctx_rec_m = ContextRecall(llm=judge_llm)
    answer_corr_m = AnswerCorrectness(llm=judge_llm, embeddings=embedder)

    # Collections metrics are scored per-sample via ascore(). Loop with a
    # small concurrency cap to stay within rate limits.
    import asyncio as _asyncio

    async def _score_sample(s) -> dict:
        out = {}
        try:
            out["faithfulness"] = float(
                (await faithfulness_m.ascore(s.user_input, s.response, s.retrieved_contexts)).value
            )
        except Exception as e:  # noqa: BLE001
            log.warning("faithfulness_failed", extra={"err": str(e)})
        try:
            out["answer_relevancy"] = float(
                (await answer_rel_m.ascore(s.user_input, s.response)).value
            )
        except Exception as e:  # noqa: BLE001
            log.warning("answer_relevancy_failed", extra={"err": str(e)})
        try:
            out["context_precision"] = float(
                (await ctx_prec_m.ascore(s.user_input, s.reference, s.retrieved_contexts)).value
            )
        except Exception as e:  # noqa: BLE001
            log.warning("context_precision_failed", extra={"err": str(e)})
        try:
            out["context_recall"] = float(
                (await ctx_rec_m.ascore(s.user_input, s.retrieved_contexts, s.reference)).value
            )
        except Exception as e:  # noqa: BLE001
            log.warning("context_recall_failed", extra={"err": str(e)})
        try:
            out["answer_correctness"] = float(
                (await answer_corr_m.ascore(s.user_input, s.response, s.reference)).value
            )
        except Exception as e:  # noqa: BLE001
            log.warning("answer_correctness_failed", extra={"err": str(e)})
        return out

    # Lower concurrency: each sample fans out to 5 LLM calls (each of which
    # is also async-batched by RAGAS internals), so 4 samples ≈ 20 in-flight
    # which trips rate limits on lower-tier OpenAI accounts. 2 is safer.
    sem = _asyncio.Semaphore(2)

    async def _bounded(s):
        async with sem:
            return await _score_sample(s)

    per_sample = await _asyncio.gather(*(_bounded(s) for s in samples))

    agg: dict[str, Any] = {}
    for name in ("faithfulness", "answer_relevancy", "context_precision",
                 "context_recall", "answer_correctness"):
        vals = [row[name] for row in per_sample if name in row]
        if vals:
            agg[name] = round(sum(vals) / len(vals), 3)
            agg[f"{name}_n"] = len(vals)
    agg["samples"] = len(samples)
    return agg
