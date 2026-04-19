"""Run RAGAS against a completed eval JSON without re-invoking the graph.

Usage: python scripts/ragas_from_run.py eval_runs/eval_<ts>.json
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from legal_rag.evaluation.dataset import load_set
from legal_rag.evaluation.ragas_runner import run_ragas


async def main() -> None:
    if len(sys.argv) < 2:
        print("usage: ragas_from_run.py <path-to-eval-json>")
        sys.exit(1)
    run_path = Path(sys.argv[1])
    data = json.loads(run_path.read_text())

    questions = load_set(Path("evals/gold.yaml"))
    ragas = await run_ragas(questions, data["results"])
    print(json.dumps(ragas, indent=2))

    data["ragas"] = ragas
    run_path.write_text(json.dumps(data, indent=2, default=str))
    print(f"\nUpdated {run_path}")


if __name__ == "__main__":
    asyncio.run(main())
