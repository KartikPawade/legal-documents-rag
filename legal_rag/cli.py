"""Top-level CLI. ``legal-rag <subcommand>``."""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="legal-rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="Run the ingestion pipeline (see legal-rag-ingest for flags)")
    sub.add_parser("eval", help="Run the evaluation harness (see legal-rag-eval for flags)")
    sub.add_parser("serve", help="Run the FastAPI service with uvicorn")
    args = ap.parse_args()
    if args.cmd == "ingest":
        from legal_rag.ingestion.pipeline import cli as ingest_cli
        ingest_cli()
    elif args.cmd == "eval":
        from legal_rag.evaluation.__main__ import main as eval_main
        eval_main()
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("legal_rag.app:app", host="0.0.0.0", port=8080, reload=False)


if __name__ == "__main__":
    main()
