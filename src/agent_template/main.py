"""CLI entry point.

Loads `.env` and settles the tracing flag before anything else builds a client — the
LangSmith wrapper is chosen at client-construction time, so a late `LANGSMITH_TRACING`
would have no effect.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-template", description="Run the example agent over a text file."
    )
    parser.add_argument("source", type=Path, help="Text or markdown file to summarise.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config; defaults to ./config.yaml if present, else the built-ins.",
    )
    tracing = parser.add_mutually_exclusive_group()
    tracing.add_argument(
        "--langsmith",
        dest="langsmith",
        action="store_true",
        default=None,
        help="Force LangSmith tracing on.",
    )
    tracing.add_argument(
        "--no-langsmith",
        dest="langsmith",
        action="store_false",
        help="Force LangSmith tracing off.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()

    if args.langsmith is not None:
        os.environ["LANGSMITH_TRACING"] = "true" if args.langsmith else "false"

    # Imported after the env is settled, and after argument parsing, so `--help`
    # stays instant and never pulls in a provider SDK.
    from langsmith import trace as ls_trace

    from agent_template.agents.example_role import build_example_role
    from agent_template.config import resolve_config

    config = resolve_config(args.config)
    source_text = args.source.read_text(encoding="utf-8")

    summarise = build_example_role(config)
    with ls_trace(f"agent-template:{args.source.name}", run_type="chain", tags=["cli"]):
        result = summarise(source_text)

    sys.stdout.write(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
