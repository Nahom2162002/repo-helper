"""CLI entry point.

    python main.py --repo <path> --index          # build the semantic index (Stage 2)
    python main.py --repo <path> "question"       # ask a question
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

from agent import ToolCall, run_agent
from config import MODEL
from tools import ALL_TOOL_SCHEMAS, BASE_TOOL_SCHEMAS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ask Claude questions about a local codebase.")
    p.add_argument("--repo", required=True, type=Path, help="Path to the repository root.")
    p.add_argument("question", nargs="?", help="Question about the code.")
    p.add_argument("--index", action="store_true", help="(Re)build the semantic search index and exit.")
    p.add_argument("--no-semantic", action="store_true", help="Don't offer the semantic_search tool.")
    p.add_argument("--model", default=MODEL, help=f"Claude model ID (default: {MODEL}).")
    args = p.parse_args(argv)
    if not args.index and not args.question:
        p.error("a question is required (or pass --index)")
    return args


def load_env() -> None:
    # Load ANTHROPIC_API_KEY from .env next to this file. A variable already set in the
    # shell wins, and an empty value is ignored so the SDK can fall back to `ant auth login`.
    load_dotenv(Path(__file__).with_name(".env"))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ.pop("ANTHROPIC_API_KEY", None)


def print_tool_call(call: ToolCall) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in call.args.items())
    print(f"  -> {call.name}({args})  [{call.result_chars} chars]", file=sys.stderr)


def cmd_index(repo: Path) -> int:
    from indexer import index_repo  # heavy imports only when indexing

    print(f"Indexing {repo} (first run downloads a ~80 MB embedding model)...", file=sys.stderr)
    start = time.perf_counter()
    files, chunks = index_repo(repo)
    print(f"Indexed {files} files into {chunks} chunks in {time.perf_counter() - start:.1f}s.")
    return 0


def choose_tools(repo: Path, no_semantic: bool) -> list[dict[str, Any]]:
    if no_semantic:
        return BASE_TOOL_SCHEMAS
    from indexer import is_indexed

    if is_indexed(repo):
        return ALL_TOOL_SCHEMAS
    print("(no semantic index for this repo; run with --index to enable semantic_search)", file=sys.stderr)
    return BASE_TOOL_SCHEMAS


def cmd_ask(repo: Path, question: str, model: str, no_semantic: bool) -> int:
    tools = choose_tools(repo, no_semantic)
    print(f"Tool calls (repo: {repo}):", file=sys.stderr)
    try:
        result = run_agent(question, repo, model=model, tools=tools, on_tool_call=print_tool_call)
    except anthropic.AuthenticationError:
        print("Error: no valid credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1
    except anthropic.APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}", file=sys.stderr)
        return 1
    except anthropic.APIConnectionError as e:
        print(f"Connection error: {e}", file=sys.stderr)
        return 1

    print(f"\n{len(result.tool_calls)} tool calls, {result.iterations} API calls\n", file=sys.stderr)
    print(result.answer)
    return 0


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    repo: Path = args.repo.resolve()
    if not repo.is_dir():
        print(f"Error: {repo} is not a directory.", file=sys.stderr)
        return 2
    if args.index:
        return cmd_index(repo)
    return cmd_ask(repo, args.question, args.model, args.no_semantic)


if __name__ == "__main__":
    sys.exit(main())
