"""Stage 3: retrieval evaluation.

For each question in evals/questions.json, run the agent and check whether its tool
calls retrieved any of the expected files. Runs two configurations side by side:

  baseline  - list_files, read_file, search_code
  semantic  - the same plus semantic_search

Usage:
  python eval.py                      # both configs, all questions
  python eval.py --config semantic    # one config
  python eval.py --limit 3 --repeats 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic

from agent import ToolCall, run_agent
from config import MODEL
from main import load_env
from tools import ALL_TOOL_SCHEMAS, BASE_TOOL_SCHEMAS, rel, resolve_in_repo

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "evals" / "questions.json"
RESULTS_DIR = PROJECT_DIR / "evals" / "results"

CONFIGS: dict[str, list[dict[str, Any]]] = {
    "baseline": BASE_TOOL_SCHEMAS,
    "semantic": ALL_TOOL_SCHEMAS,
}

# Tools whose output counts as "retrieving" a file when the file's path appears in it.
# list_files is excluded: it prints every path, so it would make everything a hit.
SEARCH_TOOLS = frozenset({"search_code", "semantic_search"})


@dataclass
class RunResult:
    question_id: str
    config: str
    retrieved: bool  # an expected file was opened or returned by a search tool
    opened: bool  # an expected file was opened with read_file
    tool_calls: int
    api_calls: int
    input_tokens: int
    output_tokens: int
    seconds: float
    tools_used: list[str] = field(default_factory=list)
    files_opened: list[str] = field(default_factory=list)
    error: str | None = None


# ---------------------------------------------------------------------------
# Scoring (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def normalize_path(repo: Path, path: str) -> str | None:
    """Turn whatever path the model passed ('./a/b.py', 'a\\b.py', absolute) into 'a/b.py'."""
    resolved = resolve_in_repo(repo, path)
    return rel(repo, resolved) if resolved is not None else None


def files_opened(repo: Path, calls: list[ToolCall]) -> list[str]:
    opened: list[str] = []
    for c in calls:
        if c.name == "read_file" and not c.result.startswith("Error"):
            p = normalize_path(repo, str(c.args.get("path", "")))
            if p and p not in opened:
                opened.append(p)
    return opened


def files_surfaced(calls: list[ToolCall], candidates: list[str]) -> set[str]:
    """Which candidate paths appeared in the output of a search tool."""
    return {
        path
        for c in calls
        if c.name in SEARCH_TOOLS
        for path in candidates
        if path in c.result
    }


def score(repo: Path, calls: list[ToolCall], expected: list[str]) -> tuple[bool, bool]:
    """Return (retrieved, opened) for one run."""
    opened = set(files_opened(repo, calls))
    opened_hit = bool(opened & set(expected))
    retrieved_hit = opened_hit or bool(files_surfaced(calls, expected))
    return retrieved_hit, opened_hit


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_one(repo: Path, q: dict[str, Any], config: str, model: str, client: anthropic.Anthropic) -> RunResult:
    start = time.perf_counter()
    try:
        res = run_agent(q["question"], repo, model=model, tools=CONFIGS[config], client=client)
    except anthropic.APIError as e:
        return RunResult(q["id"], config, False, False, 0, 0, 0, 0, time.perf_counter() - start, error=str(e))

    retrieved, opened = score(repo, res.tool_calls, q["expected_files"])
    return RunResult(
        question_id=q["id"],
        config=config,
        retrieved=retrieved,
        opened=opened,
        tool_calls=len(res.tool_calls),
        api_calls=res.iterations,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        seconds=time.perf_counter() - start,
        tools_used=[c.name for c in res.tool_calls],
        files_opened=files_opened(repo, res.tool_calls),
    )


def ensure_repo(spec: dict[str, str]) -> Path:
    """Clone the sample repo at the pinned ref if it's missing."""
    repo = PROJECT_DIR / spec["path"]
    if not repo.is_dir():
        print(f"Cloning {spec['url']}@{spec['ref']} into {repo} ...", file=sys.stderr)
        subprocess.run(
            ["git", "clone", "--quiet", "--depth", "1", "--branch", spec["ref"], spec["url"], str(repo)],
            check=True,
        )
    return repo


def ensure_index(repo: Path) -> None:
    from indexer import index_repo, is_indexed

    if not is_indexed(repo):
        print("Building semantic index for the sample repo ...", file=sys.stderr)
        files, chunks = index_repo(repo)
        print(f"Indexed {files} files into {chunks} chunks.", file=sys.stderr)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summarize(results: list[RunResult], config: str) -> dict[str, float]:
    runs = [r for r in results if r.config == config and r.error is None]
    n = len(runs) or 1
    return {
        "runs": len(runs),
        "errors": sum(1 for r in results if r.config == config and r.error),
        "retrieval_accuracy": sum(r.retrieved for r in runs) / n,
        "opened_accuracy": sum(r.opened for r in runs) / n,
        "avg_tool_calls": sum(r.tool_calls for r in runs) / n,
        "avg_api_calls": sum(r.api_calls for r in runs) / n,
        "avg_input_tokens": sum(r.input_tokens for r in runs) / n,
        "avg_output_tokens": sum(r.output_tokens for r in runs) / n,
        "avg_seconds": sum(r.seconds for r in runs) / n,
        "semantic_search_share": sum("semantic_search" in r.tools_used for r in runs) / n,
    }


def print_per_question(results: list[RunResult], questions: list[dict[str, Any]], configs: list[str]) -> None:
    print("\nPer question  (R = retrieved, O = opened, number = tool calls)\n")
    print(f"{'question':<20}" + "".join(f"{c:>16}" for c in configs))
    for q in questions:
        row = f"{q['id']:<20}"
        for c in configs:
            runs = [r for r in results if r.question_id == q["id"] and r.config == c]
            cells = [("ERR" if r.error else f"{'R' if r.retrieved else '-'}{'O' if r.opened else '-'} {r.tool_calls:>2}") for r in runs]
            row += f"{' | '.join(cells):>16}"
        print(row)


def print_summary(summaries: dict[str, dict[str, float]]) -> None:
    configs = list(summaries)
    rows = [
        ("Retrieval accuracy", "retrieval_accuracy", "{:.0%}"),
        ("Opened accuracy", "opened_accuracy", "{:.0%}"),
        ("Avg tool calls", "avg_tool_calls", "{:.1f}"),
        ("Avg API calls", "avg_api_calls", "{:.1f}"),
        ("Avg input tokens", "avg_input_tokens", "{:,.0f}"),
        ("Avg output tokens", "avg_output_tokens", "{:,.0f}"),
        ("Avg seconds", "avg_seconds", "{:.1f}"),
        ("Used semantic_search", "semantic_search_share", "{:.0%}"),
        ("Runs (errors)", None, None),
    ]
    print("\nSummary\n")
    print(f"{'':<22}" + "".join(f"{c:>12}" for c in configs))
    for label, key, fmt in rows:
        if key is None:
            vals = [f"{summaries[c]['runs']:.0f} ({summaries[c]['errors']:.0f})" for c in configs]
        else:
            vals = [fmt.format(summaries[c][key]) for c in configs]
        print(f"{label:<22}" + "".join(f"{v:>12}" for v in vals))


def save(results: list[RunResult], summaries: dict[str, dict[str, float]], model: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(
        {"model": model, "summary": summaries, "runs": [asdict(r) for r in results]}, indent=2
    ))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate repo-helper retrieval with and without semantic_search.")
    p.add_argument("--config", choices=["both", *CONFIGS], default="both")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--limit", type=int, help="Only run the first N questions.")
    p.add_argument("--repeats", type=int, default=1, help="Runs per question per config (results vary run to run).")
    p.add_argument("--workers", type=int, default=4, help="Parallel agent runs.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    spec = json.loads(QUESTIONS_FILE.read_text())
    questions: list[dict[str, Any]] = spec["questions"][: args.limit]
    configs = list(CONFIGS) if args.config == "both" else [args.config]

    repo = ensure_repo(spec["repo"])
    if "semantic" in configs:
        ensure_index(repo)

    jobs = [(q, c) for q in questions for c in configs for _ in range(args.repeats)]
    print(f"Running {len(jobs)} agent runs with {args.model} ...", file=sys.stderr)
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: run_one(repo, job[0], job[1], args.model, client), jobs))

    summaries = {c: summarize(results, c) for c in configs}
    print_per_question(results, questions, configs)
    print_summary(summaries)
    print(f"\nSaved to {save(results, summaries, args.model).relative_to(PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
