"""Stage 3: retrieval evaluation.

For each question in evals/questions.json, run the agent and check what its tool calls
actually found. Runs two configurations side by side:

  baseline  - list_files, read_file, search_code
  semantic  - the same plus semantic_search

Three hit levels per question, from loosest to strictest:
  retrieved    an expected file was opened, or appeared in a search result
  opened       an expected file was opened with read_file (any part of it)
  read answer  a read_file call showed lines overlapping the code that answers the question

Usage:
  python eval.py                      # both configs, all questions
  python eval.py --config semantic    # one config
  python eval.py --limit 3 --repeats 2
  python eval.py --questions evals/questions_pip.json   # the larger pip question set
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic

from agent import SEMANTIC_FIRST_PROMPT, SYSTEM_PROMPT, AgentResult, ToolCall, run_agent
from config import MODEL
from main import load_env
from tools import ALL_TOOL_SCHEMAS, BASE_TOOL_SCHEMAS

PROJECT_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_DIR / "evals" / "questions.json"
RESULTS_DIR = PROJECT_DIR / "evals" / "results"


@dataclass(frozen=True)
class Config:
    tools: list[dict[str, Any]]
    system_prompt: str = SYSTEM_PROMPT


# Each config changes exactly one thing relative to the one above it.
CONFIGS: dict[str, Config] = {
    "baseline": Config(BASE_TOOL_SCHEMAS),                         # Stage 1 tools
    "semantic": Config(ALL_TOOL_SCHEMAS),                          # + semantic_search
    "semantic-first": Config(ALL_TOOL_SCHEMAS, SEMANTIC_FIRST_PROMPT),  # + prompt to use it first
}
# What --config both means (kept for the original with/without comparison).
DEFAULT_CONFIGS = ["baseline", "semantic"]

# Tools whose output counts as "retrieving" a file when the file's path appears in it.
# list_files is excluded: it prints every path, so it would make everything a hit.
SEARCH_TOOLS = frozenset({"search_code", "semantic_search"})

# read_file's first output line, e.g. "[src/app.py: lines 1-400 of 900]".
READ_HEADER = re.compile(r"^\[(?P<path>.+?): lines (?P<start>\d+)-(?P<end>\d+) of \d+\]")

# Approximate USD per million tokens: (input, output, cache-read multiplier).
# Cache writes (5-minute TTL) cost 1.25x input. Update from the pricing page as needed.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.05),
    "claude-opus-5-5": (4.00, 20.00, 0.05),
}


@dataclass
class Score:
    retrieved: bool
    opened: bool
    read_answer: bool


@dataclass
class RunResult:
    question_id: str
    config: str
    score: Score | None
    tool_calls: int = 0
    api_calls: int = 0
    input_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    seconds: float = 0.0
    tools_used: list[str] = field(default_factory=list)
    lines_read: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
# Scoring (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def ranges_read(calls: list[ToolCall]) -> dict[str, list[tuple[int, int]]]:
    """Map each file to the line ranges read_file actually showed (from its output header)."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    for c in calls:
        if c.name != "read_file" or c.is_error:
            continue
        m = READ_HEADER.match(c.result)
        if m:
            ranges.setdefault(m["path"], []).append((int(m["start"]), int(m["end"])))
    return ranges


def overlaps(a: tuple[int, int], b: tuple[int, int] | list[int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def files_surfaced(calls: list[ToolCall], candidates: set[str]) -> set[str]:
    """Which candidate paths appeared in the output of a search tool."""
    return {
        path
        for c in calls
        if c.name in SEARCH_TOOLS and not c.is_error
        for path in candidates
        if path in c.result
    }


def score(calls: list[ToolCall], expected: list[dict[str, Any]]) -> Score:
    files = {e["file"] for e in expected}
    read = ranges_read(calls)
    opened = bool(files & read.keys())
    read_answer = any(
        overlaps(r, e["lines"]) for e in expected for r in read.get(e["file"], [])
    )
    retrieved = opened or bool(files_surfaced(calls, files))
    return Score(retrieved=retrieved, opened=opened, read_answer=read_answer)


def estimate_cost(model: str, res: AgentResult) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out, read_mult = PRICES[model]
    return (
        res.input_tokens * price_in
        + res.cache_creation_tokens * price_in * 1.25
        + res.cache_read_tokens * price_in * read_mult
        + res.output_tokens * price_out
    ) / 1_000_000


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_one(repo: Path, q: dict[str, Any], config: str, model: str, client: anthropic.Anthropic) -> RunResult:
    start = time.perf_counter()
    try:
        cfg = CONFIGS[config]
        res = run_agent(
            q["question"], repo, model=model, tools=cfg.tools, system_prompt=cfg.system_prompt, client=client
        )
    except anthropic.APIError as e:
        return RunResult(q["id"], config, None, seconds=time.perf_counter() - start, error=str(e))

    return RunResult(
        question_id=q["id"],
        config=config,
        score=score(res.tool_calls, q["expected"]),
        tool_calls=len(res.tool_calls),
        api_calls=res.iterations,
        input_tokens=res.input_tokens,
        cache_creation_tokens=res.cache_creation_tokens,
        cache_read_tokens=res.cache_read_tokens,
        output_tokens=res.output_tokens,
        cost_usd=estimate_cost(model, res),
        seconds=time.perf_counter() - start,
        tools_used=[c.name for c in res.tool_calls],
        lines_read=ranges_read(res.tool_calls),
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
    mine = [r for r in results if r.config == config]
    runs = [r for r in mine if r.score is not None]
    n = len(runs) or 1

    def avg(attr: str) -> float:
        return sum(getattr(r, attr) for r in runs) / n

    costs = [r.cost_usd for r in runs if r.cost_usd is not None]
    return {
        "runs": len(runs),
        "errors": len(mine) - len(runs),
        "read_answer_accuracy": sum(r.score.read_answer for r in runs) / n,
        "opened_accuracy": sum(r.score.opened for r in runs) / n,
        "retrieval_accuracy": sum(r.score.retrieved for r in runs) / n,
        "avg_tool_calls": avg("tool_calls"),
        "avg_api_calls": avg("api_calls"),
        "avg_input_tokens": avg("input_tokens"),
        "avg_cache_read_tokens": avg("cache_read_tokens"),
        "avg_cache_creation_tokens": avg("cache_creation_tokens"),
        "avg_output_tokens": avg("output_tokens"),
        "avg_cost_usd": sum(costs) / len(costs) if costs else float("nan"),
        "total_cost_usd": sum(costs),
        "avg_seconds": avg("seconds"),
        "semantic_search_share": sum("semantic_search" in r.tools_used for r in runs) / n,
    }


def cell(r: RunResult) -> str:
    if r.score is None:
        return "ERR"
    s = r.score
    return f"{'R' if s.retrieved else '-'}{'O' if s.opened else '-'}{'A' if s.read_answer else '-'} {r.tool_calls:>2}"


def print_per_question(results: list[RunResult], questions: list[dict[str, Any]], configs: list[str]) -> None:
    print("\nPer question  (R = retrieved, O = opened, A = read answer lines, number = tool calls)\n")
    print(f"{'question':<20}" + "".join(f"{c:>18}" for c in configs))
    for q in questions:
        row = f"{q['id']:<20}"
        for c in configs:
            runs = [r for r in results if r.question_id == q["id"] and r.config == c]
            row += f"{' | '.join(cell(r) for r in runs):>18}"
        print(row)


def print_summary(summaries: dict[str, dict[str, float]]) -> None:
    configs = list(summaries)
    rows = [
        ("Read answer accuracy", "read_answer_accuracy", "{:.0%}"),
        ("Opened accuracy", "opened_accuracy", "{:.0%}"),
        ("Retrieval accuracy", "retrieval_accuracy", "{:.0%}"),
        ("Avg tool calls", "avg_tool_calls", "{:.1f}"),
        ("Avg API calls", "avg_api_calls", "{:.1f}"),
        ("Avg uncached input", "avg_input_tokens", "{:,.0f}"),
        ("Avg cache reads", "avg_cache_read_tokens", "{:,.0f}"),
        ("Avg cache writes", "avg_cache_creation_tokens", "{:,.0f}"),
        ("Avg output tokens", "avg_output_tokens", "{:,.0f}"),
        ("Avg est. cost (USD)", "avg_cost_usd", "${:.4f}"),
        ("Avg seconds", "avg_seconds", "{:.1f}"),
        ("Used semantic_search", "semantic_search_share", "{:.0%}"),
    ]
    print("\nSummary\n")
    print(f"{'':<22}" + "".join(f"{c:>12}" for c in configs))
    for label, key, fmt in rows:
        print(f"{label:<22}" + "".join(f"{fmt.format(summaries[c][key]):>12}" for c in configs))
    print(f"{'Runs (errors)':<22}" + "".join(
        f"{summaries[c]['runs']:.0f} ({summaries[c]['errors']:.0f})".rjust(12) for c in configs
    ))
    total = sum(s["total_cost_usd"] for s in summaries.values())
    print(f"\nEstimated total cost: ${total:.3f}")


def save(
    results: list[RunResult], summaries: dict[str, dict[str, float]], model: str, questions_file: Path
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{questions_file.stem}.json"
    out.write_text(json.dumps(
        {"model": model, "questions": questions_file.name, "summary": summaries,
         "runs": [asdict(r) for r in results]},
        indent=2,
    ))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate repo-helper retrieval with and without semantic_search.")
    p.add_argument("--questions", type=Path, default=QUESTIONS_FILE,
                   help="Question set to run (default: evals/questions.json, about psf/requests).")
    p.add_argument(
        "--config", choices=["both", "all", *CONFIGS], default="both",
        help="both = baseline + semantic (default); all = every config; or one config by name.",
    )
    p.add_argument("--model", default=MODEL)
    p.add_argument("--limit", type=int, help="Only run the first N questions.")
    p.add_argument("--repeats", type=int, default=1, help="Runs per question per config (results vary run to run).")
    p.add_argument("--workers", type=int, default=4, help="Parallel agent runs.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    spec = json.loads(args.questions.read_text())
    questions: list[dict[str, Any]] = spec["questions"][: args.limit]
    configs = {"both": DEFAULT_CONFIGS, "all": list(CONFIGS)}.get(args.config, [args.config])

    repo = ensure_repo(spec["repo"])
    if any(CONFIGS[c].tools is ALL_TOOL_SCHEMAS for c in configs):
        ensure_index(repo)

    jobs = [(q, c) for q in questions for c in configs for _ in range(args.repeats)]
    print(f"Running {len(jobs)} agent runs with {args.model} ...", file=sys.stderr)
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: run_one(repo, job[0], job[1], args.model, client), jobs))

    summaries = {c: summarize(results, c) for c in configs}
    print_per_question(results, questions, configs)
    print_summary(summaries)
    out = save(results, summaries, args.model, args.questions)
    print(f"\nSaved to {out.resolve().relative_to(PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
