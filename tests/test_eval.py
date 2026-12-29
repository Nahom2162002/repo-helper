"""Tests for the eval's scoring logic and question data (no API calls)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import ToolCall
from eval import PROJECT_DIR, QUESTIONS_FILE, Score, estimate_cost, overlaps, ranges_read, score

AUTH = [{"file": "src/auth.py", "symbol": "login", "lines": [50, 60]}]


def read(header_path: str, start: int, end: int, total: int = 100) -> ToolCall:
    return ToolCall("read_file", {"path": header_path}, f"[{header_path}: lines {start}-{end} of {total}]\n...")


def test_ranges_read_uses_output_header() -> None:
    calls = [read("src/auth.py", 1, 40), read("src/auth.py", 41, 100), read("src/models.py", 1, 10)]
    assert ranges_read(calls) == {"src/auth.py": [(1, 40), (41, 100)], "src/models.py": [(1, 10)]}


def test_ranges_read_ignores_errors() -> None:
    calls = [ToolCall("read_file", {"path": "x"}, "Error: file 'x' not found.", is_error=True)]
    assert ranges_read(calls) == {}


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [((1, 10), (10, 20), True), ((1, 9), (10, 20), False), ((15, 16), (10, 20), True), ((21, 30), (10, 20), False)],
)
def test_overlaps(a: tuple[int, int], b: tuple[int, int], expected: bool) -> None:
    assert overlaps(a, b) is expected


def test_read_answer_hit() -> None:
    assert score([read("src/auth.py", 45, 70)], AUTH) == Score(True, True, True)


def test_opened_file_but_not_the_answer_lines() -> None:
    # The bug this metric exists to catch: file opened, answer was past the truncation point.
    assert score([read("src/auth.py", 1, 40)], AUTH) == Score(True, True, False)


def test_search_result_counts_as_retrieved_only() -> None:
    calls = [ToolCall("semantic_search", {"query": "login"}, "src/auth.py:50-60  (similarity 0.5)\n...")]
    assert score(calls, AUTH) == Score(True, False, False)


def test_list_files_does_not_count() -> None:
    calls = [ToolCall("list_files", {"subdir": "."}, "src/auth.py\nsrc/models.py")]
    assert score(calls, AUTH) == Score(False, False, False)


def test_any_expected_range_is_enough() -> None:
    expected = AUTH + [{"file": "src/models.py", "symbol": "x", "lines": [5, 6]}]
    assert score([read("src/models.py", 1, 10)], expected).read_answer


def test_estimate_cost_haiku() -> None:
    usage = SimpleNamespace(input_tokens=1_000_000, cache_creation_tokens=0, cache_read_tokens=1_000_000, output_tokens=0)
    # $0.10 for uncached input + $0.01 for cache reads (0.1x).
    assert estimate_cost("claude-haiku-5-5", usage) == pytest.approx(0.11)  # type: ignore[arg-type]
    assert estimate_cost("some-unknown-model", usage) is None  # type: ignore[arg-type]


# --- the question data itself ----------------------------------------------

QUESTION_FILES = sorted(QUESTIONS_FILE.parent.glob("questions*.json"))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_default_question_set_exists() -> None:
    assert QUESTIONS_FILE in QUESTION_FILES and len(QUESTION_FILES) >= 2


@pytest.mark.parametrize("path", QUESTION_FILES, ids=lambda p: p.name)
def test_questions_are_well_formed(path: Path) -> None:
    spec = load(path)
    assert {"url", "ref", "path"} <= spec["repo"].keys()
    ids = [q["id"] for q in spec["questions"]]
    assert len(ids) == len(set(ids)) and 10 <= len(ids) <= 15
    for q in spec["questions"]:
        assert q["expected"], q["id"]
        for e in q["expected"]:
            start, end = e["lines"]
            assert 1 <= start <= end, (q["id"], e)


@pytest.mark.parametrize("path", QUESTION_FILES, ids=lambda p: p.name)
def test_expected_line_ranges_match_the_source(path: Path) -> None:
    """Each range must start at its symbol's definition, so the line numbers can't silently drift."""
    spec = load(path)
    repo = PROJECT_DIR / spec["repo"]["path"]
    if not repo.is_dir():
        pytest.skip(f"{spec['repo']['path']} not cloned (run eval.py --questions {path.name} once)")
    for q in spec["questions"]:
        for e in q["expected"]:
            lines = (repo / e["file"]).read_text(encoding="utf-8").splitlines()
            start, end = e["lines"]
            assert end <= len(lines), (q["id"], e)
            name = e["symbol"].split(".")[-1]
            head = "\n".join(lines[start - 1 : start + 2])  # allow for a decorator line
            assert re.search(rf"\b{re.escape(name)}\b", head), (q["id"], e, head)
