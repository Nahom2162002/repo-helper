"""Tests for the eval's scoring logic (no API calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import ToolCall
from eval import files_opened, normalize_path, score


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.py").write_text("x\n")
    (tmp_path / "src" / "models.py").write_text("y\n")
    return tmp_path


@pytest.mark.parametrize("given", ["src/auth.py", "./src/auth.py", "src\\auth.py", "src/../src/auth.py"])
def test_normalize_path_variants(repo: Path, given: str) -> None:
    assert normalize_path(repo, given) == "src/auth.py"


def test_normalize_absolute_path(repo: Path) -> None:
    assert normalize_path(repo, str(repo / "src" / "auth.py")) == "src/auth.py"


def test_normalize_outside_repo(repo: Path) -> None:
    assert normalize_path(repo, "../elsewhere.py") is None


def test_opened_hit(repo: Path) -> None:
    calls = [ToolCall("read_file", {"path": "./src/auth.py"}, "x\n")]
    assert score(repo, calls, ["src/auth.py"]) == (True, True)


def test_failed_read_does_not_count(repo: Path) -> None:
    calls = [ToolCall("read_file", {"path": "src/auth.py"}, "Error: file not found")]
    assert files_opened(repo, calls) == []
    assert score(repo, calls, ["src/auth.py"]) == (False, False)


def test_search_result_counts_as_retrieved_not_opened(repo: Path) -> None:
    calls = [ToolCall("semantic_search", {"query": "auth"}, "src/auth.py:1-1  (similarity 0.5)\nx")]
    assert score(repo, calls, ["src/auth.py"]) == (True, False)


def test_list_files_does_not_count(repo: Path) -> None:
    calls = [ToolCall("list_files", {"subdir": "."}, "src/auth.py\nsrc/models.py")]
    assert score(repo, calls, ["src/auth.py"]) == (False, False)


def test_any_expected_file_is_enough(repo: Path) -> None:
    calls = [ToolCall("read_file", {"path": "src/models.py"}, "y\n")]
    assert score(repo, calls, ["src/auth.py", "src/models.py"]) == (True, True)


def test_wrong_file_is_miss(repo: Path) -> None:
    calls = [ToolCall("read_file", {"path": "src/models.py"}, "y\n")]
    assert score(repo, calls, ["src/auth.py"]) == (False, False)
