"""Tests for the MCP server, using the SDK's in-process client (no subprocess, no API key)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from mcp_server import create_server


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n")
    (tmp_path / ".env").write_text("KEY=secret\n")
    return tmp_path


def call_full(repo: Path, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Call a tool over MCP; return (text, is_error)."""

    async def go() -> tuple[str, bool]:
        async with Client(create_server(repo)) as client:
            result = await client.call_tool(name, args)
            return "".join(getattr(c, "text", "") for c in result.content), bool(result.is_error)

    return asyncio.run(go())


def call(repo: Path, name: str, args: dict[str, Any]) -> str:
    return call_full(repo, name, args)[0]


def test_lists_all_four_tools(repo: Path) -> None:
    async def go() -> list[Any]:
        async with Client(create_server(repo)) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(go())
    assert {t.name for t in tools} == {"list_files", "read_file", "search_code", "semantic_search"}
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)
    read = next(t for t in tools if t.name == "read_file")
    assert read.input_schema["required"] == ["path"]


def test_read_file(repo: Path) -> None:
    text, is_error = call_full(repo, "read_file", {"path": "app.py"})
    assert "def greet" in text and not is_error


def test_read_file_line_range(repo: Path) -> None:
    text = call(repo, "read_file", {"path": "app.py", "start_line": 2, "end_line": 2})
    assert text == "[app.py: lines 2-2 of 2]\n    2      return 'hello'"


def test_errors_set_is_error(repo: Path) -> None:
    text, is_error = call_full(repo, "read_file", {"path": "../x"})
    assert is_error and "outside the repository" in text


def test_secret_file_blocked(repo: Path) -> None:
    assert "secret" not in call(repo, "list_files", {})
    assert "may contain secrets" in call(repo, "read_file", {"path": ".env"})


def test_search_code(repo: Path) -> None:
    assert "app.py:2:" in call(repo, "search_code", {"query": "hello"})


def test_semantic_search_unindexed(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import indexer

    monkeypatch.setattr(indexer, "CHROMA_DIR", tmp_path / "no-index")
    assert "not been indexed" in call(repo, "semantic_search", {"query": "greeting"})
