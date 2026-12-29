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


def call(repo: Path, name: str, args: dict[str, Any]) -> str:
    async def go() -> str:
        async with Client(create_server(repo)) as client:
            result = await client.call_tool(name, args)
            return "".join(getattr(c, "text", "") for c in result.content)

    return asyncio.run(go())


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
    assert "def greet" in call(repo, "read_file", {"path": "app.py"})


def test_path_escape_blocked(repo: Path) -> None:
    assert "outside the repository" in call(repo, "read_file", {"path": "../x"})


def test_secret_file_blocked(repo: Path) -> None:
    assert "secret" not in call(repo, "list_files", {})
    assert "may contain secrets" in call(repo, "read_file", {"path": ".env"})


def test_search_code(repo: Path) -> None:
    assert "app.py:2:" in call(repo, "search_code", {"query": "hello"})


def test_semantic_search_unindexed(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import indexer

    monkeypatch.setattr(indexer, "CHROMA_DIR", tmp_path / "no-index")
    assert "not been indexed" in call(repo, "semantic_search", {"query": "greeting"})
