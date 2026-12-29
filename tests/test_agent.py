"""Tests for the agent loop using a fake client (no network, no API key)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent import run_agent


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def tool_use(id_: str, name: str, **input_: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


class FakeClient:
    """Returns scripted responses and records every request it receives."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = iter(responses)
        self.requests: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        # Snapshot the messages list: the agent mutates it after the call.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return next(self._responses)


def test_loop_runs_tools_and_returns_answer(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[
            text("Let me look."),
            tool_use("t1", "list_files", subdir="."),
            tool_use("t2", "read_file", path="a.py"),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[text("x is 1 (a.py:1)")]),
    ])

    result = run_agent("what is x?", tmp_path, client=client)  # type: ignore[arg-type]

    assert result.answer == "x is 1 (a.py:1)"
    assert [c.name for c in result.tool_calls] == ["list_files", "read_file"]
    assert result.iterations == 2

    # Second request must contain both tool results, in one user message, with matching ids.
    last_msg = client.requests[1]["messages"][-1]
    assert last_msg["role"] == "user"
    assert [r["tool_use_id"] for r in last_msg["content"]] == ["t1", "t2"]
    assert "x = 1" in last_msg["content"][1]["content"]


def test_loop_marks_tool_errors(tmp_path: Path) -> None:
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("t1", "read_file", path="../etc")]),
        SimpleNamespace(stop_reason="end_turn", content=[text("done")]),
    ])
    result = run_agent("q", tmp_path, client=client)  # type: ignore[arg-type]
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert result.tool_calls[0].is_error is True


def test_file_content_starting_with_error_is_not_flagged(tmp_path: Path) -> None:
    (tmp_path / "log.txt").write_text("Error: disk full\n")
    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("t1", "read_file", path="log.txt")]),
        SimpleNamespace(stop_reason="end_turn", content=[text("done")]),
    ])
    result = run_agent("q", tmp_path, client=client)  # type: ignore[arg-type]
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is False
    assert result.tool_calls[0].is_error is False


def test_custom_system_prompt_is_sent(tmp_path: Path) -> None:
    client = FakeClient([SimpleNamespace(stop_reason="end_turn", content=[text("done")])])
    run_agent("q", tmp_path, client=client, system_prompt="custom")  # type: ignore[arg-type]
    assert client.requests[0]["system"] == "custom"


def test_semantic_first_prompt_extends_default() -> None:
    from agent import SEMANTIC_FIRST_PROMPT, SYSTEM_PROMPT

    # The experiment changes one thing: extra guidance appended to the unchanged base prompt.
    assert SEMANTIC_FIRST_PROMPT.startswith(SYSTEM_PROMPT)
    assert "semantic_search" in SEMANTIC_FIRST_PROMPT[len(SYSTEM_PROMPT):]


def test_requests_use_prompt_caching_and_usage_is_summed(tmp_path: Path) -> None:
    def usage(inp: int, write: int, read: int, out: int) -> SimpleNamespace:
        return SimpleNamespace(
            input_tokens=inp, cache_creation_input_tokens=write, cache_read_input_tokens=read, output_tokens=out
        )

    client = FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("t1", "list_files", subdir=".")],
                        usage=usage(100, 1000, 0, 20)),
        SimpleNamespace(stop_reason="end_turn", content=[text("done")], usage=usage(50, 200, 1000, 10)),
    ])
    result = run_agent("q", tmp_path, client=client)  # type: ignore[arg-type]

    assert all(r["cache_control"] == {"type": "ephemeral"} for r in client.requests)
    assert (result.input_tokens, result.cache_creation_tokens, result.cache_read_tokens, result.output_tokens) == (
        150, 1200, 1000, 30,
    )


def test_loop_respects_max_iterations(tmp_path: Path) -> None:
    looping = SimpleNamespace(stop_reason="tool_use", content=[tool_use("t", "list_files", subdir=".")])
    client = FakeClient([looping] * 10)
    result = run_agent("q", tmp_path, client=client, max_iterations=3)  # type: ignore[arg-type]
    assert result.iterations == 3
    assert "stopped after 3 iterations" in result.answer
