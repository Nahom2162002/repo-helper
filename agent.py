"""A hand-built tool-use loop on top of the Anthropic Messages API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import anthropic

from config import MAX_ITERATIONS, MAX_TOKENS, MODEL
from tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = """You are repo-helper, an assistant that answers questions about a local codebase.
Use the tools to look at the actual code before answering; do not guess about code you have not read.
Prefer search_code to locate things, then read_file to confirm. When you answer, cite the
relevant file paths (and line numbers when you have them). If the code doesn't answer the
question, say so."""


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: str = field(repr=False)

    @property
    def result_chars(self) -> int:
        return len(self.result)


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    iterations: int = 0
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def run_agent(
    question: str,
    repo: Path,
    *,
    model: str = MODEL,
    tools: list[dict[str, Any]] | None = None,
    max_iterations: int = MAX_ITERATIONS,
    client: anthropic.Anthropic | None = None,
    on_tool_call: Callable[[ToolCall], None] | None = None,
) -> AgentResult:
    """Ask Claude a question about `repo`, executing its tool calls until it finishes."""
    client = client or anthropic.Anthropic()
    tools = TOOL_SCHEMAS if tools is None else tools
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    result = AgentResult(answer="")

    for iteration in range(1, max_iterations + 1):
        result.iterations = iteration
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        result.stop_reason = response.stop_reason
        usage = getattr(response, "usage", None)
        if usage is not None:
            result.input_tokens += usage.input_tokens
            result.output_tokens += usage.output_tokens

        # Always keep the full assistant turn (text + tool_use blocks) in history.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            tool_results = _execute_tool_calls(response.content, repo, result, on_tool_call)
            # All results for this turn go back in ONE user message.
            messages.append({"role": "user", "content": tool_results})
            continue

        # end_turn, max_tokens, refusal, etc. -> we're done.
        result.answer = _final_text(response) or f"(no answer; stop_reason={response.stop_reason})"
        return result

    result.answer = f"(stopped after {max_iterations} iterations without a final answer)"
    return result


def _execute_tool_calls(
    content: list[Any],
    repo: Path,
    result: AgentResult,
    on_tool_call: Callable[[ToolCall], None] | None,
) -> list[dict[str, Any]]:
    """Run every tool_use block in the response and build matching tool_result blocks."""
    tool_results: list[dict[str, Any]] = []
    for block in content:
        if block.type != "tool_use":
            continue
        output = run_tool(repo, block.name, dict(block.input))
        call = ToolCall(name=block.name, args=dict(block.input), result=output)
        result.tool_calls.append(call)
        if on_tool_call:
            on_tool_call(call)
        tool_results.append(
            {
                "type": "tool_result",
                "tool_use_id": block.id,  # must match the tool_use block
                "content": output,
                "is_error": output.startswith("Error"),
            }
        )
    return tool_results


def _final_text(response: anthropic.types.Message) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
