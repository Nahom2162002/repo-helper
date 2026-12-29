"""A hand-built tool-use loop on top of the Anthropic Messages API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import anthropic

from config import MAX_ITERATIONS, MAX_TOKENS, MODEL
from tools import TOOL_SCHEMAS, ToolError, run_tool

SYSTEM_PROMPT = """You are repo-helper, an assistant that answers questions about a local codebase.
Use the tools to look at the actual code before answering; do not guess about code you have not read.
Prefer search_code to locate things, then read_file to confirm. read_file numbers every line and
says which lines it showed; for long files, read the range around the line numbers that search
results gave you instead of the whole file. When you answer, cite file paths with line numbers
(e.g. src/app.py:42). If the code doesn't answer the question, say so."""

# Experiment (see README, "Semantic-first experiment"): same prompt plus explicit guidance on
# when to reach for semantic_search. Used by eval.py's "semantic-first" config.
SEMANTIC_FIRST_PROMPT = SYSTEM_PROMPT + """

When a question describes behaviour rather than naming an exact function, class or string,
start with semantic_search to find where that behaviour lives, then read_file around the line
ranges it returns. Use search_code when you already know an exact identifier or string."""


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: str = field(repr=False)
    is_error: bool = False

    @property
    def result_chars(self) -> int:
        return len(self.result)


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    iterations: int = 0
    stop_reason: str | None = None
    # Token usage summed over every API call. input_tokens counts only uncached input;
    # cached input is split into cache writes and (much cheaper) cache reads.
    input_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0

    def add_usage(self, usage: Any) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cache_creation_tokens += getattr(usage, "cache_creation_input_tokens", None) or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", None) or 0


def run_agent(
    question: str,
    repo: Path,
    *,
    model: str = MODEL,
    tools: list[dict[str, Any]] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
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
            system=system_prompt,
            tools=tools,
            messages=messages,
            # Automatic prompt caching: the API caches everything up to the last block, so
            # the next iteration (same prefix + new tool results) re-reads the history from
            # cache at a fraction of the normal input price instead of reprocessing it.
            cache_control={"type": "ephemeral"},
        )
        result.stop_reason = response.stop_reason
        if getattr(response, "usage", None) is not None:
            result.add_usage(response.usage)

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
        is_error = isinstance(output, ToolError)
        call = ToolCall(name=block.name, args=dict(block.input), result=str(output), is_error=is_error)
        result.tool_calls.append(call)
        if on_tool_call:
            on_tool_call(call)
        tool_results.append(
            {
                "type": "tool_result",
                "tool_use_id": block.id,  # must match the tool_use block
                "content": str(output),
                "is_error": is_error,
            }
        )
    return tool_results


def _final_text(response: anthropic.types.Message) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
