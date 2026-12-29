"""Web app: ask repo-helper about any public GitHub repo (deployed on Vercel).

    flask --app app run          # local: http://127.0.0.1:5000

POST /api/ask streams server-sent events while the agent works:
  status  -> downloading / ready (commit SHA, file count, questions left today)
  tool    -> one per tool call (name, args, output size, error flag)
  answer  -> the final answer and run stats
  error   -> a message for the visitor
The agent is the same hand-written loop the CLI uses, with the Stage 1 tools:
semantic search needs a prebuilt index, which doesn't fit a per-request web demo.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import anthropic
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from agent import AgentResult, ToolCall, run_agent
from config import MAX_QUESTION_CHARS, MODEL, PER_IP_DAILY_LIMIT, WEB_MAX_ITERATIONS
from github_repo import FetchedRepo, RepoError, RepoRef, fetch_repo, parse_repo
from main import load_env
from ratelimit import Limiter, LimiterUnavailable, check_quota, limiter_from_env
from tools import BASE_TOOL_SCHEMAS

load_env()
log = logging.getLogger("repo-helper.web")
logging.basicConfig(level=logging.INFO, stream=sys.stderr)

app = Flask(__name__)

EXAMPLES = [
    {"repo": "psf/requests",
     "question": "How does requests avoid leaking my credentials when a redirect goes to a different host?"},
    {"repo": "pallets/flask",
     "question": "How does Flask decide which view function handles an incoming URL?"},
    {"repo": "pypa/pip",
     "question": "How does pip decide whether a wheel is compatible with my Python version and OS?"},
]

HEARTBEAT_SECONDS = 10  # keeps the stream alive through proxies while the model thinks

_client: anthropic.Anthropic | None = None
_limiter: Limiter | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def get_limiter() -> Limiter:
    global _limiter
    if _limiter is None:
        _limiter = limiter_from_env()
    return _limiter


def client_ip() -> str:
    # On Vercel, x-forwarded-for is set by the platform (not the visitor) to the client's IP.
    if os.environ.get("VERCEL"):
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index() -> str:
    limit = os.environ.get("PER_IP_DAILY_LIMIT", PER_IP_DAILY_LIMIT)
    return render_template("index.html", examples=EXAMPLES, daily_limit=limit, max_chars=MAX_QUESTION_CHARS)


@app.get("/api/health")
def health() -> Any:
    return jsonify(ok=True)


@app.post("/api/ask")
def ask() -> Any:
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify(error="Type a question about the repo."), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify(error=f"Keep questions under {MAX_QUESTION_CHARS} characters."), 400
    try:
        ref = parse_repo(str(data.get("repo", "")))
    except RepoError as e:
        return jsonify(error=str(e)), 400

    try:
        quota = check_quota(get_limiter(), client_ip())
    except LimiterUnavailable as e:
        log.error("rate limiter unavailable: %s", e)
        return jsonify(error="The demo is temporarily unavailable. Please try again later."), 503
    if not quota.allowed:
        return jsonify(error=quota.reason), 429

    return Response(
        stream_with_context(answer_events(ref, question, quota.remaining)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def tool_event(call: ToolCall) -> dict[str, Any]:
    args = {k: (v[:200] if isinstance(v, str) else v) for k, v in call.args.items()}
    return {"name": call.name, "args": args, "chars": call.result_chars, "is_error": call.is_error}


def answer_events(ref: RepoRef, question: str, remaining: int) -> Iterator[str]:
    started = time.perf_counter()
    yield sse("status", {"stage": "downloading", "repo": ref.slug, "remaining": remaining})
    try:
        repo = fetch_repo(ref)
    except RepoError as e:
        yield sse("error", {"message": str(e)})
        return
    except Exception:
        log.exception("fetch failed for %s", ref.slug)
        yield sse("error", {"message": "Couldn't download that repo. Please try again."})
        return
    yield sse("status", {"stage": "ready", "repo": ref.slug, "sha": repo.sha, "files": repo.files})

    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    threading.Thread(target=_run, args=(question, repo, events), daemon=True).start()

    while True:
        try:
            kind, payload = events.get(timeout=HEARTBEAT_SECONDS)
        except queue.Empty:
            yield ": keep-alive\n\n"  # SSE comment line; the browser ignores it
            continue
        if kind == "tool":
            yield sse("tool", payload)
        elif kind == "done":
            result: AgentResult = payload
            yield sse("answer", {
                "text": result.answer,
                "tool_calls": len(result.tool_calls),
                "api_calls": result.iterations,
                "seconds": round(time.perf_counter() - started, 1),
                "stop_reason": result.stop_reason,
            })
            return
        else:
            yield sse("error", {"message": payload})
            return


def _run(question: str, repo: FetchedRepo, events: queue.Queue[tuple[str, Any]]) -> None:
    """Run the agent in a worker thread, forwarding tool calls as they happen."""
    try:
        result = run_agent(
            question,
            repo.path,
            model=MODEL,
            tools=BASE_TOOL_SCHEMAS,
            max_iterations=WEB_MAX_ITERATIONS,
            client=get_client(),
            on_tool_call=lambda call: events.put(("tool", tool_event(call))),
        )
        events.put(("done", result))
    except anthropic.RateLimitError:
        events.put(("error", "The AI service is busy right now. Please try again in a minute."))
    except anthropic.APIError as e:
        log.error("anthropic error: %s", e)
        events.put(("error", "The AI service returned an error. Please try again."))
    except Exception:
        log.exception("agent run failed")
        events.put(("error", "Something went wrong while answering. Please try again."))


if __name__ == "__main__":
    app.run(debug=True)
