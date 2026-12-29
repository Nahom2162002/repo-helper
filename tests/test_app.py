"""Tests for the Flask web app (fake GitHub, fake Claude, in-memory quotas)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import app as webapp
from github_repo import FetchedRepo, RepoError, RepoRef
from ratelimit import LimiterUnavailable, MemoryLimiter

SHA = "a" * 40


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = iter(responses)
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        return next(self._responses)


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        events.append((event, data))
    return events


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    (tmp_path / "auth.py").write_text("def login():\n    return check_password()\n")
    repo = FetchedRepo(RepoRef("psf", "requests"), SHA, tmp_path, 1)
    monkeypatch.setattr(webapp, "fetch_repo", lambda ref: repo)
    monkeypatch.setattr(webapp, "_limiter", MemoryLimiter())
    monkeypatch.setattr(webapp, "_client", FakeClient([
        SimpleNamespace(stop_reason="tool_use", content=[
            SimpleNamespace(type="tool_use", id="t1", name="read_file", input={"path": "auth.py"}),
        ]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="See `auth.py:1`.")]),
    ]))
    monkeypatch.delenv("PER_IP_DAILY_LIMIT", raising=False)
    monkeypatch.delenv("GLOBAL_DAILY_LIMIT", raising=False)
    return webapp.app.test_client()


def ask(client: Any, repo: str = "psf/requests", question: str = "Where is login?") -> Any:
    return client.post("/api/ask", json={"repo": repo, "question": question})


def test_index_page(client: Any) -> None:
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Ask any GitHub repo" in html and "psf/requests" in html


def test_health(client: Any) -> None:
    assert client.get("/api/health").get_json() == {"ok": True}


def test_ask_streams_status_tools_and_answer(client: Any) -> None:
    res = ask(client)
    assert res.status_code == 200 and res.mimetype == "text/event-stream"
    events = parse_sse(res.get_data(as_text=True))
    kinds = [e for e, _ in events]
    assert kinds == ["status", "status", "tool", "answer"]
    assert events[0][1]["remaining"] == webapp.PER_IP_DAILY_LIMIT - 1
    assert events[1][1] == {"stage": "ready", "repo": "psf/requests", "sha": SHA, "files": 1}
    assert events[2][1] == {"name": "read_file", "args": {"path": "auth.py"}, "chars": events[2][1]["chars"], "is_error": False}
    answer = events[3][1]
    assert answer["text"] == "See `auth.py:1`." and answer["tool_calls"] == 1 and answer["api_calls"] == 2


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"repo": "psf/requests", "question": ""}, "Type a question"),
        ({"repo": "psf/requests", "question": "x" * 501}, "under 500"),
        ({"repo": "not a repo", "question": "hi"}, "public GitHub repo"),
        ({}, "Type a question"),
    ],
)
def test_ask_validation(client: Any, body: dict[str, str], message: str) -> None:
    res = client.post("/api/ask", json=body)
    assert res.status_code == 400 and message in res.get_json()["error"]


def test_invalid_requests_do_not_use_quota(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_IP_DAILY_LIMIT", "1")
    assert ask(client, repo="bad").status_code == 400
    assert ask(client).status_code == 200  # the one allowed question is still available


def test_rate_limited(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_IP_DAILY_LIMIT", "1")
    assert ask(client).status_code == 200
    res = ask(client)
    assert res.status_code == 429 and "Come back tomorrow" in res.get_json()["error"]


def test_limiter_down_fails_closed(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class Down:
        def hit(self, key: str, ttl_seconds: int) -> int:
            raise LimiterUnavailable("no redis")

    monkeypatch.setattr(webapp, "_limiter", Down())
    assert ask(client).status_code == 503


def test_repo_error_is_streamed(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(ref: RepoRef) -> FetchedRepo:
        raise RepoError("Couldn't find psf/requests.")

    monkeypatch.setattr(webapp, "fetch_repo", missing)
    events = parse_sse(ask(client).get_data(as_text=True))
    assert events[-1] == ("error", {"message": "Couldn't find psf/requests."})


def test_agent_failure_is_streamed_without_details(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        messages = SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("secret detail")))

    monkeypatch.setattr(webapp, "_client", Broken())
    kind, data = parse_sse(ask(client).get_data(as_text=True))[-1]
    assert kind == "error" and "secret detail" not in data["message"]


def test_client_ip_trusts_forwarded_header_only_on_vercel(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_IP_DAILY_LIMIT", "1")
    spoof = {"x-forwarded-for": "9.9.9.9"}
    monkeypatch.delenv("VERCEL", raising=False)
    assert client.post("/api/ask", json={"repo": "psf/requests", "question": "q"}, headers=spoof).status_code == 200
    # Locally the header is ignored, so a "different" forwarded IP is still the same visitor.
    res = client.post("/api/ask", json={"repo": "psf/requests", "question": "q"}, headers={"x-forwarded-for": "8.8.8.8"})
    assert res.status_code == 429


def test_web_dependencies_match_pyproject() -> None:
    """Vercel may install from either file, so they must list the same packages."""
    root = Path(webapp.__file__).parent
    reqs = [
        line.split("#")[0].strip()
        for line in (root / "requirements.txt").read_text().splitlines()
        if line.split("#")[0].strip()
    ]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    assert reqs == project
