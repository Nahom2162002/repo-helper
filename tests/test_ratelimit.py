"""Tests for the web app's daily quotas (no network)."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from typing import Any

import pytest

import ratelimit
from ratelimit import (
    LimiterUnavailable,
    MemoryLimiter,
    UpstashLimiter,
    check_quota,
    limiter_from_env,
    visitor_id,
)

DAY = datetime(2026, 12, 28, tzinfo=timezone.utc)


def test_memory_limiter_counts_and_expires() -> None:
    limiter = MemoryLimiter()
    assert [limiter.hit("k", 60) for _ in range(3)] == [1, 2, 3]
    assert limiter.hit("expired", -1) == 1 and limiter.hit("expired", -1) == 1


def test_per_visitor_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_IP_DAILY_LIMIT", "2")
    limiter = MemoryLimiter()
    results = [check_quota(limiter, "1.2.3.4", DAY) for _ in range(3)]
    assert [q.allowed for q in results] == [True, True, False]
    assert [q.remaining for q in results] == [1, 0, 0]
    assert "2 questions" in results[2].reason
    assert check_quota(limiter, "5.6.7.8", DAY).allowed  # other visitors unaffected


def test_global_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GLOBAL_DAILY_LIMIT", "2")
    limiter = MemoryLimiter()
    allowed = [check_quota(limiter, f"10.0.0.{i}", DAY).allowed for i in range(3)]
    assert allowed == [True, True, False]


def test_limits_reset_each_day(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_IP_DAILY_LIMIT", "1")
    limiter = MemoryLimiter()
    assert check_quota(limiter, "1.2.3.4", DAY).allowed
    assert not check_quota(limiter, "1.2.3.4", DAY).allowed
    assert check_quota(limiter, "1.2.3.4", datetime(2026, 12, 29, tzinfo=timezone.utc)).allowed


def test_visitor_id_hides_ip() -> None:
    vid = visitor_id("1.2.3.4")
    assert "1.2.3.4" not in vid and vid == visitor_id("1.2.3.4") and vid != visitor_id("1.2.3.5")


def test_bad_env_limit_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_IP_DAILY_LIMIT", "lots")
    assert check_quota(MemoryLimiter(), "1.2.3.4", DAY).remaining == ratelimit.PER_IP_DAILY_LIMIT - 1


# --- Upstash ----------------------------------------------------------------

class FakeUrlopen:
    def __init__(self, payload: Any) -> None:
        self.payload, self.requests = payload, []

    def __call__(self, request: Any, timeout: float) -> Any:
        self.requests.append(request)
        if isinstance(self.payload, Exception):
            raise self.payload
        body = io.BytesIO(json.dumps(self.payload).encode())
        body.__enter__ = lambda: body  # type: ignore[method-assign]
        body.__exit__ = lambda *a: None  # type: ignore[method-assign]
        return body


def test_upstash_sends_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeUrlopen([{"result": 3}, {"result": 1}])
    monkeypatch.setattr(ratelimit.urllib.request, "urlopen", fake)
    assert UpstashLimiter("https://x.upstash.io/", "tok").hit("rh:k", 100) == 3
    req = fake.requests[0]
    assert req.full_url == "https://x.upstash.io/pipeline"
    assert req.headers["Authorization"] == "Bearer tok"
    assert json.loads(req.data) == [["INCR", "rh:k"], ["EXPIRE", "rh:k", "100"]]


@pytest.mark.parametrize("payload", [[{"error": "WRONGPASS"}], {"oops": 1}, OSError("down")])
def test_upstash_failures_fail_closed(monkeypatch: pytest.MonkeyPatch, payload: Any) -> None:
    monkeypatch.setattr(ratelimit.urllib.request, "urlopen", FakeUrlopen(payload))
    with pytest.raises(LimiterUnavailable):
        UpstashLimiter("https://x.upstash.io", "tok").hit("k", 1)


def test_limiter_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("KV_REST_API_URL", "KV_REST_API_TOKEN", "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN", "VERCEL"):
        monkeypatch.delenv(var, raising=False)
    assert isinstance(limiter_from_env(), MemoryLimiter)

    monkeypatch.setenv("VERCEL", "1")
    with pytest.raises(LimiterUnavailable):  # production without Redis must not run unmetered
        limiter_from_env()

    monkeypatch.setenv("KV_REST_API_URL", "https://x.upstash.io")
    monkeypatch.setenv("KV_REST_API_TOKEN", "tok")
    assert isinstance(limiter_from_env(), UpstashLimiter)
