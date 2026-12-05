"""Tests for llm.py — covers FakeLLMClient exhaustively and
LLMClient internals (cache key, retry classification, cache I/O)
without hitting the real API.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from alphaloop.llm import (
    FakeLLMClient,
    LLMClient,
    LLMResponse,
    TokenUsage,
    _cache_key,
    _is_retryable,
)


# ---------------------------------------------------------------------------
# TokenUsage
# ---------------------------------------------------------------------------


def test_token_usage_total() -> None:
    u = TokenUsage(prompt_tokens=10, completion_tokens=5)
    assert u.total_tokens == 15


def test_token_usage_iadd() -> None:
    u = TokenUsage(prompt_tokens=10, completion_tokens=5)
    u += TokenUsage(prompt_tokens=3, completion_tokens=2)
    assert u.prompt_tokens == 13
    assert u.completion_tokens == 7


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def test_cache_key_deterministic() -> None:
    msgs = [{"role": "user", "content": "hello"}]
    k1 = _cache_key("gpt-4", 0.0, msgs, 42)
    k2 = _cache_key("gpt-4", 0.0, msgs, 42)
    assert k1 == k2


def test_cache_key_differs_on_model() -> None:
    msgs = [{"role": "user", "content": "hello"}]
    assert _cache_key("gpt-4", 0.0, msgs, None) != _cache_key("gpt-3", 0.0, msgs, None)


def test_cache_key_differs_on_temperature() -> None:
    msgs = [{"role": "user", "content": "hello"}]
    assert _cache_key("m", 0.0, msgs, None) != _cache_key("m", 0.5, msgs, None)


def test_cache_key_differs_on_messages() -> None:
    m1 = [{"role": "user", "content": "a"}]
    m2 = [{"role": "user", "content": "b"}]
    assert _cache_key("m", 0.0, m1, None) != _cache_key("m", 0.0, m2, None)


def test_cache_key_differs_on_seed() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    assert _cache_key("m", 0.0, msgs, 1) != _cache_key("m", 0.0, msgs, 2)


def test_cache_key_is_sha256_hex() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    k = _cache_key("m", 0.0, msgs, None)
    # Must be a 64-char hex string.
    assert len(k) == 64
    int(k, 16)  # raises ValueError if not valid hex


def test_cache_key_message_order_matters() -> None:
    m1 = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    m2 = [{"role": "user", "content": "b"}, {"role": "user", "content": "a"}]
    assert _cache_key("m", 0.0, m1, None) != _cache_key("m", 0.0, m2, None)


# ---------------------------------------------------------------------------
# _is_retryable
# ---------------------------------------------------------------------------


def test_is_retryable_rate_limit() -> None:
    exc = _make_exc("RateLimitError")
    assert _is_retryable(exc)


def test_is_retryable_timeout() -> None:
    exc = _make_exc("APITimeoutError")
    assert _is_retryable(exc)


def test_is_retryable_connection() -> None:
    exc = _make_exc("APIConnectionError")
    assert _is_retryable(exc)


def test_is_retryable_internal_server_error() -> None:
    exc = _make_exc("InternalServerError")
    assert _is_retryable(exc)


def test_not_retryable_value_error() -> None:
    assert not _is_retryable(ValueError("bad input"))


def test_not_retryable_key_error() -> None:
    assert not _is_retryable(KeyError("missing"))


def _make_exc(name: str, status_code: int | None = None) -> Exception:
    """Return a minimal exception whose class name matches `name`."""
    cls = type(name, (Exception,), {})
    exc = cls("mock error")
    if status_code is not None:
        exc.status_code = status_code  # type: ignore[attr-defined]
    return exc


# ---------------------------------------------------------------------------
# LLMClient — constructor guards
# ---------------------------------------------------------------------------


def test_llm_client_raises_without_api_key() -> None:
    with patch.dict(os.environ, {}, clear=True):
        # Ensure NEBIUS_API_KEY is absent.
        os.environ.pop("NEBIUS_API_KEY", None)
        with pytest.raises(EnvironmentError, match="NEBIUS_API_KEY"):
            LLMClient(model="x", cache_dir=None)


def test_llm_client_accepts_explicit_api_key() -> None:
    # Should not raise even with no env var.
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("NEBIUS_API_KEY", None)
        client = LLMClient(model="x", api_key="fake-key-123", cache_dir=None)
        assert client.model == "x"


# ---------------------------------------------------------------------------
# LLMClient — disk cache (no API call)
# ---------------------------------------------------------------------------


def test_llm_client_cache_hit_returns_cached_flag() -> None:
    """Cache write then read returns cached=True without calling the API."""
    pytest.importorskip("diskcache")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        client = LLMClient(model="x", api_key="fake", cache_dir=tmpdir)
        msgs = [{"role": "user", "content": "hi"}]
        key = _cache_key("x", 0.0, msgs, None)

        # Manually seed the cache.
        fake_payload = {
            "content": "cached reply",
            "model": "x",
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            "cached": False,
            "finish_reason": "stop",
        }
        client._cache.set(key, fake_payload)

        resp = client.chat(msgs)
        # Close before TemporaryDirectory cleanup to avoid Windows file-lock.
        client._cache.close()

    assert resp.cached is True
    assert resp.content == "cached reply"


def test_llm_client_cache_miss_calls_api() -> None:
    """On cache miss the real _single_call is invoked."""
    pytest.importorskip("diskcache")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        client = LLMClient(model="x", api_key="fake", cache_dir=tmpdir)
        msgs = [{"role": "user", "content": "miss"}]

        fake_response = LLMResponse(
            content="live reply",
            model="x",
            usage=TokenUsage(prompt_tokens=4, completion_tokens=2),
        )
        with patch.object(client, "_single_call", return_value=fake_response) as mock_call:
            resp = client.chat(msgs)

        client._cache.close()

    mock_call.assert_called_once()
    assert resp.content == "live reply"
    assert resp.cached is False


def test_llm_client_cache_disabled() -> None:
    """With cache_dir=None every call hits _single_call."""
    client = LLMClient(model="x", api_key="fake", cache_dir=None)
    assert client._cache is None

    fake_response = LLMResponse(
        content="uncached",
        model="x",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
    )
    with patch.object(client, "_single_call", return_value=fake_response):
        r1 = client.chat([{"role": "user", "content": "hi"}])
        r2 = client.chat([{"role": "user", "content": "hi"}])

    assert r1.content == r2.content == "uncached"


# ---------------------------------------------------------------------------
# LLMClient — token usage accumulation
# ---------------------------------------------------------------------------


def test_token_usage_accumulates() -> None:
    client = LLMClient(model="x", api_key="fake", cache_dir=None)

    def fake_call(*a: object, **kw: object) -> LLMResponse:
        return LLMResponse(
            content="ok",
            model="x",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
        )

    with patch.object(client, "_single_call", side_effect=fake_call):
        client.chat([{"role": "user", "content": "a"}])
        client.chat([{"role": "user", "content": "b"}])

    u = client.usage
    assert u.prompt_tokens == 20
    assert u.completion_tokens == 10


def test_token_usage_reset() -> None:
    client = LLMClient(model="x", api_key="fake", cache_dir=None)

    def fake_call(*a: object, **kw: object) -> LLMResponse:
        return LLMResponse(
            content="ok", model="x", usage=TokenUsage(prompt_tokens=5, completion_tokens=2)
        )

    with patch.object(client, "_single_call", side_effect=fake_call):
        client.chat([{"role": "user", "content": "a"}])

    client.reset_usage()
    assert client.usage.total_tokens == 0


# ---------------------------------------------------------------------------
# LLMClient — retry logic
# ---------------------------------------------------------------------------


def test_retry_on_rate_limit() -> None:
    """Should retry up to _MAX_ATTEMPTS on RateLimitError, then re-raise."""
    from alphaloop.llm import _MAX_ATTEMPTS

    client = LLMClient(model="x", api_key="fake", cache_dir=None)

    RateLimitError = type("RateLimitError", (Exception,), {})
    call_count = 0

    def always_fail(*a: object, **kw: object) -> LLMResponse:
        nonlocal call_count
        call_count += 1
        raise RateLimitError("rate limit")

    with patch.object(client, "_single_call", side_effect=always_fail):
        with patch("alphaloop.llm.time.sleep"):  # don't actually wait
            with pytest.raises(RateLimitError):
                client.chat([{"role": "user", "content": "hi"}])

    assert call_count == _MAX_ATTEMPTS


def test_no_retry_on_non_retryable() -> None:
    """Non-retryable errors (ValueError) should fail immediately."""
    client = LLMClient(model="x", api_key="fake", cache_dir=None)
    call_count = 0

    def fail_once(*a: object, **kw: object) -> LLMResponse:
        nonlocal call_count
        call_count += 1
        raise ValueError("bad input")

    with patch.object(client, "_single_call", side_effect=fail_once):
        with pytest.raises(ValueError):
            client.chat([{"role": "user", "content": "hi"}])

    assert call_count == 1


def test_retry_succeeds_on_third_attempt() -> None:
    client = LLMClient(model="x", api_key="fake", cache_dir=None)
    attempts = 0
    good = LLMResponse(
        content="ok", model="x", usage=TokenUsage(prompt_tokens=1, completion_tokens=1)
    )
    RateLimitError = type("RateLimitError", (Exception,), {})

    def flaky(*a: object, **kw: object) -> LLMResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RateLimitError("transient")
        return good

    with patch.object(client, "_single_call", side_effect=flaky):
        with patch("alphaloop.llm.time.sleep"):
            resp = client.chat([{"role": "user", "content": "hi"}])

    assert resp.content == "ok"
    assert attempts == 3


# ---------------------------------------------------------------------------
# FakeLLMClient
# ---------------------------------------------------------------------------


def test_fake_returns_canned_response() -> None:
    fake = FakeLLMClient(responses={"hello": "world"})
    resp = fake.chat([{"role": "user", "content": "hello"}])
    assert resp.content == "world"
    assert resp.finish_reason == "stop"
    assert resp.cached is False


def test_fake_complete_convenience() -> None:
    fake = FakeLLMClient(responses={"ping": "pong"})
    assert fake.complete("ping") == "pong"


def test_fake_default_response() -> None:
    fake = FakeLLMClient(default_response="fallback")
    resp = fake.chat([{"role": "user", "content": "unknown prompt"}])
    assert resp.content == "fallback"


def test_fake_raises_on_missing_key() -> None:
    fake = FakeLLMClient(responses={"known": "answer"})
    with pytest.raises(KeyError, match="FakeLLMClient"):
        fake.chat([{"role": "user", "content": "unknown"}])


def test_fake_records_calls() -> None:
    fake = FakeLLMClient(responses={"a": "b", "c": "d"})
    fake.chat([{"role": "user", "content": "a"}])
    fake.chat([{"role": "user", "content": "c"}])
    assert len(fake.calls) == 2
    assert fake.calls[0]["messages"][0]["content"] == "a"
    assert fake.calls[1]["messages"][0]["content"] == "c"


def test_fake_token_usage() -> None:
    fake = FakeLLMClient(responses={"hello world": "one two three"})
    fake.chat([{"role": "user", "content": "hello world"}])
    # prompt: 2 words, completion: 3 words
    assert fake.usage.prompt_tokens == 2
    assert fake.usage.completion_tokens == 3
    assert fake.usage.total_tokens == 5


def test_fake_usage_accumulates_across_calls() -> None:
    fake = FakeLLMClient(responses={"a b": "c d e", "x": "y"})
    fake.complete("a b")   # prompt=2, completion=3
    fake.complete("x")     # prompt=1, completion=1
    assert fake.usage.prompt_tokens == 3
    assert fake.usage.completion_tokens == 4


def test_fake_reset_usage() -> None:
    fake = FakeLLMClient(responses={"hi": "there"})
    fake.complete("hi")
    fake.reset_usage()
    assert fake.usage.total_tokens == 0


def test_fake_raises_after_n_calls() -> None:
    fake = FakeLLMClient(
        default_response="ok",
        raise_on=RuntimeError,
        raise_after=2,
    )
    fake.complete("a")
    fake.complete("b")
    with pytest.raises(RuntimeError, match="configured to raise"):
        fake.complete("c")


def test_fake_lookup_by_messages_repr() -> None:
    msgs = [{"role": "system", "content": "be helpful"}, {"role": "user", "content": "hi"}]
    fake = FakeLLMClient(responses={repr(msgs): "repr-matched"})
    resp = fake.chat(msgs)
    assert resp.content == "repr-matched"


def test_fake_model_name_in_response() -> None:
    fake = FakeLLMClient(responses={"q": "a"}, model="test-llm-7b")
    resp = fake.complete("q")
    assert fake.model == "test-llm-7b"


def test_fake_temperature_forwarded_to_calls() -> None:
    fake = FakeLLMClient(responses={"hi": "hello"})
    fake.chat([{"role": "user", "content": "hi"}], temperature=0.7, seed=99)
    assert fake.calls[-1]["temperature"] == 0.7
    assert fake.calls[-1]["seed"] == 99
