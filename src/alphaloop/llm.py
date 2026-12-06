"""llm.py — Nebius LLM client (OpenAI-compatible wire protocol).

Public surface
--------------
LLMClient          Real client backed by Nebius API.
FakeLLMClient      Deterministic in-memory client for tests.
LLMResponse        Typed return value from both clients.
TokenUsage         Accumulated token counts.

Usage
-----
    from alphaloop.llm import LLMClient, LLMResponse

    client = LLMClient(model="meta-llama/Meta-Llama-3.1-70B-Instruct")
    resp: LLMResponse = client.chat([
        {"role": "user", "content": "Name three hedge-fund strategies."},
    ])
    print(resp.content)
    print(client.usage)

The disk cache is a ``diskcache.Cache`` stored under ``~/.cache/alphaloop/llm``.
Override with the ``ALPHALOOP_LLM_CACHE_DIR`` environment variable or by
passing ``cache_dir=`` to the constructor.  Pass ``cache_dir=None`` to disable
caching entirely.

The real client reads ``NEBIUS_API_KEY`` from the environment.  Raise
``EnvironmentError`` immediately if the key is missing so the error is obvious
rather than surfacing at the first API call.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "alphaloop" / "llm"
_ENV_KEY = "NEBIUS_API_KEY"
_ENV_CACHE_DIR = "ALPHALOOP_LLM_CACHE_DIR"

# Retry parameters
_MAX_ATTEMPTS = 5
_INITIAL_WAIT_S = 1.0
_BACKOFF_FACTOR = 2.0
_JITTER_MAX_S = 0.5

# HTTP status codes that are worth retrying.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass
class TokenUsage:
    """Running totals of tokens consumed by this client instance."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __iadd__(self, other: "TokenUsage") -> "TokenUsage":
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        return self

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"TokenUsage(prompt={self.prompt_tokens}, "
            f"completion={self.completion_tokens}, "
            f"total={self.total_tokens})"
        )


@dataclass
class LLMResponse:
    """Return value from both real and fake clients."""

    content: str
    model: str
    usage: TokenUsage
    cached: bool = False
    finish_reason: str = "stop"


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def _cache_key(
    model: str,
    temperature: float,
    messages: list[dict[str, str]],
    seed: int | None,
) -> str:
    """SHA-256 hex digest of (model, temperature, messages, seed).

    The key is deterministic across processes because we sort nothing —
    message order matters and is preserved.
    """
    payload = json.dumps(
        {
            "model": model,
            "temperature": temperature,
            "messages": messages,
            "seed": seed,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _open_cache(cache_dir: Path | None) -> "Any | None":
    """Open a diskcache.Cache, creating the directory if needed.

    Returns ``None`` if ``diskcache`` is not installed or ``cache_dir`` is None.
    """
    if cache_dir is None:
        return None
    try:
        import diskcache  # type: ignore[import-untyped]

        cache_dir.mkdir(parents=True, exist_ok=True)
        return diskcache.Cache(str(cache_dir))
    except ImportError:
        logger.warning(
            "diskcache not installed; LLM responses will not be cached to disk. "
            "Install with: pip install diskcache"
        )
        return None


# ---------------------------------------------------------------------------
# Real client
# ---------------------------------------------------------------------------


class LLMClient:
    """OpenAI-compatible client targeting the Nebius API.

    Parameters
    ----------
    model:
        Model identifier, e.g. ``"meta-llama/Meta-Llama-3.1-70B-Instruct"``.
    temperature:
        Sampling temperature (0–2).  Defaults to 0 for reproducibility.
    seed:
        Optional integer seed forwarded to the API for deterministic sampling.
    max_tokens:
        Maximum completion tokens.  ``None`` uses the API default.
    cache_dir:
        Directory for the disk cache.  Defaults to
        ``$ALPHALOOP_LLM_CACHE_DIR`` or ``~/.cache/alphaloop/llm``.
        Pass ``None`` to disable caching.
    api_key:
        API key.  Defaults to the ``NEBIUS_API_KEY`` environment variable.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        cache_dir: Path | str | None = _DEFAULT_CACHE_DIR,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens

        # API key
        resolved_key = api_key or os.environ.get(_ENV_KEY)
        if not resolved_key:
            raise EnvironmentError(
                f"Nebius API key not found.  Set the {_ENV_KEY!r} environment "
                "variable or pass api_key= to LLMClient()."
            )
        self._api_key = resolved_key

        # Disk cache
        env_cache = os.environ.get(_ENV_CACHE_DIR)
        effective_cache_dir: Path | None
        if cache_dir is None:
            effective_cache_dir = None
        elif env_cache:
            effective_cache_dir = Path(env_cache)
        else:
            effective_cache_dir = Path(cache_dir)

        self._cache = _open_cache(effective_cache_dir)

        # Token usage (thread-safe accumulation)
        self._usage = TokenUsage()
        self._usage_lock = threading.Lock()

        # Lazy-initialised OpenAI client (import deferred so tests that use
        # FakeLLMClient do not need the openai package installed).
        self._oa: "Any | None" = None

    @property
    def usage(self) -> TokenUsage:
        """Snapshot of accumulated token counts."""
        with self._usage_lock:
            return TokenUsage(
                prompt_tokens=self._usage.prompt_tokens,
                completion_tokens=self._usage.completion_tokens,
            )

    def reset_usage(self) -> None:
        """Reset token counters to zero."""
        with self._usage_lock:
            self._usage = TokenUsage()

    # ── public API ───────────────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion request.

        Per-call ``temperature``, ``seed``, and ``max_tokens`` override the
        constructor defaults for this call only.
        """
        t = temperature if temperature is not None else self.temperature
        s = seed if seed is not None else self.seed
        mt = max_tokens if max_tokens is not None else self.max_tokens

        key = _cache_key(self.model, t, messages, s)
        cached_response = self._cache_get(key)
        if cached_response is not None:
            logger.debug("LLM cache hit: %s", key[:12])
            return cached_response

        response = self._call_with_retry(messages, temperature=t, seed=s, max_tokens=mt)

        # Accumulate usage even when the result came from the live API
        # (not from cache).  _single_call does NOT accumulate — it just
        # returns the usage so the caller can decide.
        with self._usage_lock:
            self._usage += response.usage

        self._cache_put(key, response)
        return response

    def complete(self, prompt: str, **kwargs: Any) -> str:
        """Convenience wrapper: single-turn user prompt → content string."""
        resp = self.chat([{"role": "user", "content": prompt}], **kwargs)
        return resp.content

    # ── internal ─────────────────────────────────────────────────────────

    def _get_oa_client(self) -> "Any":
        if self._oa is None:
            try:
                from openai import OpenAI  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ImportError(
                    "The 'openai' package is required for LLMClient.  "
                    "Install it with: pip install openai"
                ) from exc
            self._oa = OpenAI(api_key=self._api_key, base_url=_BASE_URL)
        return self._oa

    def _call_with_retry(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        seed: int | None,
        max_tokens: int | None,
    ) -> LLMResponse:
        """Call the API with exponential-backoff retry."""
        import random

        last_exc: Exception | None = None
        wait = _INITIAL_WAIT_S

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                return self._single_call(
                    messages, temperature=temperature, seed=seed, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                retryable = _is_retryable(exc)
                if not retryable or attempt == _MAX_ATTEMPTS:
                    logger.error(
                        "LLM call failed (attempt %d/%d, retryable=%s): %s",
                        attempt, _MAX_ATTEMPTS, retryable, exc,
                    )
                    raise
                jitter = random.uniform(0, _JITTER_MAX_S)  # noqa: S311
                sleep_for = wait + jitter
                logger.warning(
                    "LLM call failed (attempt %d/%d), retrying in %.2fs: %s",
                    attempt, _MAX_ATTEMPTS, sleep_for, exc,
                )
                time.sleep(sleep_for)
                wait = min(wait * _BACKOFF_FACTOR, 60.0)

        # Unreachable but satisfies type checker.
        assert last_exc is not None
        raise last_exc

    def _single_call(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        seed: int | None,
        max_tokens: int | None,
    ) -> LLMResponse:
        oa = self._get_oa_client()

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        result = oa.chat.completions.create(**kwargs)
        choice = result.choices[0]
        usage = result.usage

        call_usage = TokenUsage(
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )

        return LLMResponse(
            content=choice.message.content or "",
            model=result.model or self.model,
            usage=call_usage,
            cached=False,
            finish_reason=choice.finish_reason or "stop",
        )

    def _cache_get(self, key: str) -> LLMResponse | None:
        if self._cache is None:
            return None
        try:
            raw = self._cache.get(key)  # type: ignore[union-attr]
            if raw is None:
                return None
            resp = LLMResponse(**raw)
            resp.cached = True
            return resp
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache read error: %s", exc)
            return None

    def _cache_put(self, key: str, response: LLMResponse) -> None:
        if self._cache is None:
            return
        try:
            self._cache.set(  # type: ignore[union-attr]
                key,
                {
                    "content": response.content,
                    "model": response.model,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                    },
                    "cached": False,
                    "finish_reason": response.finish_reason,
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache write error: %s", exc)


def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors that are worth retrying."""
    # openai package raises specific exception types; we also check for
    # generic HTTP errors by inspecting the status code if present.
    exc_name = type(exc).__name__
    if exc_name in {"RateLimitError", "APITimeoutError", "APIConnectionError"}:
        return True
    if exc_name in {"InternalServerError", "APIStatusError"}:
        status = getattr(exc, "status_code", None)
        return status in _RETRYABLE_STATUS if status else True
    return False


# ---------------------------------------------------------------------------
# Fake client for tests
# ---------------------------------------------------------------------------


class FakeLLMClient:
    """Deterministic in-memory LLM client for unit and integration tests.

    Usage
    -----
        fake = FakeLLMClient(responses={"hello": "world"})
        resp = fake.chat([{"role": "user", "content": "hello"}])
        assert resp.content == "world"

    Lookup rules (applied in order):
    1. The last user message content is looked up in ``responses``.
    2. The full ``repr(messages)`` is looked up in ``responses``.
    3. ``default_response`` is returned if set.
    4. ``KeyError`` is raised.

    Every call is recorded in ``calls`` for assertion in tests.
    Token counts are simulated as ``len(content.split())``.
    """

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        default_response: str | None = None,
        model: str = "fake-model",
        raise_on: type[Exception] | None = None,
        raise_after: int = 0,
    ) -> None:
        """
        Parameters
        ----------
        responses:
            Mapping from lookup key → response content string.
        default_response:
            Fallback content when no key matches.
        model:
            Model name to embed in ``LLMResponse``.
        raise_on:
            If set, raise this exception type on every call (after
            ``raise_after`` successful calls).
        raise_after:
            Number of successful calls before ``raise_on`` takes effect.
        """
        self._responses: dict[str, str] = responses or {}
        self._default = default_response
        self.model = model
        self._raise_on = raise_on
        self._raise_after = raise_after
        self._call_count = 0

        self.calls: list[dict[str, Any]] = []
        self._usage = TokenUsage()

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self._usage.prompt_tokens,
            completion_tokens=self._usage.completion_tokens,
        )

    def reset_usage(self) -> None:
        self._usage = TokenUsage()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Return a canned response based on the last user message."""
        self.calls.append(
            {"messages": messages, "temperature": temperature, "seed": seed}
        )

        if self._raise_on is not None and self._call_count >= self._raise_after:
            raise self._raise_on("FakeLLMClient configured to raise")

        # Lookup
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            None,
        )
        content: str | None = None
        if last_user is not None:
            content = self._responses.get(last_user)
        if content is None:
            content = self._responses.get(repr(messages))
        if content is None:
            content = self._default
        if content is None:
            raise KeyError(
                f"FakeLLMClient: no response for messages={messages!r}. "
                "Add an entry to `responses` or set `default_response`."
            )

        self._call_count += 1
        prompt_toks = sum(len(m.get("content", "").split()) for m in messages)
        completion_toks = len(content.split())
        call_usage = TokenUsage(
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
        )
        self._usage += call_usage

        return LLMResponse(
            content=content,
            model=self.model,
            usage=call_usage,
            cached=False,
            finish_reason="stop",
        )

    def complete(self, prompt: str, **kwargs: Any) -> str:
        """Convenience wrapper matching LLMClient.complete."""
        return self.chat([{"role": "user", "content": prompt}], **kwargs).content
