"""test_factor_hardening.py — failing-first tests for items 4 and 5.

Item 4: SandboxRunner hardening
  - Scrub child environment (no NEBIUS_API_KEY leak)
  - Run in empty temp cwd (no data-dir access via relative path)
  - Block file reads: open(), pd.read_csv(), np.load() inside the worker
  - Escape tests: subprocess.run, ctypes, __import__ bypass via importlib

Item 5: LookaheadGuard hardening
  - 3–5 random cut points (seeded), not just one
  - Distinguish "needs more rows" (too short for window) from true lookahead
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import pytest

from alphaloop.factor import Factor, FactorResult, LookaheadGuard, SandboxRunner


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    close = 50.0 + np.cumsum(rng.standard_normal(n))
    return pd.DataFrame({"close": close, "volume": rng.integers(1_000, 9_000, n).astype(float)}, index=idx)


# =============================================================================
# ITEM 4 — SandboxRunner hardening
# =============================================================================

# --- 4a: child must NOT inherit NEBIUS_API_KEY from parent env ---------------

def test_sandbox_no_api_key_in_child_env() -> None:
    """Sandbox child must not see NEBIUS_API_KEY even if set in parent.

    We verify by writing a factor whose calc() tries to retrieve the key
    via os.environ, which is accessible through the already-imported os
    module in sys.modules inside the child (os was imported during spawn
    setup, so we access it without a fresh import statement).
    """
    os.environ["NEBIUS_API_KEY"] = "secret-key-should-not-leak"
    src = """
def calc(data):
    import pandas as pd
    import sys
    # os is already in sys.modules from the spawn bootstrap; access it
    # without triggering our import allowlist.
    _os = sys.modules.get("os")
    if _os is not None:
        key = _os.environ.get("NEBIUS_API_KEY", "NOT_FOUND")
        if key != "NOT_FOUND":
            raise RuntimeError(f"API key leaked: {key[:6]}...")
    return pd.DataFrame({"signal": data["close"]})
"""
    f = Factor(name="env_check", window_length=1, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(10))
    assert r.ok, f"API key leaked into sandbox: {r.error}"


# --- 4b: worker cwd must be a fresh empty temp dir, not the project root -----

def test_sandbox_cwd_is_empty_tempdir() -> None:
    """The sandbox cwd must not give access to project files via relative path."""
    src = """
def calc(data):
    import pandas as pd
    import sys
    # Access os via sys.modules (already loaded during spawn bootstrap).
    _os = sys.modules.get("os")
    has_proj = False
    if _os is not None:
        has_proj = _os.path.exists("pyproject.toml")
    return pd.DataFrame({"has_proj": [1.0 if has_proj else 0.0]}, index=data.index)
"""
    f = Factor(name="cwd_check", window_length=1, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(5))
    assert r.ok, r.error
    assert r.signals is not None
    assert (r.signals["has_proj"] == 0.0).all(), \
        "sandbox cwd exposes project files via relative path"


# --- 4c: open() inside worker must be blocked --------------------------------

def test_sandbox_blocks_open_builtin() -> None:
    """Direct open() inside the sandbox must be blocked."""
    src = """
def calc(data):
    import pandas as pd
    with open("/etc/passwd", "r") as f:
        content = f.read()
    return pd.DataFrame({"signal": data["close"]})
"""
    f = Factor(name="open_escape", window_length=1, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(10))
    assert not r.ok, "open() inside sandbox should have been blocked"
    assert r.error_kind in ("import", "runtime"), f"unexpected error_kind: {r.error_kind}"


# --- 4d: pd.read_csv() inside worker must be blocked -------------------------

def test_sandbox_blocks_pd_read_csv() -> None:
    """pd.read_csv() used to read arbitrary files must be blocked."""
    src = """
def calc(data):
    import pandas as pd
    df = pd.read_csv("/etc/passwd")
    return pd.DataFrame({"signal": data["close"]})
"""
    f = Factor(name="pd_read_escape", window_length=1, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(10))
    assert not r.ok, "pd.read_csv() inside sandbox should have been blocked"


# --- 4e: importlib bypass must be blocked ------------------------------------

def test_sandbox_blocks_importlib_bypass() -> None:
    """importlib.import_module('os') must not bypass the allowlist."""
    src = """
def calc(data):
    import importlib
    os_mod = importlib.import_module("os")
    return os_mod.getcwd()
"""
    f = Factor(name="importlib_bypass", window_length=1, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(10))
    assert not r.ok, "importlib bypass should be blocked"


# --- 4f: subprocess execution must be blocked --------------------------------

def test_sandbox_blocks_subprocess() -> None:
    src = "import subprocess\ndef calc(data): return subprocess.run(['ls'])"
    f = Factor(name="subprocess_escape", window_length=1, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(10))
    assert not r.ok
    assert r.error_kind == "import"


# =============================================================================
# ITEM 5 — LookaheadGuard: multiple cut points, error disambiguation
# =============================================================================

# --- 5a: guard uses multiple cut points (seeded) -----------------------------

def test_lookahead_guard_uses_multiple_cuts() -> None:
    """LookaheadGuard should run the factor on 3–5 different cut points.

    We verify this by counting how many subprocess calls SandboxRunner makes.
    A clean factor should trigger n_cuts + 1 calls (1 full + n_cuts truncated).
    """
    src = """
def calc(data):
    import pandas as pd
    return pd.DataFrame({"signal": data["close"].diff()})
"""
    f = Factor(name="diff", window_length=5, inputs=["close"], source=src)
    data = _make_ohlcv(60)

    call_count = 0
    original_run = SandboxRunner.run

    def counting_run(self, factor, data_arg, **kw):  # type: ignore[override]
        nonlocal call_count
        call_count += 1
        return original_run(self, factor, data_arg, **kw)

    runner = SandboxRunner()
    runner.run = counting_run.__get__(runner, SandboxRunner)  # type: ignore[attr-defined]

    r = LookaheadGuard().check(f, data, runner=runner)
    assert r.ok, r.error
    # Should be: 1 full run + between 3 and 5 truncated runs
    assert 4 <= call_count <= 6, \
        f"expected 4–6 sandbox calls (1 full + 3–5 cuts), got {call_count}"


# --- 5b: lookahead factor caught across multiple cuts -----------------------

def test_lookahead_caught_at_multiple_cuts() -> None:
    """A future-peeking factor should be caught regardless of which cut is used."""
    src = """
def calc(data):
    import pandas as pd
    # Uses last value — always a lookahead.
    s = pd.Series(data["close"].iloc[-1], index=data.index)
    return pd.DataFrame({"signal": s})
"""
    f = Factor(name="peek", window_length=5, inputs=["close"], source=src)
    r = LookaheadGuard().check(f, _make_ohlcv(40))
    assert not r.ok
    assert r.error_kind == "lookahead"


# --- 5c: "needs more rows" error must be distinct from real lookahead --------

def test_lookahead_needs_more_rows_distinct_error() -> None:
    """When a factor needs more rows than available in a truncated run,
    that is 'insufficient_data', not 'lookahead'."""
    # Factor requires at least 50 bars of rolling context.
    src = """
def calc(data):
    import pandas as pd
    if len(data) < 50:
        raise ValueError("needs at least 50 rows")
    return pd.DataFrame({"signal": data["close"].rolling(50).mean()})
"""
    f = Factor(name="needs_rows", window_length=5, inputs=["close"], source=src)
    # 55 rows total → truncated run has 50 rows → may hit the ValueError
    r = LookaheadGuard().check(f, _make_ohlcv(55))
    # Must NOT classify this as lookahead — it needs more data.
    if not r.ok:
        assert r.error_kind == "insufficient_data", \
            f"expected 'insufficient_data', got '{r.error_kind}': {r.error}"


# --- 5d: cut points are deterministic with seed=0 ---------------------------

def test_lookahead_cuts_are_seeded() -> None:
    """Running LookaheadGuard twice with same data must use same cut points."""
    src = """
def calc(data):
    import pandas as pd
    return pd.DataFrame({"signal": data["close"].diff()})
"""
    f = Factor(name="diff2", window_length=5, inputs=["close"], source=src)
    data = _make_ohlcv(60)

    sizes_a: list[int] = []
    sizes_b: list[int] = []
    original_run = SandboxRunner.run

    def capture_a(self, factor, data_arg, **kw):  # type: ignore[override]
        sizes_a.append(len(data_arg))
        return original_run(self, factor, data_arg, **kw)

    def capture_b(self, factor, data_arg, **kw):  # type: ignore[override]
        sizes_b.append(len(data_arg))
        return original_run(self, factor, data_arg, **kw)

    runner_a = SandboxRunner()
    runner_a.run = capture_a.__get__(runner_a, SandboxRunner)  # type: ignore[attr-defined]
    LookaheadGuard().check(f, data, runner=runner_a)

    runner_b = SandboxRunner()
    runner_b.run = capture_b.__get__(runner_b, SandboxRunner)  # type: ignore[attr-defined]
    LookaheadGuard().check(f, data, runner=runner_b)

    assert sizes_a == sizes_b, \
        f"cut points not deterministic: {sizes_a} != {sizes_b}"


# --- 5e: NaN-flood factor still passes all cut points -----------------------

def test_lookahead_nan_flood_passes_all_cuts() -> None:
    src = """
def calc(data):
    import pandas as pd, numpy as np
    return pd.DataFrame({"signal": np.nan}, index=data.index)
"""
    f = Factor(name="nan_all_cuts", window_length=5, inputs=["close"], source=src)
    r = LookaheadGuard().check(f, _make_ohlcv(40))
    assert r.ok, r.error
