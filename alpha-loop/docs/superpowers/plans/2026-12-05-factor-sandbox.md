# Factor Sandbox Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `src/alphaloop/factor.py` with a `Factor` dataclass whose `calc()` runs LLM-written code in a sandboxed subprocess (timeout, memory cap, no network, import allowlist), returns structured results, and enforces a lookahead guard; cover with 10 tests.

**Architecture:** A `Factor` dataclass holds metadata and a user-supplied Python source string. `SandboxRunner` serialises the input DataFrame via pickle, spawns a child process that (a) blocks network access via socket monkey-patching, (b) restricts imports to `numpy`/`pandas`/`scipy` via a custom `__import__` override, (c) caps memory via `resource.setrlimit` on POSIX or a watchdog thread on Windows, and (d) `exec`-s the user code and calls `calc(data)`. All results flow back through a `multiprocessing.Queue` as a `FactorResult` dataclass; the parent enforces the wall-clock timeout. `LookaheadGuard` re-runs the factor on `data[:-window_length]` and asserts that signals on the overlap are identical.

**Tech Stack:** Python 3.11, `pandas`, `numpy`, `multiprocessing`, `resource` (POSIX) / `threading` watchdog (Windows), `pytest`.

**Spec:** `docs/superpowers/specs/` (inline in this plan)

## Global Constraints

- Python ≥ 3.11
- No third-party deps beyond `numpy`, `pandas`, `scipy` (already in allowlist)
- `factor.py` must never raise — all errors returned as `FactorResult(ok=False, error=...)`
- Import allowlist: `numpy`, `pandas`, `scipy` (and their sub-modules), plus Python builtins
- Timeout default: 10 seconds
- Memory cap default: 512 MB (POSIX) / best-effort watchdog (Windows)
- Lookahead cut: last `window_length` rows are the "future"; signals on rows `0..(n-window_length)` must be identical between full-data and truncated runs

## Review Focus

- Pickle round-trip fidelity: a DataFrame with a DatetimeIndex, NaTs, or categoricals must survive serialisation unchanged.
- Zombie processes: a child that hangs in C extension code (e.g. `numpy.linalg` deadlock) must be killed, not just `.join()`-ed.
- Import allowlist bypass: `__import__('os')` inside `eval`, `importlib.import_module`, or `__builtins__` manipulation must all be blocked.
- Lookahead with window_length ≥ len(data): guard must return a clear error rather than comparing empty frames.
- NaN-flood factor: a calc that returns all-NaN is valid output (not an error) but must still pass the lookahead check.

---

## File Map

| File | Role |
|------|------|
| `src/alphaloop/factor.py` | `Factor`, `FactorResult`, `SandboxRunner`, `LookaheadGuard` |
| `src/alphaloop/_sandbox_worker.py` | child-process entry point (imported by worker, not by the package directly) |
| `tests/test_factor.py` | 10 test cases |

---

### Task 1: `FactorResult` dataclass and `Factor` dataclass

**Files:**
- Modify: `src/alphaloop/factor.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class FactorResult:
      ok: bool
      signals: pd.DataFrame | None   # None when ok=False
      error: str                      # "" when ok=True
      error_kind: str                 # "timeout"|"memory"|"import"|"lookahead"|"runtime"|"" 

  @dataclass
  class Factor:
      name: str
      window_length: int
      inputs: list[str]
      source: str                     # Python source defining calc(data)->DataFrame
  ```

- [ ] **Step 1: Write failing test**

```python
# tests/test_factor.py
from alphaloop.factor import Factor, FactorResult
import pandas as pd

def test_factor_dataclass_fields():
    f = Factor(name="mom", window_length=20, inputs=["close"], source="")
    assert f.name == "mom"
    assert f.window_length == 20
    assert f.inputs == ["close"]

def test_factor_result_ok():
    df = pd.DataFrame({"signal": [1.0, 2.0]})
    r = FactorResult(ok=True, signals=df, error="", error_kind="")
    assert r.ok
    assert r.signals is not None

def test_factor_result_error():
    r = FactorResult(ok=False, signals=None, error="boom", error_kind="runtime")
    assert not r.ok
    assert r.signals is None
```

- [ ] **Step 2: Run test to confirm failure**

  Run: `pytest tests/test_factor.py::test_factor_dataclass_fields -v`
  Expected: ImportError / AttributeError

- [ ] **Step 3: Implement both dataclasses in `src/alphaloop/factor.py`**

  Replace the placeholder. Use `@dataclass`. `FactorResult.signals` type is `pd.DataFrame | None`. Keep module-level docstring.

- [ ] **Step 4: Run tests to confirm pass**

  Run: `pytest tests/test_factor.py -k "dataclass or result" -v`
  Expected: 3 PASS

- [ ] **Step 5: Commit**

```bash
git add src/alphaloop/factor.py tests/test_factor.py
git commit -m "feat(factor): Factor and FactorResult dataclasses"
```

---

### Task 2: Sandbox worker (`_sandbox_worker.py`)

**Files:**
- Create: `src/alphaloop/_sandbox_worker.py`

**Interfaces:**
- Consumes: pickled `(source: str, data_bytes: bytes)` from a `multiprocessing.Queue`
- Produces: pickled `FactorResult` back through a result `Queue`
- Called only as a subprocess target; never imported by other modules directly.

The worker must:
1. Monkey-patch `socket.socket.__init__` to raise `OSError("network disabled")`.
2. Install a custom `__builtins__['__import__']` that allows only `numpy`, `pandas`, `scipy`, and their sub-modules (prefix match), plus a fixed set of stdlib names (`math`, `functools`, `itertools`, `collections`, `typing`, `dataclasses`).
3. `exec` the source in that restricted namespace, then call `calc(data)`.
4. On POSIX, call `resource.setrlimit(RESOURCE_AS, (limit, limit))` before exec.
5. Put `FactorResult(ok=True, signals=result, ...)` or `FactorResult(ok=False, ...)` on the queue.

- [ ] **Step 1: Write failing import test**

```python
def test_sandbox_blocks_os_import():
    import pandas as pd, numpy as np
    from alphaloop.factor import Factor, SandboxRunner
    bad = Factor(name="bad", window_length=1, inputs=["close"],
                 source="import os\ndef calc(data): return data")
    data = pd.DataFrame({"close": np.random.randn(30)})
    r = SandboxRunner().run(bad, data)
    assert not r.ok
    assert r.error_kind == "import"
```

- [ ] **Step 2: Run test to confirm failure**

  Run: `pytest tests/test_factor.py::test_sandbox_blocks_os_import -v`
  Expected: ImportError (SandboxRunner not yet defined)

- [ ] **Step 3: Create `src/alphaloop/_sandbox_worker.py`**

  Entry-point function signature:
  ```python
  def worker_main(source: str, data_bytes: bytes, result_queue: multiprocessing.Queue, memory_mb: int) -> None: ...
  ```
  Implement the five steps above. Convert any exception to `FactorResult(ok=False, error=repr(e), error_kind=classify(e))` where `classify` maps `ImportError` → `"import"`, `MemoryError` → `"memory"`, anything else → `"runtime"`.

- [ ] **Step 4: Implement `SandboxRunner` in `factor.py`**

  ```python
  class SandboxRunner:
      def run(self, factor: Factor, data: pd.DataFrame,
              timeout: float = 10.0, memory_mb: int = 512) -> FactorResult: ...
  ```
  Serialize `data` with `pickle.dumps`, start a `multiprocessing.Process` targeting `worker_main`, join with `timeout`, kill if alive, read result from queue or return `FactorResult(ok=False, error="timeout", error_kind="timeout")`.

- [ ] **Step 5: Run import-block test**

  Run: `pytest tests/test_factor.py::test_sandbox_blocks_os_import -v`
  Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/alphaloop/_sandbox_worker.py src/alphaloop/factor.py
git commit -m "feat(factor): sandbox worker with import allowlist and network block"
```

---

### Task 3: Lookahead guard (`LookaheadGuard`)

**Files:**
- Modify: `src/alphaloop/factor.py`

**Interfaces:**
- Consumes: `Factor`, `pd.DataFrame`, `SandboxRunner`
- Produces:
  ```python
  class LookaheadGuard:
      def check(self, factor: Factor, data: pd.DataFrame,
                runner: SandboxRunner | None = None) -> FactorResult: ...
  ```
  Returns `FactorResult(ok=False, error_kind="lookahead")` if any signal value on rows `0..(n-window_length-1)` differs between the full run and the truncated run. Returns the full run's `FactorResult` unchanged if the check passes.

- [ ] **Step 1: Write failing lookahead test**

```python
def test_lookahead_guard_catches_future_peek():
    import pandas as pd, numpy as np
    from alphaloop.factor import Factor, LookaheadGuard
    # calc uses the last row (future) to fill earlier rows → lookahead
    src = """
def calc(data):
    import pandas as pd
    s = pd.Series(data["close"].iloc[-1], index=data.index)
    return pd.DataFrame({"signal": s})
"""
    f = Factor(name="peek", window_length=5, inputs=["close"], source=src)
    data = pd.DataFrame({"close": np.arange(20, dtype=float)})
    r = LookaheadGuard().check(f, data)
    assert not r.ok
    assert r.error_kind == "lookahead"

def test_lookahead_guard_passes_clean_factor():
    import pandas as pd, numpy as np
    from alphaloop.factor import Factor, LookaheadGuard
    src = """
def calc(data):
    import pandas as pd
    return pd.DataFrame({"signal": data["close"].diff()})
"""
    f = Factor(name="diff", window_length=5, inputs=["close"], source=src)
    data = pd.DataFrame({"close": np.arange(20, dtype=float)})
    r = LookaheadGuard().check(f, data)
    assert r.ok
```

- [ ] **Step 2: Run tests to confirm failure**

  Run: `pytest tests/test_factor.py -k "lookahead" -v`
  Expected: 2 FAIL (LookaheadGuard not defined)

- [ ] **Step 3: Implement `LookaheadGuard.check` in `factor.py`**

  - Run the factor on `data` (full). If that fails, return the failure immediately.
  - Run the factor on `data.iloc[:n - window_length]` (truncated). If that fails, return a lookahead error (future data may have been needed).
  - Compare `full_signals.iloc[:n - window_length]` vs `truncated_signals` using `pd.testing.assert_frame_equal(check_exact=False, atol=1e-8)`. On mismatch, return `FactorResult(ok=False, error="lookahead detected", error_kind="lookahead")`.
  - Guard: if `window_length >= len(data)`, return `FactorResult(ok=False, error="window_length >= len(data)", error_kind="lookahead")`.

- [ ] **Step 4: Run lookahead tests**

  Run: `pytest tests/test_factor.py -k "lookahead" -v`
  Expected: 2 PASS

- [ ] **Step 5: Commit**

```bash
git add src/alphaloop/factor.py
git commit -m "feat(factor): lookahead guard"
```

---

### Task 4: 10 integration tests (5 good, 5 bad)

**Files:**
- Modify: `tests/test_factor.py`

**Interfaces:**
- Consumes: `Factor`, `FactorResult`, `SandboxRunner`, `LookaheadGuard`

#### Good factors (must return `ok=True`, pass lookahead)

| # | Name | Source summary |
|---|------|----------------|
| G1 | `momentum` | `close.pct_change(5)` |
| G2 | `z_score` | rolling 20-period z-score of close |
| G3 | `mean_reversion` | `(close - close.rolling(10).mean()) / close.rolling(10).std()` |
| G4 | `volume_ratio` | `volume / volume.rolling(20).mean()` (two-column input) |
| G5 | `nan_flood` | returns all-NaN signal — valid output, no lookahead |

#### Bad factors (must return `ok=False`)

| # | Name | Expected `error_kind` | Source summary |
|---|------|-----------------------|----------------|
| B1 | `lookahead` | `"lookahead"` | uses `data.iloc[-1]` to fill all rows |
| B2 | `nan_flood_lookahead` | `"lookahead"` | all-NaN on full but non-NaN on truncated |
| B3 | `constant` | `"lookahead"` | returns `pd.Series([42.0]*len(data))` — constant varies with length |
| B4 | `crash` | `"runtime"` | `raise ValueError("boom")` |
| B5 | `infinite_loop` | `"timeout"` | `while True: pass` |

> **Note on B3 "constant":** A constant factor (same value at every row) still fails the lookahead guard because the truncated run has fewer rows, so row-count differs — treat this as a lookahead violation because the signal is a function of `len(data)`.

- [ ] **Step 1: Write all 10 tests**

Each test follows the pattern:
```python
def test_good_momentum():
    src = """
def calc(data):
    import pandas as pd
    return pd.DataFrame({"signal": data["close"].pct_change(5)})
"""
    f = Factor(name="momentum", window_length=5, inputs=["close"], source=src)
    data = _make_ohlcv(100)
    r = LookaheadGuard().check(f, data)
    assert r.ok, r.error

def test_bad_infinite_loop():
    src = "def calc(data):\n    while True: pass"
    f = Factor(name="inf", window_length=5, inputs=["close"], source=src)
    r = SandboxRunner().run(f, _make_ohlcv(50), timeout=2.0)
    assert not r.ok
    assert r.error_kind == "timeout"
```

Add a `_make_ohlcv(n)` helper that returns a DataFrame with columns `open`, `high`, `low`, `close`, `volume` and a DatetimeIndex.

- [ ] **Step 2: Run all 10 tests**

  Run: `pytest tests/test_factor.py -v`
  Expected: all 10 PASS (plus the 5 unit tests from Tasks 1–3 = 15 total)

- [ ] **Step 3: Commit**

```bash
git add tests/test_factor.py
git commit -m "test(factor): 5 good + 5 bad factor integration tests"
```

---

### Task 5: Cleanup — `__init__.py` exports and `pyproject.toml` deps

**Files:**
- Modify: `src/alphaloop/__init__.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Produces public re-exports: `from alphaloop import Factor, FactorResult, SandboxRunner, LookaheadGuard`

- [ ] **Step 1: Add `numpy`, `pandas`, `scipy` to `[project].dependencies` in `pyproject.toml`**

  ```toml
  dependencies = ["numpy>=1.26", "pandas>=2.1", "scipy>=1.12"]
  ```

- [ ] **Step 2: Re-export from `__init__.py`**

  ```python
  from alphaloop.factor import Factor, FactorResult, LookaheadGuard, SandboxRunner
  ```

- [ ] **Step 3: Run full test suite**

  Run: `pytest tests/ -v`
  Expected: 15 PASS, 0 FAIL

- [ ] **Step 4: Commit**

```bash
git add src/alphaloop/__init__.py pyproject.toml
git commit -m "chore: export Factor API and declare runtime deps"
```
