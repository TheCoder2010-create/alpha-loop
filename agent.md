# alpha-loop — Agent Briefing

Everything built so far in this project, in one place.

---

## Repository layout

```
alpha-loop/
├── src/alphaloop/          Python package
│   ├── __init__.py         re-exports Factor, FactorResult, LookaheadGuard,
│   │                       SandboxRunner, LLMClient, FakeLLMClient …
│   ├── factor.py           ★ Factor sandbox + lookahead guard
│   ├── llm.py              ★ Nebius LLM client
│   ├── writer.py           stub — drafts / revises text artefacts
│   ├── judge.py            stub — evaluates artefacts, returns Verdict
│   ├── idea_gen.py         stub — generates hypotheses from a seed
│   ├── kb.py               stub — knowledge-base store / retrieve
│   ├── inner_loop.py       stub — fast per-step refinement cycle
│   ├── outer_loop.py       stub — slow epoch-level strategy loop
│   └── gates.py            stub — pass/fail stage-transition gates
├── rust/
│   ├── Cargo.toml          workspace root (resolver = "2")
│   └── crates/qfactor/     ★ quantitative factor evaluator CLI
│       ├── Cargo.toml
│       └── src/
│           ├── main.rs     CLI entry-point (clap)
│           ├── lib.rs      library re-exports for integration tests
│           ├── data.rs     CSV loading + panel alignment
│           ├── metrics.rs  IC, rank-IC, turnover, decay, valid-ratio, xcorr
│           ├── splits.rs   purged walk-forward fold construction
│           ├── audit.rs    test-period access guard + audit log
│           └── report.rs   Report struct → serde_json
├── tests/
│   ├── test_factor.py      18 tests (factor sandbox + lookahead)
│   ├── test_llm.py         37 tests (LLM client + FakeClient)
│   └── test_placeholder.py import smoke test
├── rust/crates/qfactor/tests/
│   └── hand_computed.rs    12 hand-computed Rust tests
├── bench/                  benchmarks (empty skeleton)
├── experiments/            ad-hoc scripts / notebooks
├── docs/
│   └── superpowers/plans/
│       └── 2026-12-05-factor-sandbox.md   implementation plan
├── paper/                  manuscript drafts
├── Makefile
├── pyproject.toml          Python 3.11, hatchling, numpy/pandas/scipy deps
└── .gitignore              data/, target/, .venv/, .env
```

---

## Prompt 1 — Repo scaffold

Created the full skeleton: all nine Python stub modules, Rust workspace,
`bench/`, `experiments/`, `tests/`, `docs/`, `paper/`, `Makefile`,
`pyproject.toml` (Python 3.11, hatchling), and `.gitignore`.

Nothing runnable yet — every module held a `NotImplementedError` body.

---

## Prompt 2 — `factor.py`: Factor sandbox + lookahead guard

**File:** `src/alphaloop/factor.py`

### Public API

| Name | Kind | Purpose |
|------|------|---------|
| `Factor` | dataclass | `name`, `window_length`, `inputs`, `source` (Python source string) |
| `FactorResult` | dataclass | `ok`, `signals: DataFrame\|None`, `error`, `error_kind` |
| `SandboxRunner` | class | Runs `calc(data)` in an isolated subprocess |
| `LookaheadGuard` | class | Detects future-peeking by re-running on truncated data |

### Sandbox mechanics

`SandboxRunner.run(factor, data, timeout=10.0, memory_mb=512)`:

1. Serialises `data` via `pickle.dumps`.
2. Spawns a child process with `multiprocessing.get_context("spawn")`.
3. Child (`_worker_target`) does, in order:
   - Monkey-patches `socket.socket.__init__` → `OSError` (no network).
   - `resource.setrlimit` on POSIX; best-effort on Windows.
   - Passes `{"__builtins__": safe_builtins}` to `exec()` — the `safe_builtins`
     dict has `__import__` replaced with a function that only allows
     `numpy`, `pandas`, `scipy`, and a small stdlib whitelist. This avoids
     the `builtins`-self-import trap that breaks global patching on Windows.
   - `exec`s the source, calls `calc(data)`, puts a `FactorResult` on a
     `multiprocessing.Queue`.
4. Parent calls `queue.get(timeout=timeout+2)` **before** joining — avoids
   the Windows daemon-process queue-flush race.
5. If still alive after get, kills and returns `error_kind="timeout"`.
6. All errors → structured `FactorResult(ok=False, …)`, never raises.

### Lookahead guard

`LookaheadGuard.check(factor, data)`:

- Runs factor on full `data` and on `data.iloc[:n-window_length]`.
- Compares overlap slice with `pd.testing.assert_frame_equal(atol=1e-8)`.
- NaN == NaN (all-NaN factors pass).
- If truncated run fails but full run succeeded → `error_kind="lookahead"`.
- If `window_length >= len(data)` → immediate `error_kind="lookahead"`.

### Tests (18, all green)

| Group | Count | Covers |
|-------|-------|--------|
| Dataclass field access | 3 | `Factor`, `FactorResult` construction |
| Sandbox | 2 | `import os` blocked (`error_kind="import"`), socket blocked |
| Lookahead | 3 | future-peek caught, clean diff() passes, window too large |
| Good factors × 5 | 5 | momentum, z-score, mean-reversion, volume-ratio, all-NaN |
| Bad factors × 5 | 5 | lookahead peek, constant, crash, infinite loop, import block |

**Key implementation note:** `daemon=False` on the worker process is required
on Windows — a daemon process's queue feeder thread is killed before data
flushes to the pipe.

---

## Prompt 3 — `rust/crates/qfactor`: Quantitative factor evaluator CLI

**Language:** Rust 1.100, edition 2021.
**Binary:** `qfactor` (also a library for integration tests).

### CLI flags

```
qfactor --signal <CSV> --prices <CSV>
        [--ref <CSV>]...          # repeatable, for cross-correlation
        [--folds N]               # default 5
        [--purge-days K]          # default 21
        [--test-period]           # unlock holdout; logs every access to stderr
        [--pretty]                # pretty-print JSON
```

### Source modules

| File | Responsibility |
|------|----------------|
| `data.rs` | Load long-format CSVs (`date,asset,value`), align signal + prices into a `Dataset`, compute h1/5/10/20 forward returns by offset into sorted price-date list |
| `metrics.rs` | `pearson`, `rank` (average-tie), `spearman`, `mean_tstat`; `compute_metrics` builds `SliceMetrics` |
| `splits.rs` | `build_splits(dates, folds, purge_days)`: selection = ⌈(N-1)/N⌉ of dates, purge gap in calendar days via `chrono`, validation = remaining |
| `audit.rs` | `TestPeriodGuard`: without `--test-period` flag → `process::exit(1)`; with flag → timestamped stderr log. `GuardedSlice` wraps test indices |
| `report.rs` | `Report { selection, validation, test? }` with `serde::Serialize` |
| `main.rs` | Wires everything; `--test-period` carves last `1/folds` rows as holdout |

### Output JSON shape

```json
{
  "selection": {
    "ic_mean": 0.042,  "ic_tstat": 3.1,
    "rank_ic_mean": 0.038,  "rank_ic_tstat": 2.8,
    "turnover_mean": 0.31,
    "decay": { "h1": 0.042, "h5": 0.031, "h10": 0.019, "h20": 0.011 },
    "valid_ratio": 0.94,
    "xcorr": { "momentum_20d": 0.61 },
    "n_dates": 400
  },
  "validation": { "..." },
  "test": null
}
```

### Hand-computed tests (12, all green)

| Test | What it pins |
|------|-------------|
| `test_pearson_hand` | r = 6/√60, full derivation in comment |
| `test_pearson_with_nan` | NaN pair excluded → r = 1.0 |
| `test_rank_no_ties` | rank([3,1,2]) = [3,1,2] |
| `test_rank_with_ties` | tie group averages to 2.5 |
| `test_spearman_perfect_inverse` | r = -1.0 |
| `test_mean_tstat_hand` | mean=0.3, t = 1.5√3 |
| `test_splits_counts` | folds=5, purge=0 → sel=8, val=2 of 10 dates |
| `test_purge_gap_removes_dates` | purge=5d removes Jan 11–15 |
| `test_full_pipeline_ic_is_one` | 2 signal dates, perfectly aligned prices → IC=1.0 |
| `test_valid_ratio_partial` | 3/4 finite cells → 0.75 |
| `test_splits_purge_too_large_returns_err` | returns `Err`, not panic |
| `test_decay_h1_higher_than_h5` | h1 IC=1.0 > h5 IC |

**Build note:** `CARGO_HOME` must point to a drive with free space
(C was full; we set it to `D:\cargo-registry`).

---

## Prompt 4 — `llm.py`: Nebius LLM client

**File:** `src/alphaloop/llm.py`

### Public API

| Name | Kind | Purpose |
|------|------|---------|
| `LLMClient` | class | Real client via OpenAI-compatible wire protocol |
| `FakeLLMClient` | class | Deterministic in-memory client for tests |
| `LLMResponse` | dataclass | `content`, `model`, `usage`, `cached`, `finish_reason` |
| `TokenUsage` | dataclass | `prompt_tokens`, `completion_tokens`, `total_tokens` |

### `LLMClient` internals

**Wire:** `openai.OpenAI(base_url="https://api.tokenfactory.nebius.com/v1/")`.
Key from `NEBIUS_API_KEY` env var (raises `EnvironmentError` immediately if absent).

**Disk cache:**
- Backend: `diskcache.Cache` (SQLite).
- Key: `SHA-256(json({model, temperature, messages, seed}))` — deterministic,
  message-order-sensitive.
- Default dir: `~/.cache/alphaloop/llm`; override via `ALPHALOOP_LLM_CACHE_DIR`
  or `cache_dir=` constructor arg. `cache_dir=None` disables caching.
- Returns `FactorResult.cached=True` on hit, without calling the API.
- Gracefully degrades (logs a warning) if `diskcache` is not installed.

**Retry/backoff:**
- Up to 5 attempts.
- Initial wait 1 s, doubling each time (cap 60 s), plus up to 0.5 s jitter.
- Retries on: `RateLimitError`, `APITimeoutError`, `APIConnectionError`,
  `InternalServerError`, `APIStatusError` with status 429/5xx.
- Fails immediately on all other exceptions.

**Token counting:**
- Accumulated in `self._usage` (thread-safe via `threading.Lock`).
- Read via `client.usage` property (returns a copy).
- Reset via `client.reset_usage()`.
- Accumulation happens in `chat()` after `_single_call` returns, so patching
  `_single_call` in tests still exercises the accumulation path.

### `FakeLLMClient`

Lookup order per call:
1. Last user message content → `responses` dict.
2. `repr(messages)` → `responses` dict.
3. `default_response` if set.
4. `KeyError` with a clear message.

Extra capabilities: `raise_on` / `raise_after` to simulate failures;
`calls` list for post-call assertions; word-count token simulation.

### Tests (37, all green)

| Group | Count | Covers |
|-------|-------|--------|
| `TokenUsage` | 2 | total, `+=` |
| Cache key | 7 | determinism, collision on model/temp/messages/seed/order, SHA-256 format |
| `_is_retryable` | 6 | rate-limit, timeout, connection, 5xx, non-retryable |
| `LLMClient` constructor | 2 | missing key raises, explicit key accepted |
| Disk cache | 3 | hit (cached=True), miss (calls API), disabled |
| Token usage | 2 | accumulation, reset |
| Retry | 3 | exhaustion, immediate fail, flaky-then-succeed |
| `FakeLLMClient` | 12 | all lookup paths, usage, reset, raise_after, repr-key, model name, forwarded kwargs |

---

## Test counts summary

| Suite | Tests | Status |
|-------|-------|--------|
| `tests/test_factor.py` | 18 | ✅ all pass |
| `tests/test_llm.py` | 37 | ✅ all pass |
| `tests/test_placeholder.py` | 1 | ✅ all pass |
| `rust/…/hand_computed.rs` | 12 | ✅ all pass |
| **Total** | **68** | **✅** |

---

## Dependencies

### Python (`pyproject.toml`)

| Package | Version floor | Role |
|---------|--------------|------|
| `numpy` | 1.26 | signal arithmetic |
| `pandas` | 2.1 | data frames |
| `scipy` | 1.12 | sandbox allowlist |
| `openai` | (any) | LLM wire protocol (optional at import time) |
| `diskcache` | 5.6 | LLM response cache (optional, graceful degradation) |

Dev extras: `pytest`, `pytest-cov`, `ruff`, `mypy`, `diskcache`.

### Rust (`rust/crates/qfactor/Cargo.toml`)

| Crate | Role |
|-------|------|
| `clap 4` | CLI parsing |
| `csv 1` | CSV reading |
| `serde` + `serde_json` | serialisation |
| `anyhow` | error handling |
| `chrono 0.4` | date parsing for purge gap |
| `approx 0.5` (dev) | floating-point assertions in tests |

---

## What is not yet implemented

All stubs in `src/alphaloop/` that still raise `NotImplementedError`:

- `writer.py` — `Writer.draft`, `Writer.revise`
- `judge.py` — `Judge.evaluate`
- `idea_gen.py` — `IdeaGenerator.generate`
- `kb.py` — `KnowledgeBase.store`, `.retrieve`, `.delete`
- `inner_loop.py` — `InnerLoop.step`
- `outer_loop.py` — `OuterLoop.run`
- `gates.py` — `register_gate`, `check_gate`

The Rust workspace has only one crate (`qfactor`). No Python↔Rust FFI bridge
yet (e.g. via PyO3).
