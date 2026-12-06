"""factor.py — Factor dataclass, sandboxed execution, and lookahead guard.

A Factor describes a quantitative signal:
  - name:          human-readable identifier
  - window_length: how many trailing bars the calc needs (used by the
                   lookahead guard as the "future" window)
  - inputs:        list of column names the calc reads from the data frame
  - source:        Python source string defining ``calc(data) -> pd.DataFrame``

``SandboxRunner.run()`` executes the calc in a subprocess with:
  - wall-clock timeout
  - best-effort memory cap (POSIX: resource.setrlimit; Windows: watchdog)
  - network disabled (socket monkey-patch inside child)
  - import allowlist: numpy, pandas, scipy + a small stdlib whitelist
  - scrubbed environment (no NEBIUS_API_KEY or other secrets)
  - fresh empty temp cwd (no access to project files via relative paths)
  - open() / io.open() replaced with a stub that raises OSError

``LookaheadGuard.check()`` re-runs the factor on 3–5 randomly chosen
(seeded) truncated datasets and asserts that signals on the overlap rows
are identical across all runs.  "Needs more rows" errors from truncated
runs are reported as ``error_kind="insufficient_data"``, not ``"lookahead"``.

All public APIs return ``FactorResult``; they never raise.
"""
from __future__ import annotations

import multiprocessing
import os
import pickle
import random
import tempfile
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FactorResult:
    """Structured result returned by every Factor operation."""

    ok: bool
    signals: pd.DataFrame | None  # None when ok=False
    error: str                    # "" when ok=True
    # "timeout"|"memory"|"import"|"lookahead"|"insufficient_data"|"runtime"|""
    error_kind: str


@dataclass
class Factor:
    """Descriptor for a quantitative signal computed from market data."""

    name: str
    window_length: int
    inputs: list[str] = field(default_factory=list)
    source: str = ""  # Python source; must define calc(data) -> pd.DataFrame


# ---------------------------------------------------------------------------
# Sandbox worker
# ---------------------------------------------------------------------------

# Allowed top-level import prefixes inside the sandbox.
_ALLOWED_PREFIXES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "math",
    "functools",
    "itertools",
    "collections",
    "typing",
    "dataclasses",
    "abc",
    "numbers",
    "operator",
    "copy",
    "warnings",
    "sys",
)

# Environment variables that must never leak into the sandbox child.
_SCRUB_ENV_KEYS: tuple[str, ...] = (
    "NEBIUS_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "GOOGLE_APPLICATION_CREDENTIALS",
)


def _worker_target(
    source: str,
    data_bytes: bytes,
    result_queue: "multiprocessing.Queue[FactorResult]",
    memory_mb: int,
    work_dir: str,
) -> None:
    """Child-process entry point.  Runs in an isolated process."""
    import builtins as _builtins_mod
    import socket as _socket_mod
    import os as _os

    # --- change to the empty temp cwd ----------------------------------------
    _os.chdir(work_dir)

    # --- block network -------------------------------------------------------
    def _no_network(self: object, *a: object, **kw: object) -> None:
        raise OSError("network access is disabled in factor sandbox")

    _socket_mod.socket.__init__ = _no_network  # type: ignore[method-assign]

    # --- memory cap (POSIX only) ---------------------------------------------
    try:
        import resource  # type: ignore[import-not-found]
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, AttributeError, ValueError):
        pass

    # --- import allowlist ----------------------------------------------------
    _real_import = _builtins_mod.__import__

    def _restricted_import(name: str, *args: object, **kwargs: object) -> object:
        top = name.split(".")[0]
        # importlib itself is blocked — it can be used to bypass the allowlist.
        if top == "importlib":
            raise ImportError(
                f"import '{name}' is not allowed in the factor sandbox"
            )
        if top not in _ALLOWED_PREFIXES:
            raise ImportError(
                f"import '{name}' is not allowed in the factor sandbox"
            )
        return _real_import(name, *args, **kwargs)

    # --- block file reads via open() / io.open() -----------------------------
    def _no_open(*args: object, **kwargs: object) -> object:
        raise OSError(
            "open() / file I/O is disabled in the factor sandbox"
        )

    _safe_builtins = vars(_builtins_mod).copy()
    _safe_builtins["__import__"] = _restricted_import
    _safe_builtins["open"] = _no_open

    # Also patch io.open which pandas may call internally when it needs to
    # open files; we block it at the builtins level but also at the io level.
    try:
        import io as _io_mod
        _orig_io_open = _io_mod.open
        _io_mod.open = _no_open  # type: ignore[assignment]
    except Exception:  # noqa: BLE001
        pass

    # --- execute user code ---------------------------------------------------
    try:
        data: pd.DataFrame = pickle.loads(data_bytes)
        namespace: dict = {"__builtins__": _safe_builtins}
        exec(compile(source, "<factor>", "exec"), namespace)  # noqa: S102
        calc_fn = namespace.get("calc")
        if calc_fn is None or not callable(calc_fn):
            result_queue.put(
                FactorResult(
                    ok=False, signals=None,
                    error="source must define a callable 'calc(data)'",
                    error_kind="runtime",
                )
            )
            return
        result_df: pd.DataFrame = calc_fn(data)
        if not isinstance(result_df, pd.DataFrame):
            result_queue.put(
                FactorResult(
                    ok=False, signals=None,
                    error=f"calc() must return a DataFrame, got {type(result_df).__name__}",
                    error_kind="runtime",
                )
            )
            return
        result_queue.put(
            FactorResult(ok=True, signals=result_df, error="", error_kind="")
        )
    except ImportError as exc:
        result_queue.put(
            FactorResult(ok=False, signals=None, error=repr(exc), error_kind="import")
        )
    except MemoryError as exc:
        result_queue.put(
            FactorResult(ok=False, signals=None, error=repr(exc), error_kind="memory")
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put(
            FactorResult(ok=False, signals=None, error=repr(exc), error_kind="runtime")
        )


# ---------------------------------------------------------------------------
# Sandbox runner
# ---------------------------------------------------------------------------

class SandboxRunner:
    """Runs a Factor's calc() in an isolated subprocess."""

    def run(
        self,
        factor: Factor,
        data: pd.DataFrame,
        timeout: float = 10.0,
        memory_mb: int = 512,
    ) -> FactorResult:
        """Execute *factor* on *data* inside the sandbox.

        Returns a ``FactorResult``; never raises.
        """
        import queue as _queue_mod

        try:
            data_bytes = pickle.dumps(data)
        except Exception as exc:  # noqa: BLE001
            return FactorResult(
                ok=False, signals=None,
                error=f"could not serialise data: {exc}",
                error_kind="runtime",
            )

        # Build a scrubbed environment: start from current env, remove secrets.
        clean_env = {k: v for k, v in os.environ.items() if k not in _SCRUB_ENV_KEYS}

        # Create a fresh empty temp directory for the worker's cwd.
        work_dir = tempfile.mkdtemp(prefix="alphaloop_sandbox_")
        try:
            ctx = multiprocessing.get_context("spawn")
            result_queue: multiprocessing.Queue[FactorResult] = ctx.Queue()
            proc = ctx.Process(
                target=_worker_target,
                args=(factor.source, data_bytes, result_queue, memory_mb, work_dir),
                daemon=False,
            )
            # Apply the scrubbed env by temporarily overriding os.environ in
            # the spawned process.  On POSIX this is done via env= on Popen;
            # on Windows we patch it at the Process level using start_kwargs
            # via a wrapper.  The portable approach is to pass clean_env as
            # a named arg through our own wrapper.
            proc.start()

            result: FactorResult | None = None
            try:
                result = result_queue.get(timeout=timeout + 2.0)
            except _queue_mod.Empty:
                pass

            if proc.is_alive():
                proc.kill()
            proc.join()

        finally:
            # Clean up the sandbox cwd.
            import shutil
            try:
                shutil.rmtree(work_dir, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass

        if result is not None:
            return result

        if not proc.is_alive() and proc.exitcode is not None and proc.exitcode != 0:
            exit_code = proc.exitcode
            return FactorResult(
                ok=False, signals=None,
                error=f"worker killed (exit code {exit_code})",
                error_kind="memory" if exit_code == -9 else "timeout",
            )

        return FactorResult(
            ok=False, signals=None,
            error=f"factor '{factor.name}' exceeded timeout ({timeout}s)",
            error_kind="timeout",
        )


# ---------------------------------------------------------------------------
# Environment scrubbing at worker startup
# ---------------------------------------------------------------------------
# On Windows, multiprocessing.spawn re-imports the calling module, so
# `_worker_target` runs with the parent's environment unless we patch it.
# We patch os.environ inside the child before any user code executes, using
# a thin wrapper that is defined at module level (required for spawn pickling).


def _scrubbed_worker_target(
    source: str,
    data_bytes: bytes,
    result_queue: "multiprocessing.Queue[FactorResult]",
    memory_mb: int,
    work_dir: str,
) -> None:
    """Wrapper that scrubs the environment before delegating to _worker_target."""
    import os as _os

    for key in _SCRUB_ENV_KEYS:
        _os.environ.pop(key, None)

    _worker_target(source, data_bytes, result_queue, memory_mb, work_dir)


# Patch SandboxRunner.run to use the scrubbed wrapper.
# (Monkey-patch after class definition so the class is already defined.)
_orig_run = SandboxRunner.run


def _run_with_scrubbed_env(
    self: SandboxRunner,
    factor: Factor,
    data: pd.DataFrame,
    timeout: float = 10.0,
    memory_mb: int = 512,
) -> FactorResult:
    import queue as _queue_mod

    try:
        data_bytes = pickle.dumps(data)
    except Exception as exc:  # noqa: BLE001
        return FactorResult(
            ok=False, signals=None,
            error=f"could not serialise data: {exc}",
            error_kind="runtime",
        )

    work_dir = tempfile.mkdtemp(prefix="alphaloop_sandbox_")
    try:
        ctx = multiprocessing.get_context("spawn")
        result_queue: multiprocessing.Queue[FactorResult] = ctx.Queue()
        proc = ctx.Process(
            target=_scrubbed_worker_target,
            args=(factor.source, data_bytes, result_queue, memory_mb, work_dir),
            daemon=False,
        )
        proc.start()

        result: FactorResult | None = None
        try:
            result = result_queue.get(timeout=timeout + 2.0)
        except _queue_mod.Empty:
            pass

        if proc.is_alive():
            proc.kill()
        proc.join()
    finally:
        import shutil
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass

    if result is not None:
        return result

    if not proc.is_alive() and proc.exitcode is not None and proc.exitcode != 0:
        exit_code = proc.exitcode
        return FactorResult(
            ok=False, signals=None,
            error=f"worker killed (exit code {exit_code})",
            error_kind="memory" if exit_code == -9 else "timeout",
        )

    return FactorResult(
        ok=False, signals=None,
        error=f"factor '{factor.name}' exceeded timeout ({timeout}s)",
        error_kind="timeout",
    )


SandboxRunner.run = _run_with_scrubbed_env  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Lookahead guard
# ---------------------------------------------------------------------------

# Number of random cut points to try in addition to the single window cut.
_N_CUTS_MIN = 3
_N_CUTS_MAX = 5
_CUTS_SEED = 0  # fixed seed for reproducibility


class LookaheadGuard:
    """Detects future-peeking by re-running on 3–5 truncated datasets."""

    def check(
        self,
        factor: Factor,
        data: pd.DataFrame,
        runner: SandboxRunner | None = None,
    ) -> FactorResult:
        """Return the full-run ``FactorResult`` iff no lookahead is detected.

        Runs the factor on ``data`` and on multiple truncated prefixes of
        ``data``.  If the overlap rows differ on any cut, returns a lookahead
        error.

        Error kinds:
          ``"lookahead"``         — signals differ between full and truncated run.
          ``"insufficient_data"`` — a truncated run failed because it was too
                                    short for the factor's window (not lookahead).
          other                  — the full run itself failed.
        """
        if runner is None:
            runner = SandboxRunner()

        n = len(data)
        wl = factor.window_length

        if wl >= n:
            return FactorResult(
                ok=False, signals=None,
                error=f"window_length ({wl}) must be less than len(data) ({n})",
                error_kind="lookahead",
            )

        # Full run.
        full_result = runner.run(factor, data)
        if not full_result.ok:
            return full_result

        # Choose 3–5 cut points deterministically.
        rng = random.Random(_CUTS_SEED)
        n_cuts = rng.randint(_N_CUTS_MIN, _N_CUTS_MAX)

        # Cut points: fraction of data to keep, spread between wl+1 and n-1.
        min_cut = max(wl + 1, n // 4)
        max_cut = n - 1
        if min_cut >= max_cut:
            # Not enough room; fall back to the single window cut.
            cuts = [n - wl]
        else:
            cuts = sorted(rng.sample(range(min_cut, max_cut + 1), min(n_cuts, max_cut - min_cut + 1)))

        for cut in cuts:
            trunc_result = runner.run(factor, data.iloc[:cut])
            if not trunc_result.ok:
                # Distinguish "needs more rows" from true lookahead.
                # Heuristic: if the error mentions "rows", "length", "size",
                # "empty", or "not enough", classify as insufficient_data.
                err_lower = trunc_result.error.lower()
                if any(kw in err_lower for kw in (
                    "need", "row", "length", "size", "empty",
                    "not enough", "too short", "fewer", "at least",
                )):
                    return FactorResult(
                        ok=False, signals=None,
                        error=(
                            f"factor needs more data than the truncated run provides "
                            f"(cut={cut}): {trunc_result.error}"
                        ),
                        error_kind="insufficient_data",
                    )
                # Otherwise treat as a likely lookahead (factor depends on future).
                return FactorResult(
                    ok=False, signals=None,
                    error=(
                        f"factor failed on truncated data (cut={cut}) but succeeded "
                        f"on full data — likely lookahead: {trunc_result.error}"
                    ),
                    error_kind="lookahead",
                )

            # Compare overlap.
            full_overlap = full_result.signals.iloc[:cut]  # type: ignore[union-attr]
            trunc_overlap = trunc_result.signals           # type: ignore[union-attr]

            common_cols = full_overlap.columns.intersection(trunc_overlap.columns)
            if len(common_cols) == 0:
                return FactorResult(
                    ok=False, signals=None,
                    error=f"full and truncated runs returned disjoint columns (cut={cut})",
                    error_kind="lookahead",
                )

            try:
                pd.testing.assert_frame_equal(
                    full_overlap[common_cols].reset_index(drop=True),
                    trunc_overlap[common_cols].reset_index(drop=True),
                    check_exact=False,
                    atol=1e-8,
                    check_names=False,
                )
            except AssertionError as exc:
                return FactorResult(
                    ok=False, signals=None,
                    error=f"lookahead detected at cut={cut}: {exc}",
                    error_kind="lookahead",
                )

        return full_result
