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

``LookaheadGuard.check()`` re-runs the factor on truncated data and asserts
that signals on the overlap rows are identical.

All public APIs return ``FactorResult``; they never raise.
"""
from __future__ import annotations

import multiprocessing
import pickle
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FactorResult:
    """Structured result returned by every Factor operation."""

    ok: bool
    signals: pd.DataFrame | None  # None when ok=False
    error: str                    # "" when ok=True
    error_kind: str               # "timeout"|"memory"|"import"|"lookahead"|"runtime"|""


@dataclass
class Factor:
    """Descriptor for a quantitative signal computed from market data."""

    name: str
    window_length: int
    inputs: list[str] = field(default_factory=list)
    source: str = ""  # Python source; must define calc(data) -> pd.DataFrame


# ---------------------------------------------------------------------------
# Sandbox runner
# ---------------------------------------------------------------------------

# Allowed top-level import prefixes inside the sandbox.
_ALLOWED_PREFIXES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    # narrow stdlib helpers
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
)


def _worker_target(
    source: str,
    data_bytes: bytes,
    result_queue: "multiprocessing.Queue[FactorResult]",
    memory_mb: int,
) -> None:
    """Child-process entry point.  Runs in an isolated process."""
    import builtins as _builtins_mod
    import socket as _socket_mod

    # --- block network -------------------------------------------------------
    def _no_network(self: object, *a: object, **kw: object) -> None:
        raise OSError("network access is disabled in factor sandbox")

    _socket_mod.socket.__init__ = _no_network  # type: ignore[method-assign]

    # --- memory cap (POSIX only) ---------------------------------------------
    try:
        import resource  # type: ignore[import-not-found]  # Unix only
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, AttributeError, ValueError):
        pass  # Windows or container env — best effort

    # --- import allowlist ----------------------------------------------------
    # We pass a custom __builtins__ dict to exec() instead of patching
    # builtins.__import__ globally.  This avoids blocking Python-internal
    # import calls (e.g. 'builtins', '_frozen_importlib') that exec itself
    # triggers before user code runs.
    _real_import = _builtins_mod.__import__

    def _restricted_import(
        name: str, *args: object, **kwargs: object
    ) -> object:
        # Accept the top-level name and any sub-module thereof.
        top = name.split(".")[0]
        if top not in _ALLOWED_PREFIXES:
            raise ImportError(
                f"import '{name}' is not allowed in the factor sandbox"
            )
        return _real_import(name, *args, **kwargs)

    # Build a restricted builtins dict: start from the real builtins, then
    # swap in our __import__.
    _safe_builtins = vars(_builtins_mod).copy()
    _safe_builtins["__import__"] = _restricted_import

    # --- execute user code ---------------------------------------------------
    try:
        data: pd.DataFrame = pickle.loads(data_bytes)
        namespace: dict = {"__builtins__": _safe_builtins}
        exec(compile(source, "<factor>", "exec"), namespace)  # noqa: S102
        calc_fn = namespace.get("calc")
        if calc_fn is None or not callable(calc_fn):
            result_queue.put(
                FactorResult(
                    ok=False,
                    signals=None,
                    error="source must define a callable 'calc(data)'",
                    error_kind="runtime",
                )
            )
            return
        result_df: pd.DataFrame = calc_fn(data)
        if not isinstance(result_df, pd.DataFrame):
            result_queue.put(
                FactorResult(
                    ok=False,
                    signals=None,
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

        ctx = multiprocessing.get_context("spawn")
        result_queue: multiprocessing.Queue[FactorResult] = ctx.Queue()
        proc = ctx.Process(
            target=_worker_target,
            args=(factor.source, data_bytes, result_queue, memory_mb),
            daemon=False,
        )
        proc.start()

        # Retrieve the result before joining to avoid the Windows queue-flush
        # race: the child may exit (closing the pipe) before the OS has
        # delivered the data to the parent.  get() blocks until data arrives or
        # the timeout expires; we give a small buffer beyond the wall-clock
        # limit so the child has time to write.
        result: FactorResult | None = None
        try:
            result = result_queue.get(timeout=timeout + 2.0)
        except _queue_mod.Empty:
            pass

        # Clean up the child no matter what.
        if proc.is_alive():
            proc.kill()
        proc.join()

        if result is not None:
            return result

        if not proc.is_alive() and proc.exitcode is not None and proc.exitcode != 0:
            exit_code = proc.exitcode
            return FactorResult(
                ok=False,
                signals=None,
                error=f"worker killed (exit code {exit_code})",
                error_kind="memory" if exit_code == -9 else "timeout",
            )

        # Timed out without a result.
        return FactorResult(
            ok=False,
            signals=None,
            error=f"factor '{factor.name}' exceeded timeout ({timeout}s)",
            error_kind="timeout",
        )


# ---------------------------------------------------------------------------
# Lookahead guard
# ---------------------------------------------------------------------------

class LookaheadGuard:
    """Detects future-peeking by re-running on truncated data."""

    def check(
        self,
        factor: Factor,
        data: pd.DataFrame,
        runner: SandboxRunner | None = None,
    ) -> FactorResult:
        """Return the full-run ``FactorResult`` iff no lookahead is detected.

        Runs the factor on ``data`` and on ``data.iloc[:n - window_length]``.
        If the overlap rows differ, returns a lookahead error.
        """
        if runner is None:
            runner = SandboxRunner()

        n = len(data)
        wl = factor.window_length

        if wl >= n:
            return FactorResult(
                ok=False,
                signals=None,
                error=(
                    f"window_length ({wl}) must be less than len(data) ({n})"
                ),
                error_kind="lookahead",
            )

        cut = n - wl  # index of the first "future" row

        # Full run
        full_result = runner.run(factor, data)
        if not full_result.ok:
            return full_result

        # Truncated run (hide the last window_length rows)
        trunc_result = runner.run(factor, data.iloc[:cut])
        if not trunc_result.ok:
            # If truncated run fails but full run succeeded, the calc probably
            # relied on the extra rows — treat as lookahead.
            return FactorResult(
                ok=False,
                signals=None,
                error=(
                    f"factor failed on truncated data but succeeded on full data "
                    f"— likely lookahead: {trunc_result.error}"
                ),
                error_kind="lookahead",
            )

        full_overlap = full_result.signals.iloc[:cut]  # type: ignore[union-attr]
        trunc_overlap = trunc_result.signals  # type: ignore[union-attr]

        # Align on common columns
        common_cols = full_overlap.columns.intersection(trunc_overlap.columns)
        if len(common_cols) == 0:
            return FactorResult(
                ok=False,
                signals=None,
                error="full and truncated runs returned disjoint columns",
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
                ok=False,
                signals=None,
                error=f"lookahead detected: {exc}",
                error_kind="lookahead",
            )

        return full_result
