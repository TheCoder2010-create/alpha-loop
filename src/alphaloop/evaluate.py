"""evaluate.py — Python wrapper around the qfactor CLI.

Converts in-memory pandas DataFrames to the long-format CSVs that qfactor
expects, invokes the binary in a subprocess, parses the JSON response, and
returns a typed EvalResult.

Public API
----------
evaluate(signal_df, close_df, cfg=None) -> EvalResult
    Run qfactor on a signal panel and a close-price panel.

EvalResult          Typed container for all qfactor output fields.
SliceResult         Metrics for one split (selection / validation / test).
EvaluatorConfig     Knobs for qfactor: folds, horizon, embargo, binary path.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_RUST_TARGET = _REPO_ROOT / "rust" / "target"

def _find_binary() -> Path:
    """Return the qfactor binary, preferring release over debug."""
    for profile in ("release", "debug"):
        for suffix in (".exe", ""):
            p = _RUST_TARGET / profile / f"qfactor{suffix}"
            if p.exists():
                return p
    raise FileNotFoundError(
        "qfactor binary not found. Build with:\n"
        "  cd rust && cargo build --release"
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class EvaluatorConfig:
    """Knobs forwarded to qfactor."""
    folds: int = 5
    # bench-v1 gates at a single horizon, h = 1.  h = 5 is descriptive only and
    # must not be used for admission.
    horizon_days: int = 1
    embargo_days: int = 5
    binary: Path = field(default_factory=_find_binary)
    timeout_seconds: float = 60.0
    pretty: bool = False


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class SliceResult:
    ic_mean: float
    ic_tstat: float
    rank_ic_mean: float
    rank_ic_tstat: float
    turnover_mean: float
    valid_ratio: float
    n_dates: int
    # Decay plain means
    decay_h1: float
    decay_h5: float
    decay_h10: float
    decay_h20: float
    # Newey-West t-stats for multi-day horizons
    nw_tstat_h5: float
    nw_tstat_h10: float
    nw_tstat_h20: float


@dataclass
class EvalResult:
    selection: SliceResult
    validation: SliceResult
    test: SliceResult | None
    # Fold-level aggregates
    ic_fold_mean: float
    ic_fold_std: float
    rank_ic_fold_mean: float
    rank_ic_fold_std: float
    n_folds: int
    # Raw JSON for downstream use
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# CSV serialisation helpers
# ---------------------------------------------------------------------------

def _to_signal_csv(signal_df: pd.DataFrame, path: Path) -> None:
    """Write a wide signal panel (index=dates, columns=assets) to long CSV."""
    # signal_df: DatetimeIndex or string index × asset columns
    rows = []
    for date_idx, date in enumerate(signal_df.index):
        date_str = str(date)[:10]  # keep YYYY-MM-DD
        for asset in signal_df.columns:
            val = signal_df.iloc[date_idx][asset]
            if pd.notna(val):
                rows.append(f"{date_str},{asset},{val:.8g}")
    path.write_text("date,asset,signal\n" + "\n".join(rows) + "\n")


def _to_prices_csv(close_df: pd.DataFrame, path: Path) -> None:
    """Write a wide close panel to long prices CSV."""
    rows = []
    for date_idx, date in enumerate(close_df.index):
        date_str = str(date)[:10]
        for asset in close_df.columns:
            val = close_df.iloc[date_idx][asset]
            if pd.notna(val):
                rows.append(f"{date_str},{asset},{val:.8g}")
    path.write_text("date,asset,price\n" + "\n".join(rows) + "\n")


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------

def _parse_slice(d: dict[str, Any]) -> SliceResult:
    decay = d.get("decay", {})
    dnw = d.get("decay_nw", {})
    return SliceResult(
        ic_mean=d.get("ic_mean", float("nan")),
        ic_tstat=d.get("ic_tstat", float("nan")),
        rank_ic_mean=d.get("rank_ic_mean", float("nan")),
        rank_ic_tstat=d.get("rank_ic_tstat", float("nan")),
        turnover_mean=d.get("turnover_mean", float("nan")),
        valid_ratio=d.get("valid_ratio", float("nan")),
        n_dates=d.get("n_dates", 0),
        decay_h1=decay.get("h1", float("nan")),
        decay_h5=decay.get("h5", float("nan")),
        decay_h10=decay.get("h10", float("nan")),
        decay_h20=decay.get("h20", float("nan")),
        nw_tstat_h5=dnw.get("h5", {}).get("nw_tstat", float("nan")),
        nw_tstat_h10=dnw.get("h10", {}).get("nw_tstat", float("nan")),
        nw_tstat_h20=dnw.get("h20", {}).get("nw_tstat", float("nan")),
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def evaluate(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    cfg: EvaluatorConfig | None = None,
) -> EvalResult:
    """Evaluate a signal panel using the qfactor CLI.

    Parameters
    ----------
    signal_df : wide DataFrame (index = dates, columns = assets)
                NaN entries are silently omitted from the CSV.
    close_df  : wide DataFrame of closing prices, same shape as signal_df.
    cfg       : evaluator configuration; uses defaults if None.

    Returns
    -------
    EvalResult with parsed metrics for selection, validation, and (if unlocked)
    test periods.

    Raises
    ------
    RuntimeError   if qfactor exits non-zero or returns unparseable output.
    FileNotFoundError  if the qfactor binary cannot be found.
    """
    if cfg is None:
        cfg = EvaluatorConfig()

    with tempfile.TemporaryDirectory(prefix="alphaloop_eval_") as tmpdir:
        tmp = Path(tmpdir)
        signal_path = tmp / "signal.csv"
        prices_path = tmp / "prices.csv"

        _to_signal_csv(signal_df, signal_path)
        _to_prices_csv(close_df, prices_path)

        cmd = [
            str(cfg.binary),
            "--signal", str(signal_path),
            "--prices", str(prices_path),
            "--folds", str(cfg.folds),
            "--horizon-days", str(cfg.horizon_days),
            "--embargo-days", str(cfg.embargo_days),
        ]
        if cfg.pretty:
            cmd.append("--pretty")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=cfg.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"qfactor timed out after {cfg.timeout_seconds}s"
            ) from exc

        if proc.returncode != 0:
            raise RuntimeError(
                f"qfactor exited with code {proc.returncode}.\n"
                f"stderr: {proc.stderr[:2000]}"
            )

        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"qfactor returned non-JSON output:\n{proc.stdout[:500]}"
            ) from exc

    selection = _parse_slice(data["selection"])
    validation = _parse_slice(data["validation"])
    test = _parse_slice(data["test"]) if data.get("test") else None

    return EvalResult(
        selection=selection,
        validation=validation,
        test=test,
        ic_fold_mean=data.get("ic_fold_mean", float("nan")),
        ic_fold_std=data.get("ic_fold_std", float("nan")),
        rank_ic_fold_mean=data.get("rank_ic_fold_mean", float("nan")),
        rank_ic_fold_std=data.get("rank_ic_fold_std", float("nan")),
        n_folds=data.get("n_folds", 0),
        raw=data,
    )
