"""experiments/naive_baseline.py
=================================
Naive multiple-testing baseline for quantitative factor research.

Experiment
----------
For each of N_SEEDS markets:

  1. Generate 200 random noise factors (random lookbacks + feature
     combinations from OHLCV).
  2. Add the 4 oracle factors (strong / weak / interaction / decaying).
  3. Evaluate every factor via qfactor (Python wrapper in evaluate.py).
  4. Apply three selection rules:

     Rule 0 — naive: |t_sel| > 2.0
     Rule 1 — Benjamini-Hochberg FDR at 5% on SELECTION t-stats.
     Rule 2 — BH FDR at 5% on SELECTION t-stats, then require
               |t_val| > 1.65 on the VALIDATION split.

  5. Report:
     - Noise false-positive rate under each rule.
     - Oracle recall (fraction of oracles selected) under each rule.

Outputs
-------
  experiments/results/naive_baseline.json  — machine-readable results
  stdout                                   — ASCII table

Usage
-----
  python experiments/naive_baseline.py [--seeds N] [--noise N] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup — allow running from repo root or experiments/
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from alphaloop.evaluate import EvaluatorConfig, EvalResult, evaluate  # noqa: E402
from bench.market import MarketConfig, generate                        # noqa: E402
from bench.oracles import SIGNAL_NAMES, oracle_source                 # noqa: E402

# ---------------------------------------------------------------------------
# Experiment constants (overridable via CLI)
# ---------------------------------------------------------------------------
N_SEEDS = 20
N_NOISE = 200
RESULTS_DIR = _REPO / "experiments" / "results"

NAIVE_T_THRESHOLD = 2.0
FDR_ALPHA = 0.05
VAL_T_THRESHOLD = 1.65

MARKET_CFG = MarketConfig(n_assets=30, n_days=400)
EVAL_CFG = EvaluatorConfig(folds=4, horizon_days=5, embargo_days=2)

# ---------------------------------------------------------------------------
# Random noise factor generator
# ---------------------------------------------------------------------------

def _rand_source(factor_seed: int) -> str:
    """Generate a random OHLCV-based factor source string.

    Randomly picks from: momentum, mean-reversion, volume, vol-ratio,
    ATR-normalised move, Bollinger, RSI-like — all from past data only.
    Uses `factor_seed` for reproducibility; no LLM.
    """
    rng = np.random.default_rng(factor_seed)

    # Choose feature type
    kind = int(rng.integers(0, 7))
    lookback = int(rng.integers(2, 30))
    lookback2 = int(rng.integers(2, 20))
    sign = int(rng.choice([1, -1]))
    eps = 1e-9

    if kind == 0:
        # Momentum: pct_change(lookback)
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    c = data["close"]
    s = c.pct_change({lookback}) * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif kind == 1:
        # Mean-reversion: -(close - rolling_mean) / rolling_std
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    c = data["close"]
    mu = c.rolling({lookback}).mean()
    sd = c.rolling({lookback}).std().replace(0, np.nan)
    s = (c - mu) / sd * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif kind == 2:
        # Volume spike z-score
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    v = data["volume"]
    lv = np.log(v + 1)
    mu = lv.rolling({lookback}).mean()
    sd = lv.rolling({lookback}).std().replace(0, np.nan)
    s = (lv - mu) / sd * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif kind == 3:
        # Volatility ratio: short / long rolling std
        lb2 = max(lookback * 2, lookback2 + 1)
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    r = data["close"].pct_change(1)
    vs = r.rolling({lookback}).std()
    vl = r.rolling({lb2}).std().replace(0, np.nan)
    s = (vs / vl - 1.0) * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif kind == 4:
        # ATR-normalised price deviation
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    hi, lo, cl = data["high"], data["low"], data["close"]
    atr = (hi - lo).rolling({lookback}).mean().replace(0, np.nan)
    mu = cl.rolling({lookback}).mean()
    s = (cl - mu) / atr * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif kind == 5:
        # Momentum interaction with vol regime
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    c = data["close"]
    mom = c.pct_change({lookback})
    vol = c.pct_change(1).rolling({lookback2}).std()
    med = vol.median(axis=1)
    regime = (vol.gt(med, axis=0)).astype(float)
    s = mom * regime * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    else:
        # RSI-style: ratio of up-days to total days
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    r = data["close"].pct_change(1)
    up = (r > 0).astype(float).rolling({lookback}).mean()
    s = (up - 0.5) * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""


def _compute_signal(source: str, md: "Any") -> pd.DataFrame | None:
    """Execute a factor source and return the signal panel, or None on failure."""
    from bench.truth import _PanelView, _exec_factor, _normalise_signals
    pv = _PanelView(md)
    try:
        raw = _exec_factor(source, pv)
        return _normalise_signals(raw, md)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# BH FDR procedure
# ---------------------------------------------------------------------------

def _tstat_to_pvalue(t: float) -> float:
    """Two-sided p-value from a t-stat using the normal approximation."""
    if not math.isfinite(t):
        return 1.0
    # Normal approximation (conservative for large T, fine for our n_dates ~ 300)
    from scipy.stats import norm
    return float(2.0 * norm.sf(abs(t)))


def _bh_reject(pvalues: list[float], alpha: float = FDR_ALPHA) -> list[bool]:
    """Benjamini-Hochberg procedure. Returns a boolean mask of rejections."""
    n = len(pvalues)
    if n == 0:
        return []
    # Sort by p-value, track original indices
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    rejected = [False] * n
    last_reject = -1
    for rank, (orig_idx, p) in enumerate(indexed):
        threshold = (rank + 1) / n * alpha
        if p <= threshold:
            last_reject = rank
    for rank in range(last_reject + 1):
        orig_idx = indexed[rank][0]
        rejected[orig_idx] = True
    return rejected


# ---------------------------------------------------------------------------
# Per-seed worker
# ---------------------------------------------------------------------------

@dataclass
class FactorRecord:
    name: str
    is_oracle: bool
    oracle_signal: str  # "" for noise
    sel_ic_tstat: float
    val_ic_tstat: float
    sel_pvalue: float


def _run_one_seed(seed: int, n_noise: int) -> list[FactorRecord]:
    """Generate market, evaluate all factors, return records."""
    md = generate(seed, MARKET_CFG)
    close_df = md.close

    records: list[FactorRecord] = []

    # --- Oracle factors ---
    for sig_name in SIGNAL_NAMES:
        src = oracle_source(sig_name, seed)
        signal_df = _compute_signal(src, md)
        if signal_df is None:
            continue
        try:
            result = evaluate(signal_df, close_df, EVAL_CFG)
        except Exception:  # noqa: BLE001
            continue
        t_sel = result.selection.ic_tstat
        t_val = result.validation.ic_tstat
        records.append(FactorRecord(
            name=f"oracle_{sig_name}",
            is_oracle=True,
            oracle_signal=sig_name,
            sel_ic_tstat=t_sel,
            val_ic_tstat=t_val,
            sel_pvalue=_tstat_to_pvalue(t_sel),
        ))

    # --- Noise factors ---
    for i in range(n_noise):
        factor_seed = seed * 100_000 + i
        src = _rand_source(factor_seed)
        signal_df = _compute_signal(src, md)
        if signal_df is None:
            continue
        try:
            result = evaluate(signal_df, close_df, EVAL_CFG)
        except Exception:  # noqa: BLE001
            continue
        t_sel = result.selection.ic_tstat
        t_val = result.validation.ic_tstat
        records.append(FactorRecord(
            name=f"noise_{i}",
            is_oracle=False,
            oracle_signal="",
            sel_ic_tstat=t_sel,
            val_ic_tstat=t_val,
            sel_pvalue=_tstat_to_pvalue(t_sel),
        ))

    return records


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

@dataclass
class SeedResult:
    seed: int
    n_noise_evaluated: int
    n_oracle_evaluated: int
    # Rule 0: |t_sel| > 2
    noise_fp_rule0: float   # fraction of noise factors selected
    oracle_recall_rule0: float
    # Rule 1: BH FDR on selection t-stats
    noise_fp_rule1: float
    oracle_recall_rule1: float
    # Rule 2: BH FDR on selection, then |t_val| > 1.65
    noise_fp_rule2: float
    oracle_recall_rule2: float


def _apply_rules(records: list[FactorRecord]) -> SeedResult | None:
    if not records:
        return None

    # Separate oracle and noise.
    noise = [r for r in records if not r.is_oracle]
    oracles = [r for r in records if r.is_oracle]

    n_noise = len(noise)
    n_oracle = len(oracles)

    if n_noise == 0 or n_oracle == 0:
        return None

    # Collect p-values for BH (all factors together — realistic multiple-testing setup)
    pvals = [r.sel_pvalue for r in records]
    bh_rejected = _bh_reject(pvals, FDR_ALPHA)
    bh_map = {i: bh_rejected[i] for i in range(len(records))}

    # Build index maps
    noise_indices = [i for i, r in enumerate(records) if not r.is_oracle]
    oracle_indices = [i for i, r in enumerate(records) if r.is_oracle]

    # --- Rule 0: |t_sel| > 2 ---
    r0_noise = [i for i in noise_indices if abs(records[i].sel_ic_tstat) > NAIVE_T_THRESHOLD]
    r0_oracle = [i for i in oracle_indices if abs(records[i].sel_ic_tstat) > NAIVE_T_THRESHOLD]

    # --- Rule 1: BH FDR on selection ---
    r1_noise = [i for i in noise_indices if bh_map[i]]
    r1_oracle = [i for i in oracle_indices if bh_map[i]]

    # --- Rule 2: BH on selection AND |t_val| > 1.65 ---
    r2_noise = [i for i in r1_noise if abs(records[i].val_ic_tstat) > VAL_T_THRESHOLD]
    r2_oracle = [i for i in r1_oracle if abs(records[i].val_ic_tstat) > VAL_T_THRESHOLD]

    return SeedResult(
        seed=records[0].name,  # placeholder; filled by caller
        n_noise_evaluated=n_noise,
        n_oracle_evaluated=n_oracle,
        noise_fp_rule0=len(r0_noise) / n_noise,
        oracle_recall_rule0=len(r0_oracle) / n_oracle,
        noise_fp_rule1=len(r1_noise) / n_noise,
        oracle_recall_rule1=len(r1_oracle) / n_oracle,
        noise_fp_rule2=len(r2_noise) / n_noise,
        oracle_recall_rule2=len(r2_oracle) / n_oracle,
    )


# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------

def _print_table(seed_results: list[dict[str, Any]], agg: dict[str, Any]) -> None:
    header = (
        f"{'Seed':>6}  {'NNoise':>6}  {'NOrc':>5}  "
        f"{'FP0%':>6}  {'Rec0%':>6}  "
        f"{'FP1%':>6}  {'Rec1%':>6}  "
        f"{'FP2%':>6}  {'Rec2%':>6}"
    )
    sep = "-" * len(header)
    print()
    print("Naive Baseline — Rule Comparison Across Seeds")
    print(sep)
    print(header)
    print(sep)
    for sr in seed_results:
        print(
            f"{sr['seed']:>6}  {sr['n_noise']:>6}  {sr['n_oracle']:>5}  "
            f"{sr['fp_rule0'] * 100:>6.1f}  {sr['recall_rule0'] * 100:>6.1f}  "
            f"{sr['fp_rule1'] * 100:>6.1f}  {sr['recall_rule1'] * 100:>6.1f}  "
            f"{sr['fp_rule2'] * 100:>6.1f}  {sr['recall_rule2'] * 100:>6.1f}"
        )
    print(sep)
    print(
        f"{'MEAN':>6}  {agg['mean_n_noise']:>6.0f}  {agg['mean_n_oracle']:>5.0f}  "
        f"{agg['mean_fp_rule0'] * 100:>6.1f}  {agg['mean_recall_rule0'] * 100:>6.1f}  "
        f"{agg['mean_fp_rule1'] * 100:>6.1f}  {agg['mean_recall_rule1'] * 100:>6.1f}  "
        f"{agg['mean_fp_rule2'] * 100:>6.1f}  {agg['mean_recall_rule2'] * 100:>6.1f}"
    )
    print(sep)
    print()
    print("Rules:")
    print(f"  Rule 0 (naive):  |t_selection| > {NAIVE_T_THRESHOLD}")
    print(f"  Rule 1 (BH FDR): Benjamini-Hochberg at α={FDR_ALPHA}")
    print(f"  Rule 2 (BH+val): Rule 1 AND |t_validation| > {VAL_T_THRESHOLD}")
    print()
    print("Columns: FP% = noise false-positive rate, Rec% = oracle recall")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(n_seeds: int = N_SEEDS, n_noise: int = N_NOISE, workers: int = 1) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    seeds = list(range(1, n_seeds + 1))
    seed_rows: list[dict[str, Any]] = []
    all_records: dict[int, list[FactorRecord]] = {}

    t0 = time.perf_counter()

    for idx, seed in enumerate(seeds):
        print(f"  seed {seed:3d}/{seeds[-1]} ...", end="", flush=True)
        t_seed = time.perf_counter()
        records = _run_one_seed(seed, n_noise)
        all_records[seed] = records
        elapsed = time.perf_counter() - t_seed
        print(f" {len(records)} factors  ({elapsed:.1f}s)")

    total_elapsed = time.perf_counter() - t0
    print(f"\nTotal evaluation time: {total_elapsed:.1f}s")

    # Build per-seed result rows.
    for seed in seeds:
        records = all_records[seed]
        if not records:
            continue

        noise = [r for r in records if not r.is_oracle]
        oracles = [r for r in records if r.is_oracle]
        if not noise or not oracles:
            continue

        pvals = [r.sel_pvalue for r in records]
        bh_rejected = _bh_reject(pvals, FDR_ALPHA)

        noise_idx = [i for i, r in enumerate(records) if not r.is_oracle]
        oracle_idx = [i for i, r in enumerate(records) if r.is_oracle]

        def _fp(indices: list[int]) -> float:
            return len(indices) / len(noise_idx) if noise_idx else 0.0

        def _recall(indices: list[int]) -> float:
            return len(indices) / len(oracle_idx) if oracle_idx else 0.0

        r0_n = [i for i in noise_idx if abs(records[i].sel_ic_tstat) > NAIVE_T_THRESHOLD]
        r0_o = [i for i in oracle_idx if abs(records[i].sel_ic_tstat) > NAIVE_T_THRESHOLD]
        r1_n = [i for i in noise_idx if bh_rejected[i]]
        r1_o = [i for i in oracle_idx if bh_rejected[i]]
        r2_n = [i for i in r1_n if abs(records[i].val_ic_tstat) > VAL_T_THRESHOLD]
        r2_o = [i for i in r1_o if abs(records[i].val_ic_tstat) > VAL_T_THRESHOLD]

        seed_rows.append({
            "seed": seed,
            "n_noise": len(noise_idx),
            "n_oracle": len(oracle_idx),
            "fp_rule0": _fp(r0_n),
            "recall_rule0": _recall(r0_o),
            "fp_rule1": _fp(r1_n),
            "recall_rule1": _recall(r1_o),
            "fp_rule2": _fp(r2_n),
            "recall_rule2": _recall(r2_o),
            # Per-oracle t-stats for drill-down
            "oracle_details": [
                {
                    "name": records[i].oracle_signal,
                    "sel_t": records[i].sel_ic_tstat,
                    "val_t": records[i].val_ic_tstat,
                }
                for i in oracle_idx
            ],
        })

    # Aggregate.
    def _mean(key: str) -> float:
        vals = [r[key] for r in seed_rows if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else float("nan")

    agg = {
        "mean_n_noise": _mean("n_noise"),
        "mean_n_oracle": _mean("n_oracle"),
        "mean_fp_rule0": _mean("fp_rule0"),
        "mean_recall_rule0": _mean("recall_rule0"),
        "mean_fp_rule1": _mean("fp_rule1"),
        "mean_recall_rule1": _mean("recall_rule1"),
        "mean_fp_rule2": _mean("fp_rule2"),
        "mean_recall_rule2": _mean("recall_rule2"),
        "std_fp_rule0": float(np.std([r["fp_rule0"] for r in seed_rows])),
        "std_recall_rule0": float(np.std([r["recall_rule0"] for r in seed_rows])),
        "std_fp_rule1": float(np.std([r["fp_rule1"] for r in seed_rows])),
        "std_recall_rule1": float(np.std([r["recall_rule1"] for r in seed_rows])),
        "std_fp_rule2": float(np.std([r["fp_rule2"] for r in seed_rows])),
        "std_recall_rule2": float(np.std([r["recall_rule2"] for r in seed_rows])),
        "n_seeds_completed": len(seed_rows),
        "total_elapsed_seconds": total_elapsed,
    }

    output = {
        "config": {
            "n_seeds": n_seeds,
            "n_noise_per_seed": n_noise,
            "n_oracle_signals": len(SIGNAL_NAMES),
            "market_cfg": {
                "n_assets": MARKET_CFG.n_assets,
                "n_days": MARKET_CFG.n_days,
            },
            "eval_cfg": {
                "folds": EVAL_CFG.folds,
                "horizon_days": EVAL_CFG.horizon_days,
                "embargo_days": EVAL_CFG.embargo_days,
            },
            "rules": {
                "naive_t_threshold": NAIVE_T_THRESHOLD,
                "fdr_alpha": FDR_ALPHA,
                "val_t_threshold": VAL_T_THRESHOLD,
            },
        },
        "aggregate": agg,
        "per_seed": seed_rows,
    }

    out_path = RESULTS_DIR / "naive_baseline.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"Results written to {out_path}")

    _print_table(seed_rows, agg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Naive multiple-testing baseline")
    parser.add_argument("--seeds", type=int, default=N_SEEDS, help="Number of seeds")
    parser.add_argument("--noise", type=int, default=N_NOISE, help="Noise factors per seed")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (unused, reserved)")
    args = parser.parse_args()
    main(n_seeds=args.seeds, n_noise=args.noise, workers=args.workers)
