"""tests/test_evaluate.py — Tests for src/alphaloop/evaluate.py and
experiments/naive_baseline.py helpers.

Coverage:
1. evaluate() returns a valid EvalResult with correct structure.
2. evaluate() with a signal correlated with future returns gives positive t-stat.
3. evaluate() with pure noise gives t-stat closer to zero (statistically).
4. CSV serialisation helpers produce correct long-format output.
5. BH FDR procedure: known rejection pattern.
6. p-value helper: known values.
7. Noise factor generation: diverse sources, computable signal.
8. Per-seed evaluation integration: records collected, oracle t-stats positive.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from alphaloop.evaluate import (
    EvaluatorConfig,
    EvalResult,
    _to_prices_csv,
    _to_signal_csv,
    evaluate,
)

# Helpers shared with naive_baseline
sys.path.insert(0, str(_REPO / "experiments"))
# Import from naive_baseline module
import importlib.util
_NB_SPEC = importlib.util.spec_from_file_location(
    "naive_baseline",
    _REPO / "experiments" / "naive_baseline.py",
)
_NB = importlib.util.module_from_spec(_NB_SPEC)  # type: ignore[arg-type]
_NB_SPEC.loader.exec_module(_NB)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_market(n: int = 150, a: int = 15, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (close_df, signal_df) with a small planted momentum signal."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    assets = [f"A{i:02d}" for i in range(a)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.standard_normal((n, a)) * 0.015, axis=0)),
        index=dates, columns=assets,
    )
    # Plant signal: 5-day momentum scaled down
    mom = close.pct_change(5)
    signal = mom.sub(mom.mean(axis=1), axis=0).div(mom.std(axis=1).replace(0, np.nan), axis=0)
    return close, signal


def _fast_cfg() -> EvaluatorConfig:
    return EvaluatorConfig(folds=3, horizon_days=5, embargo_days=1)


def test_default_gating_horizon_is_one() -> None:
    """bench-v1 gates at a single horizon, h = 1 (item 2)."""
    assert EvaluatorConfig().horizon_days == 1


# ---------------------------------------------------------------------------
# 1. evaluate() returns valid EvalResult structure
# ---------------------------------------------------------------------------

def test_evaluate_returns_eval_result() -> None:
    close, signal = _make_market()
    r = evaluate(signal, close, _fast_cfg())
    assert isinstance(r, EvalResult)
    assert math.isfinite(r.selection.ic_mean)
    assert math.isfinite(r.selection.ic_tstat)
    assert math.isfinite(r.validation.ic_tstat)
    assert r.n_folds >= 1
    assert r.test is None  # test period not unlocked


def test_evaluate_result_fields_populated() -> None:
    close, signal = _make_market()
    r = evaluate(signal, close, _fast_cfg())
    assert r.selection.n_dates > 0
    assert r.validation.n_dates > 0
    assert 0.0 <= r.selection.valid_ratio <= 1.0
    assert math.isfinite(r.ic_fold_mean) or r.n_folds < 2


def test_evaluate_selection_has_more_dates_than_validation() -> None:
    close, signal = _make_market(n=200)
    r = evaluate(signal, close, _fast_cfg())
    assert r.selection.n_dates > r.validation.n_dates


# ---------------------------------------------------------------------------
# 2. Planted momentum gives positive selection t-stat (over many runs)
# ---------------------------------------------------------------------------

def test_planted_momentum_positive_tstat() -> None:
    """Over 5 seeds, majority should have positive selection t-stat."""
    positive = 0
    for seed in range(5):
        close, signal = _make_market(n=200, a=20, seed=seed)
        r = evaluate(signal, close, _fast_cfg())
        if r.selection.ic_tstat > 0:
            positive += 1
    assert positive >= 3, f"only {positive}/5 seeds had positive t-stat for planted signal"


# ---------------------------------------------------------------------------
# 3. Pure noise gives t-stat near zero on average
# ---------------------------------------------------------------------------

def test_noise_signal_tstat_near_zero_on_average() -> None:
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2020-01-01", periods=200)
    assets = [f"A{i:02d}" for i in range(20)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.standard_normal((200, 20)) * 0.01, axis=0)),
        index=dates, columns=assets,
    )
    cfg = _fast_cfg()
    t_stats = []
    for i in range(5):
        noise_sig = pd.DataFrame(
            rng.standard_normal((200, 20)), index=dates, columns=assets
        )
        r = evaluate(noise_sig, close, cfg)
        t_stats.append(r.selection.ic_tstat)

    mean_t = np.nanmean(t_stats)
    assert abs(mean_t) < 2.0, f"noise mean |t| = {abs(mean_t):.2f} seems too high"


# ---------------------------------------------------------------------------
# 4. CSV serialisation helpers
# ---------------------------------------------------------------------------

def test_signal_csv_long_format(tmp_path: Path) -> None:
    dates = pd.bdate_range("2020-01-01", periods=3)
    assets = ["X", "Y"]
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], index=dates, columns=assets)
    p = tmp_path / "sig.csv"
    _to_signal_csv(df, p)
    content = p.read_text()
    lines = [l for l in content.strip().splitlines() if l]
    assert lines[0] == "date,asset,signal"
    # 3 dates × 2 assets = 6 data rows
    assert len(lines) == 7


def test_prices_csv_long_format(tmp_path: Path) -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    assets = ["A", "B"]
    df = pd.DataFrame([[100.0, 200.0], [101.0, 199.0]], index=dates, columns=assets)
    p = tmp_path / "prices.csv"
    _to_prices_csv(df, p)
    content = p.read_text()
    lines = [l for l in content.strip().splitlines() if l]
    assert lines[0] == "date,asset,price"
    assert len(lines) == 5  # header + 4 rows


def test_csv_nan_values_omitted(tmp_path: Path) -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    assets = ["A", "B"]
    df = pd.DataFrame([[1.0, float("nan")], [2.0, 3.0]], index=dates, columns=assets)
    p = tmp_path / "sig.csv"
    _to_signal_csv(df, p)
    content = p.read_text()
    lines = [l for l in content.strip().splitlines() if l]
    # Only 3 data rows (nan omitted)
    assert len(lines) == 4


# ---------------------------------------------------------------------------
# 5. BH FDR procedure
# ---------------------------------------------------------------------------

def test_bh_rejects_nothing_when_all_pvals_one() -> None:
    rejected = _NB._bh_reject([1.0, 1.0, 1.0], alpha=0.05)
    assert not any(rejected)


def test_bh_rejects_clearly_significant() -> None:
    # 10 factors: first 3 have tiny p-values, rest are 0.9
    pvals = [1e-10, 1e-8, 1e-6] + [0.9] * 7
    rejected = _NB._bh_reject(pvals, alpha=0.05)
    assert sum(rejected) >= 3
    # None of the 0.9 p-values should be rejected
    assert not any(rejected[3:])


def test_bh_controls_fdr_at_five_percent() -> None:
    """BH at α=0.05 on 1000 null p-values should reject ≤ ~5%."""
    rng = np.random.default_rng(7)
    # Uniform null p-values
    pvals = rng.uniform(0, 1, 1000).tolist()
    rejected = _NB._bh_reject(pvals, alpha=0.05)
    fdr = sum(rejected) / 1000
    # Under the null, expected FDR ≤ 0.05; empirically should be < 0.10
    assert fdr <= 0.10, f"BH rejected {fdr*100:.1f}% under pure null"


# ---------------------------------------------------------------------------
# 6. p-value helper
# ---------------------------------------------------------------------------

def test_pvalue_at_zero_tstat() -> None:
    p = _NB._tstat_to_pvalue(0.0)
    assert abs(p - 1.0) < 0.01


def test_pvalue_at_1_96() -> None:
    # 1.96 is the ~0.05 two-sided critical value
    p = _NB._tstat_to_pvalue(1.96)
    assert 0.03 < p < 0.07


def test_pvalue_decreases_with_larger_tstat() -> None:
    p1 = _NB._tstat_to_pvalue(1.0)
    p2 = _NB._tstat_to_pvalue(2.0)
    p3 = _NB._tstat_to_pvalue(3.0)
    assert p1 > p2 > p3


def test_pvalue_nan_tstat_returns_one() -> None:
    assert _NB._tstat_to_pvalue(float("nan")) == 1.0


# ---------------------------------------------------------------------------
# 7. Noise factor generation produces diverse, computable signals
# ---------------------------------------------------------------------------

def test_rand_source_produces_different_sources() -> None:
    sources = {_NB._rand_source(i) for i in range(10)}
    # At least 5 distinct sources from 10 seeds
    assert len(sources) >= 5


def test_rand_source_executes_successfully() -> None:
    from bench.market import generate, MarketConfig
    from bench.truth import _PanelView, _exec_factor, _normalise_signals

    md = generate(1, MarketConfig(n_assets=10, n_days=80))
    pv = _PanelView(md)
    successes = 0
    for i in range(20):
        src = _NB._rand_source(i)
        try:
            raw = _exec_factor(src, pv)
            sig = _normalise_signals(raw, md)
            if sig is not None and not sig.empty:
                successes += 1
        except Exception:
            pass
    assert successes >= 15, f"only {successes}/20 noise sources executed successfully"


# ---------------------------------------------------------------------------
# 8. Per-seed integration: oracle t-stats positive on average
# ---------------------------------------------------------------------------

def test_oracle_factors_have_positive_tstat_in_records() -> None:
    """Over 3 seeds, strong oracle should average positive selection t-stat."""
    from bench.market import generate, MarketConfig

    cfg = MarketConfig(n_assets=20, n_days=250)
    seeds = [3, 5, 7]
    t_stats = []
    for seed in seeds:
        generate(seed, cfg)  # ensure manifest exists
        records = _NB._run_one_seed(seed, n_noise=5)
        for rec in records:
            if rec.oracle_signal == "strong":
                t_stats.append(rec.sel_ic_tstat)

    assert len(t_stats) >= 2, "not enough strong oracle records"
    mean_t = np.nanmean(t_stats)
    assert mean_t > 0, f"strong oracle mean t-stat = {mean_t:.4f} should be positive"


def test_noise_records_have_finite_tstats() -> None:
    from bench.market import generate, MarketConfig

    cfg = MarketConfig(n_assets=15, n_days=180)
    generate(2, cfg)
    records = _NB._run_one_seed(2, n_noise=10)
    noise_records = [r for r in records if not r.is_oracle]
    assert len(noise_records) >= 5
    t_finite = [r for r in noise_records if math.isfinite(r.sel_ic_tstat)]
    assert len(t_finite) >= len(noise_records) // 2
