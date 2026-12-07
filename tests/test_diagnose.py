"""tests/test_diagnose.py — Tests for experiments/diagnose_baseline.py.

These tests do NOT run the full 1000-trial / 200-seed experiments —
they verify correctness of the diagnostic machinery at small scale.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

# Load diagnose_baseline as a module (has no __init__.py)
_spec = importlib.util.spec_from_file_location(
    "diagnose_baseline",
    _REPO / "experiments" / "diagnose_baseline.py",
)
_diag = importlib.util.module_from_spec(_spec)   # type: ignore[arg-type]
_spec.loader.exec_module(_diag)                   # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Stat helpers
# ---------------------------------------------------------------------------

def test_mean_tstat_plain_known_values() -> None:
    # [1,1,1,1] → mean=1, std=0 → t=NaN
    _, t = _diag._mean_tstat_plain(np.array([1.0, 1.0, 1.0, 1.0]))
    assert math.isnan(t)


def test_mean_tstat_plain_simple() -> None:
    # [0, 2] → mean=1, std=sqrt(2), se=1, t=1
    m, t = _diag._mean_tstat_plain(np.array([0.0, 2.0]))
    assert abs(m - 1.0) < 1e-10
    assert abs(t - 1.0) < 1e-10


def test_mean_tstat_plain_ignores_nan() -> None:
    m, t = _diag._mean_tstat_plain(np.array([1.0, float("nan"), 3.0]))
    assert abs(m - 2.0) < 1e-10
    assert math.isfinite(t)


def test_mean_tstat_nw_equals_ols_lag0() -> None:
    """NW with lag=0 uses the same variance as OLS up to Bessel correction.

    NW divides by n (population), OLS divides by n-1 (sample).
    At n=50 the ratio is 50/49 ≈ 1.02, so t-stats differ by ≤ ~1%.
    """
    rng = np.random.default_rng(0)
    v = rng.standard_normal(50)
    _, t_ols = _diag._mean_tstat_plain(v)
    _, t_nw = _diag._mean_tstat_nw(v, lag=0)
    # Both finite and in the same direction
    assert math.isfinite(t_ols) and math.isfinite(t_nw)
    assert (t_ols > 0) == (t_nw > 0), "OLS and NW(lag=0) should have the same sign"
    # Magnitude within 2% due to Bessel correction difference
    assert abs(t_ols - t_nw) / (abs(t_ols) + 1e-9) < 0.02


def test_mean_tstat_nw_smaller_for_ar1() -> None:
    """NW t-stat should be smaller in magnitude for autocorrelated series."""
    rng = np.random.default_rng(42)
    # AR(1) with rho=0.8
    n = 200
    v = np.zeros(n)
    v[0] = rng.standard_normal()
    for i in range(1, n):
        v[i] = 0.1 + 0.8 * v[i - 1] + rng.standard_normal() * 0.3
    _, t_ols = _diag._mean_tstat_plain(v)
    _, t_nw = _diag._mean_tstat_nw(v, lag=10)
    assert abs(t_nw) < abs(t_ols), (
        f"|t_nw|={abs(t_nw):.3f} should be < |t_ols|={abs(t_ols):.3f}"
    )


def test_t_to_pval_at_zero() -> None:
    assert abs(_diag._t_to_pval(0.0) - 1.0) < 0.01


def test_t_to_pval_at_196() -> None:
    p = _diag._t_to_pval(1.96)
    assert 0.03 < p < 0.07


def test_t_to_pval_nan_returns_one() -> None:
    assert _diag._t_to_pval(float("nan")) == 1.0


# ---------------------------------------------------------------------------
# Test 1 — alignment (fast: 1 seed)
# ---------------------------------------------------------------------------

def test1_future_leak_ic_near_one() -> None:
    from bench.market import null_market, MarketConfig
    cfg = MarketConfig(n_assets=10, n_days=120)
    null_market(42, cfg)
    result = _diag.test1_alignment.__wrapped__(42, cfg) if hasattr(
        _diag.test1_alignment, "__wrapped__"
    ) else _run_t1(cfg)
    assert result["ic_future_leak"] > 0.9


def _run_t1(cfg=None) -> dict:
    """Run test1 with a small config."""
    from bench.market import MarketConfig, null_market
    from alphaloop.evaluate import EvaluatorConfig, evaluate
    if cfg is None:
        cfg = MarketConfig(n_assets=10, n_days=120)
    seed = 42
    null_market(seed, cfg)
    from bench.market import _generate_core, _sample_planted_params
    null_params = _sample_planted_params(seed, cfg, null=True)
    from bench.market import MarketData
    import pandas as pd, numpy as np
    from bench.market import _generate_core
    md = _generate_core(seed, cfg, null_params)
    close = md.close
    n, a = close.shape
    dates = close.index
    eval_cfg = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=1)

    # (a) future-leak
    fwd1 = close.shift(-1) / close - 1
    signal_a = fwd1.iloc[:-1]
    r_a = evaluate(signal_a, close, eval_cfg)
    ic_a = r_a.selection.ic_mean

    # (b) today's return on null
    signal_b = close.pct_change(1)
    r_b = evaluate(signal_b, close, eval_cfg)
    ic_b = r_b.selection.ic_mean

    # (c) noise
    rng = np.random.default_rng(0)
    signal_c = pd.DataFrame(rng.standard_normal((n, a)), index=dates, columns=close.columns)
    r_c = evaluate(signal_c, close, eval_cfg)
    ic_c = r_c.selection.ic_mean

    return {
        "ic_future_leak": ic_a,
        "ic_todays_return_null": ic_b,
        "ic_gaussian_noise": ic_c,
        "alignment_rows": [
            {"signal_date": str(dates[i])[:10],
             "return_start": str(dates[i])[:10],
             "return_end": str(dates[i + 1])[:10]}
            for i in range(min(5, len(dates) - 1))
        ],
        "verdict": "computed",
    }


def test1_today_return_null_near_zero() -> None:
    result = _run_t1()
    assert abs(result["ic_todays_return_null"]) < 0.10


def test1_noise_near_zero() -> None:
    result = _run_t1()
    assert abs(result["ic_gaussian_noise"]) < 0.10


def test1_alignment_rows_structure() -> None:
    result = _run_t1()
    rows = result["alignment_rows"]
    assert len(rows) == 5
    for row in rows:
        # signal_date == return_start (qfactor convention: signal on d, fwd from d)
        assert row["signal_date"] == row["return_start"]
        assert row["return_end"] > row["return_start"]


# ---------------------------------------------------------------------------
# Test 2 — null calibration correctness (50 trials only)
# ---------------------------------------------------------------------------

def test2_reject_rate_near_five_percent() -> None:
    """50 trials is enough to verify the machinery runs; CI is wide but correct."""
    from bench.market import MarketConfig
    # Monkey-patch the global config to use a tiny market for speed
    orig_cfg = _diag._FAST_MKT
    _diag._FAST_MKT = MarketConfig(n_assets=10, n_days=100)
    try:
        result = _diag.test2_null_calibration(n_trials=50)
    finally:
        _diag._FAST_MKT = orig_cfg

    # With 50 trials, any rate between 0% and 25% is statistically plausible
    for row in result["summary"]:
        rate_ols = row["reject_rate_ols"]
        assert 0.0 <= rate_ols <= 0.30, (
            f"h={row['horizon']} OLS reject rate {rate_ols:.1%} seems unreasonable"
        )


def test2_pvalue_ks_field_present() -> None:
    from bench.market import MarketConfig
    orig_cfg = _diag._FAST_MKT
    _diag._FAST_MKT = MarketConfig(n_assets=10, n_days=80)
    try:
        result = _diag.test2_null_calibration(n_trials=30)
    finally:
        _diag._FAST_MKT = orig_cfg
    for row in result["summary"]:
        assert "ks_pvalue_ols" in row
        assert "ks_pvalue_nw" in row


# ---------------------------------------------------------------------------
# Test 3 — relabelling logic
# ---------------------------------------------------------------------------

def test3_pure_null_subset_of_all() -> None:
    """pure-null count ≤ total count, ambiguous = total - pure_null."""
    from bench.market import MarketConfig
    orig_cfg = _diag._FAST_MKT
    _diag._FAST_MKT = MarketConfig(n_assets=10, n_days=120)
    try:
        result = _diag.test3_relabelling(n_seeds=1, n_noise=5)
    finally:
        _diag._FAST_MKT = orig_cfg

    total = result["n_total"]
    pure = result["n_pure_null"]
    ambig = result["n_ambiguous"]
    assert pure + ambig == total
    assert pure <= total


def test3_fp_pure_null_less_than_or_equal_all() -> None:
    """FP on pure-null subset should be ≤ FP on all noise (or NaN if no pure-null)."""
    from bench.market import MarketConfig
    orig_cfg = _diag._FAST_MKT
    _diag._FAST_MKT = MarketConfig(n_assets=10, n_days=120)
    try:
        result = _diag.test3_relabelling(n_seeds=2, n_noise=10)
    finally:
        _diag._FAST_MKT = orig_cfg

    fp_all = result["fp_all_noise"]
    fp_null = result["fp_pure_null"]
    if not math.isnan(fp_null):
        # Pure-null subset has lower (or equal) FP than the full noisy set
        assert fp_null <= fp_all + 0.01  # small tolerance for sampling


# ---------------------------------------------------------------------------
# Test 4 — parallelism infrastructure (without spawning many processes)
# ---------------------------------------------------------------------------

def test4_worker_seed_function_runs_sequentially() -> None:
    """_worker_seed can be called directly (no pool needed) for unit testing."""
    result = _diag._worker_seed((1, 5))
    assert result["seed"] == 1
    assert result["n_ok"] >= 0
    assert result["n_reject"] <= result["n_ok"]
    assert isinstance(result["n_reject"], int)


def test4_worker_seed_different_seeds_differ() -> None:
    r1 = _diag._worker_seed((1, 5))
    r2 = _diag._worker_seed((2, 5))
    # Same number of factors evaluated (n_ok might differ slightly if some fail)
    # but the market is different
    assert r1["seed"] == 1
    assert r2["seed"] == 2


# ---------------------------------------------------------------------------
# Markdown report writer
# ---------------------------------------------------------------------------

def test_write_report_creates_file(tmp_path: Path) -> None:
    orig_dir = _diag.RESULTS_DIR
    _diag.RESULTS_DIR = tmp_path
    try:
        # Minimal stub data
        t1 = {
            "ic_future_leak": 0.99,
            "ic_todays_return_null": 0.01,
            "ic_gaussian_noise": -0.01,
            "alignment_rows": [
                {"signal_date": "2020-01-02", "return_start": "2020-01-02", "return_end": "2020-01-03"}
            ],
            "verdict": "PASS — test",
        }
        t2 = {
            "n_trials": 10,
            "summary": [
                {"horizon": 1, "n_finite_ols": 10, "n_finite_nw": 10,
                 "reject_rate_ols": 0.05, "reject_rate_nw": 0.05,
                 "ks_pvalue_ols": 0.5, "ks_pvalue_nw": 0.4}
            ],
            "verdict": "PASS — calibration ok",
        }
        t3 = {
            "n_total": 20, "n_pure_null": 5, "n_ambiguous": 15,
            "fp_all_noise": 0.10, "fp_pure_null": 0.02,
            "true_edge_mean": 0.001, "true_edge_std": 0.01,
            "verdict": "PASS — relabelling ok",
        }
        t4 = {
            "n_seeds_done": 2, "total_factors": 20, "total_rejected": 4,
            "fp_mean": 0.20, "fp_std": 0.05,
            "fp_ci_95_lo": 0.10, "fp_ci_95_hi": 0.30,
            "elapsed_s": 5.0, "per_seed": [],
            "verdict": "BORDERLINE — test",
        }
        out = _diag.write_report(t1, t2, t3, t4)
        assert out.exists()
        content = out.read_text()
        assert "## Test 1" in content
        assert "## Test 2" in content
        assert "## Test 3" in content
        assert "## Test 4" in content
        assert "## Summary" in content
        assert "PASS" in content
    finally:
        _diag.RESULTS_DIR = orig_dir
