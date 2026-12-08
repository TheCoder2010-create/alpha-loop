"""experiments/diagnose_baseline_2.py
========================================
Five diagnostic tests targeting the acceptance criteria for the naive baseline.

No evaluator or benchmark code is modified here — this is pure diagnosis.

Tests
-----
A  Null-market FP: run the same 250 OHLCV factors (Rules 0/1/2) on the NULL
   market, 10 seeds. Cluster-by-seed CI. Pass: Rule 0 FP in [3 %, 8 %]
   with a CI that includes 5 %.

B  Autocorrelated null signals: rolling-mean of iid noise (windows 5/10/20)
   evaluated at horizons 1/5/10/20, OLS and NW (lags h and 2h), 2000 sims.
   Pass: NW FP in [3.5 %, 6.5 %] at every (window, horizon) combo.

C  Three-way breakdown of the 240 ambiguous factors from diagnose_baseline:
   group 1 — oracle corr ≥ 0.3
   group 2 — true_edge clearly > 0 AND oracle corr < 0.3
   group 3 — tiny edge (true_edge ≤ noise floor)
   For group 2, list top-20 by true_edge with feature family and lookback.

D  Generator audit: 2000 generic factors on the NULL market, 5 seeds.
   Report family-level mean IC. Flag any family with |mean IC| > 0.005
   (consistent edge on a null market → unplanted structure).

E  Small-n honesty: for every rate in A–D computed from < 50 items, print
   the item count and an exact Clopper-Pearson 95 % CI.

Outputs
-------
  experiments/results/diagnosis2.md   — tables + one-line verdicts
  experiments/results/diagnosis2.json — machine-readable data
"""
from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from alphaloop.evaluate import EvaluatorConfig, evaluate                        # noqa: E402
from bench.market import (MarketConfig, MarketData,                             # noqa: E402
                           _generate_core, _sample_planted_params,
                           generate, null_market)
from bench.oracles import SIGNAL_NAMES, oracle_source                          # noqa: E402
from bench.truth import (_PanelView, _exec_factor,                             # noqa: E402
                          _normalise_signals, compute_ic_series, true_edge)

RESULTS_DIR = _REPO / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── load naive_baseline helpers ───────────────────────────────────────────────
_nb_spec = importlib.util.spec_from_file_location(
    "naive_baseline", _REPO / "experiments" / "naive_baseline.py"
)
_nb = importlib.util.module_from_spec(_nb_spec)        # type: ignore[arg-type]
_nb_spec.loader.exec_module(_nb)                       # type: ignore[union-attr]

# Re-export so worker processes can import directly
_rand_source = _nb._rand_source
_bh_reject   = _nb._bh_reject
_tstat_to_pvalue = _nb._tstat_to_pvalue

# ── shared configs ────────────────────────────────────────────────────────────
_MKT_CFG  = MarketConfig(n_assets=20, n_days=300)
_EVAL_CFG = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)
FDR_ALPHA = 0.05
NAIVE_T   = 2.0
VAL_T     = 1.65

# ── statistics helpers ────────────────────────────────────────────────────────

def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson 95 % CI for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def _small_n_note(k: int, n: int, label: str = "") -> str:
    """Return a string with count + CP CI when n < 50."""
    if n >= 50:
        return ""
    lo, hi = _clopper_pearson(k, n)
    tag = f" [{label}]" if label else ""
    return f"  ⚠ n={n}{tag}: Clopper-Pearson 95% CI [{lo:.1%}, {hi:.1%}]"


def _mean_tstat_plain(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    m = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(len(v)))
    return m, (m / se if se > 0 else float("nan"))


def _mean_tstat_nw(v: np.ndarray, lag: int) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    n = len(v)
    if n < lag + 2:
        return float("nan"), float("nan")
    m = float(v.mean())
    d = v - m
    g0 = float((d * d).mean())
    nw = g0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        nw += 2.0 * w * float((d[l:] * d[:-l]).mean())
    if nw <= 0:
        return m, float("nan")
    return m, float(m / math.sqrt(nw / n))


def _rolling_mean_panel(a: np.ndarray, w: int) -> np.ndarray:
    """Rolling mean over axis 0, min_periods=w (NaN for the first w-1 rows).

    Vectorised equivalent of pandas ``DataFrame.rolling(w).mean()`` on finite input.
    """
    n = a.shape[0]
    out = np.full(a.shape, np.nan)
    if n < w or w < 1:
        return out
    cs = np.concatenate([np.zeros((1, a.shape[1]), dtype=np.float64),
                         np.cumsum(a, axis=0, dtype=np.float64)], axis=0)
    out[w - 1:] = (cs[w:] - cs[:-w]) / w
    return out


def _rowwise_corr(s: np.ndarray, r: np.ndarray, min_n: int = 5,
                  min_std: float = 1e-12) -> np.ndarray:
    """Row-wise Pearson correlation of two (T, A) panels, pairwise-NaN aware.

    Returns an array of length T with NaN wherever fewer than ``min_n`` finite
    pairs exist or either side has zero dispersion — identical rules to the
    element-by-element ``np.corrcoef`` loop it replaces.
    """
    ok = np.isfinite(s) & np.isfinite(r)
    cnt = ok.sum(axis=1)
    s0 = np.where(ok, s, 0.0)
    r0 = np.where(ok, r, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ms = s0.sum(axis=1) / cnt
        mr = r0.sum(axis=1) / cnt
        sd = np.where(ok, s - ms[:, None], 0.0)
        rd = np.where(ok, r - mr[:, None], 0.0)
        ss = (sd * sd).sum(axis=1)
        rr = (rd * rd).sum(axis=1)
        num = (sd * rd).sum(axis=1)
        ic = num / np.sqrt(ss * rr)
    ic[cnt < min_n] = np.nan
    ic[(ss / np.maximum(cnt, 1) < min_std ** 2) |
       (rr / np.maximum(cnt, 1) < min_std ** 2)] = np.nan
    return ic


def _cluster_ci(fp_per_seed: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and cluster-robust (seed-level) t-CI for a list of per-seed FP rates."""
    arr = np.array([x for x in fp_per_seed if math.isfinite(x)])
    n = len(arr)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    se   = float(arr.std(ddof=1) / math.sqrt(n))
    t    = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return mean, mean - t * se, mean + t * se


# ═══════════════════════════════════════════════════════════════════════════
# TEST A — NULL-MARKET FP FOR THE NAIVE RULE
# ═══════════════════════════════════════════════════════════════════════════

def _eval_factor_null(factor_seed: int, market_seed: int) -> dict[str, Any] | None:
    """Evaluate one noise factor on the null market. Returns None on failure."""
    src = _rand_source(factor_seed)
    null_params = _sample_planted_params(market_seed, _MKT_CFG, null=True)
    md = _generate_core(market_seed, _MKT_CFG, null_params)
    pv = _PanelView(md)
    try:
        raw = _exec_factor(src, pv)
        sig_df = _normalise_signals(raw, md)
        result = evaluate(sig_df, md.close, _EVAL_CFG)
    except Exception:
        return None
    t_sel = result.selection.ic_tstat
    t_val = result.validation.ic_tstat
    return {
        "factor_seed": factor_seed,
        "market_seed": market_seed,
        "t_sel": t_sel,
        "t_val": t_val,
        "p_sel": _tstat_to_pvalue(t_sel),
    }


def _worker_null_seed(args: tuple[int, int]) -> dict[str, Any]:
    """Worker: evaluate n_noise noise factors on the null market for one seed."""
    market_seed, n_noise = args
    import sys, math
    from pathlib import Path as _P
    _r = _P(__file__).resolve().parent.parent
    sys.path.insert(0, str(_r / "src"))
    sys.path.insert(0, str(_r))

    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("naive_baseline", _r / "experiments" / "naive_baseline.py")
    _nb2 = _ilu.module_from_spec(_sp)       # type: ignore[arg-type]
    _sp.loader.exec_module(_nb2)            # type: ignore[union-attr]

    from bench.market import MarketConfig, _generate_core, _sample_planted_params
    from bench.truth import _PanelView, _exec_factor, _normalise_signals
    from alphaloop.evaluate import EvaluatorConfig, evaluate as _ev

    mkt_cfg  = MarketConfig(n_assets=20, n_days=300)
    eval_cfg = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)

    null_params = _sample_planted_params(market_seed, mkt_cfg, null=True)
    md = _generate_core(market_seed, mkt_cfg, null_params)
    pv = _PanelView(md)

    records = []
    for i in range(n_noise):
        fseed = market_seed * 100_000 + i
        src = _nb2._rand_source(fseed)
        try:
            raw    = _exec_factor(src, pv)
            sig_df = _normalise_signals(raw, md)
            result = _ev(sig_df, md.close, eval_cfg)
        except Exception:
            continue
        t_sel = result.selection.ic_tstat
        t_val = result.validation.ic_tstat
        records.append({
            "factor_seed": fseed,
            "t_sel": t_sel,
            "t_val": t_val,
            "p_sel": float(2.0 * __import__("scipy.stats", fromlist=["norm"]).stats.norm.sf(abs(t_sel)))
                     if math.isfinite(t_sel) else 1.0,
        })
    return {"market_seed": market_seed, "records": records}


def test_a_null_fp(
    n_seeds: int = 10,
    n_noise: int = 250,
    max_workers: int = 2,
) -> dict[str, Any]:
    print(f"\n── Test A: Null-market FP (seeds={n_seeds}, noise={n_noise}) ──────────")

    args = [(s, n_noise) for s in range(1, n_seeds + 1)]
    seed_data: list[dict[str, Any]] = []

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        futures = {pool.submit(_worker_null_seed, a): a[0] for a in args}
        for fut in as_completed(futures):
            sd = futures[fut]
            try:
                res = fut.result(timeout=600)
                seed_data.append(res)
                recs = res["records"]
                r0 = sum(1 for r in recs if abs(r["t_sel"]) > NAIVE_T)
                print(f"  seed {sd:>3}: {len(recs)} ok, {r0} Rule0 reject ({r0/max(len(recs),1):.1%})")
            except Exception as exc:
                print(f"  seed {sd} FAILED: {exc}")

    if not seed_data:
        return {"verdict": "No data.", "small_n_notes": []}

    # Per-seed FP for each rule
    fp0_per = []
    fp1_per = []
    fp2_per = []
    small_n_notes: list[str] = []

    per_seed_rows = []
    for sd in seed_data:
        recs = sd["records"]
        n_r  = len(recs)
        if n_r == 0:
            continue

        pvals = [r["p_sel"] for r in recs]
        bh    = _bh_reject(pvals, FDR_ALPHA)

        r0 = [i for i, r in enumerate(recs) if abs(r["t_sel"]) > NAIVE_T]
        r1 = [i for i, _ in enumerate(recs) if bh[i]]
        r2 = [i for i in r1 if abs(recs[i]["t_val"]) > VAL_T]

        fp0 = len(r0) / n_r
        fp1 = len(r1) / n_r
        fp2 = len(r2) / n_r
        fp0_per.append(fp0)
        fp1_per.append(fp1)
        fp2_per.append(fp2)

        for rule_name, k, label in [("Rule0", len(r0), "R0"),
                                     ("Rule1", len(r1), "R1"),
                                     ("Rule2", len(r2), "R2")]:
            note = _small_n_note(k, n_r, label)
            if note:
                small_n_notes.append(f"  seed {sd['market_seed']} {note}")

        per_seed_rows.append({
            "seed": sd["market_seed"],
            "n": n_r,
            "fp_rule0": fp0,
            "fp_rule1": fp1,
            "fp_rule2": fp2,
        })

    m0, lo0, hi0 = _cluster_ci(fp0_per)
    m1, lo1, hi1 = _cluster_ci(fp1_per)
    m2, lo2, hi2 = _cluster_ci(fp2_per)

    print(f"\n  {'Rule':<8}  {'Mean FP':>8}  {'CI lo':>8}  {'CI hi':>8}  {'CI incl 5%':>12}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*12}")
    for label, m, lo, hi in [("Rule 0", m0, lo0, hi0),
                               ("Rule 1", m1, lo1, hi1),
                               ("Rule 2", m2, lo2, hi2)]:
        incl5 = "YES" if lo <= 0.05 <= hi else "NO"
        print(f"  {label:<8}  {m:>8.1%}  {lo:>8.1%}  {hi:>8.1%}  {incl5:>12}")

    if small_n_notes:
        print("\n  Small-n notes (Clopper-Pearson 95% CI):")
        for note in small_n_notes:
            print(note)

    # Verdict
    r0_pass = (lo0 is not None and not math.isnan(lo0)
               and 0.03 <= m0 <= 0.08
               and lo0 <= 0.05 <= hi0)
    if math.isnan(m0):
        verdict = "INCONCLUSIVE — no data."
    elif r0_pass:
        verdict = (
            f"PASS — Rule 0 null-market FP = {m0:.1%} [CI {lo0:.1%}–{hi0:.1%}], "
            "within [3%, 8%] with CI including 5%."
        )
    elif not (0.03 <= m0 <= 0.08):
        verdict = (
            f"FAIL — Rule 0 null-market FP = {m0:.1%} [CI {lo0:.1%}–{hi0:.1%}], "
            f"outside [3%, 8%]."
        )
    else:
        verdict = (
            f"FAIL — Rule 0 FP = {m0:.1%} in range but CI {lo0:.1%}–{hi0:.1%} "
            "does not include 5%."
        )
    print(f"\n  Verdict: {verdict}")

    return {
        "per_seed": per_seed_rows,
        "fp_rule0_mean": m0, "fp_rule0_ci_lo": lo0, "fp_rule0_ci_hi": hi0,
        "fp_rule1_mean": m1, "fp_rule1_ci_lo": lo1, "fp_rule1_ci_hi": hi1,
        "fp_rule2_mean": m2, "fp_rule2_ci_lo": lo2, "fp_rule2_ci_hi": hi2,
        "small_n_notes": small_n_notes,
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST B — AUTOCORRELATED NULL SIGNALS
# ═══════════════════════════════════════════════════════════════════════════

def test_b_autocorr_null(n_sims: int = 2000) -> dict[str, Any]:
    """Rolling-mean-of-noise signals, fully in-memory IC series.

    This function is the *baseline*: its criterion (NW t-statistic, lag
    ``max(w, h)``) and its pass thresholds are deliberately unchanged.  The
    four-method comparison that replaces it — size, uniformity, power, and the
    written decision table — lives in ``experiments/test_b_methods.py`` on top
    of ``alphaloop.inference``; see ``experiments/results/test_b_methods.md``.
    """
    print(f"\n── Test B: Autocorrelated Null Signals ({n_sims} sims) ──────────────")

    seed = 77
    null_params = _sample_planted_params(seed, _MKT_CFG, null=True)
    md = _generate_core(seed, _MKT_CFG, null_params)
    close = md.close
    n_days, n_assets = close.shape

    # Pre-compute forward return panels (as numpy for the vectorised IC pass)
    horizons = [1, 5, 10, 20]
    fwd = {h: (close.shift(-h) / close - 1).values for h in horizons}

    signal_windows = [5, 10, 20]
    rng = np.random.default_rng(1234)

    rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for sim_i in range(n_sims):
        raw_noise = rng.standard_normal((n_days, n_assets))
        sig_panels = {w: _rolling_mean_panel(raw_noise, w) for w in signal_windows}
        trial_row: dict[str, Any] = {}
        for w in signal_windows:
            # Rolling mean of iid noise → autocorrelated signal
            # (first w-1 rows are NaN, exactly like the pandas version)
            sig = sig_panels[w]
            for h in horizons:
                ic_arr = _rowwise_corr(sig, fwd[h])
                _, t_ols = _mean_tstat_plain(ic_arr)
                _, t_nw1 = _mean_tstat_nw(ic_arr, lag=h)
                _, t_nw2 = _mean_tstat_nw(ic_arr, lag=2 * h)
                key = f"w{w}_h{h}"
                trial_row[key + "_t_ols"] = t_ols
                trial_row[key + "_t_nw1"] = t_nw1
                trial_row[key + "_t_nw2"] = t_nw2
        rows.append(trial_row)
        if (sim_i + 1) % 200 == 0 or sim_i + 1 == n_sims:
            done = sim_i + 1
            rate = (time.perf_counter() - t0) / done
            print(f"  sim {done}/{n_sims}  {rate*1000:.1f} ms/sim  "
                  f"elapsed {time.perf_counter()-t0:.1f}s  "
                  f"eta {rate*(n_sims-done):.0f}s", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"  {n_sims} sims in {elapsed:.1f}s")

    summary: list[dict[str, Any]] = []
    all_pass_nw = True

    print(f"\n  {'w':>4}  {'h':>4}  {'OLS':>7}  {'NW(h)':>7}  {'NW(2h)':>8}  {'KS NW(h)':>10}  Pass?")
    print(f"  {'-'*4}  {'-'*4}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*10}  {'-----'}")
    for w in signal_windows:
        for h in horizons:
            key = f"w{w}_h{h}"
            t_ols = np.array([r[key + "_t_ols"] for r in rows if math.isfinite(r.get(key + "_t_ols", float("nan")))])
            t_nw1 = np.array([r[key + "_t_nw1"] for r in rows if math.isfinite(r.get(key + "_t_nw1", float("nan")))])
            t_nw2 = np.array([r[key + "_t_nw2"] for r in rows if math.isfinite(r.get(key + "_t_nw2", float("nan")))])
            p_nw1 = np.array([float(2.0 * stats.norm.sf(abs(t))) for t in t_nw1 if math.isfinite(t)])

            rej_ols  = float((np.abs(t_ols)  > 2.0).mean()) if len(t_ols)  else float("nan")
            rej_nw1  = float((np.abs(t_nw1)  > 2.0).mean()) if len(t_nw1)  else float("nan")
            rej_nw2  = float((np.abs(t_nw2)  > 2.0).mean()) if len(t_nw2)  else float("nan")
            ks_nw1   = stats.kstest(p_nw1, "uniform").pvalue if len(p_nw1) >= 10 else float("nan")

            nw1_pass = not math.isnan(rej_nw1) and 0.035 <= rej_nw1 <= 0.065
            if not nw1_pass:
                all_pass_nw = False
            tag = "✓" if nw1_pass else "✗"

            print(f"  {w:>4}  {h:>4}  {rej_ols:>7.1%}  {rej_nw1:>7.1%}  {rej_nw2:>8.1%}  {ks_nw1:>10.3f}  {tag}")
            summary.append({
                "window": w, "horizon": h,
                "rej_ols": rej_ols,
                "rej_nw_lag_h": rej_nw1,
                "rej_nw_lag_2h": rej_nw2,
                "ks_pvalue_nw_h": ks_nw1,
                "nw_pass": nw1_pass,
            })

    verdict = (
        "PASS — NW(lag=h) within [3.5%, 6.5%] at all (window, horizon) combos."
        if all_pass_nw else
        "FAIL — NW(lag=h) outside [3.5%, 6.5%] for some (window, horizon) combos. "
        "See rows marked ✗ above."
    )
    print(f"\n  Verdict: {verdict}")
    return {"n_sims": n_sims, "summary": summary, "verdict": verdict}


# ═══════════════════════════════════════════════════════════════════════════
# TEST C — THREE-WAY BREAKDOWN OF AMBIGUOUS FACTORS
# ═══════════════════════════════════════════════════════════════════════════

# Map _rand_source kind index → human label
_KIND_NAMES = {
    0: "momentum",
    1: "mean_reversion",
    2: "volume_spike",
    3: "vol_ratio",
    4: "atr_deviation",
    5: "momentum_x_vol",
    6: "rsi_style",
}


def _factor_family(factor_seed: int) -> tuple[str, int]:
    """Return (family_name, lookback) for a noise factor seed."""
    rng = np.random.default_rng(factor_seed)
    kind = int(rng.integers(0, 7))
    lookback = int(rng.integers(2, 30))
    return _KIND_NAMES.get(kind, f"kind_{kind}"), lookback


def test_c_three_way(
    n_seeds: int = 5,
    n_noise: int = 50,
    true_edge_threshold: float = 0.005,
    oracle_corr_threshold: float = 0.3,
    top_k: int = 20,
) -> dict[str, Any]:
    """Three-way breakdown using the same factor set as diagnose_baseline Test 3."""
    print(f"\n── Test C: Three-way Breakdown ({n_seeds} seeds × {n_noise} noise) ──────────")

    cfg = MarketConfig(n_assets=20, n_days=250)
    eval_cfg = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)

    all_records: list[dict[str, Any]] = []
    small_n_notes: list[str] = []

    for seed in range(1, n_seeds + 1):
        print(f"  seed {seed}/{n_seeds} ...", end="", flush=True)
        generate(seed, cfg)
        md = generate(seed, cfg)
        pv = _PanelView(md)

        for i in range(n_noise):
            factor_seed = seed * 100_000 + i
            src = _rand_source(factor_seed)
            family, lookback = _factor_family(factor_seed)

            try:
                raw    = _exec_factor(src, pv)
                sig_df = _normalise_signals(raw, md)
                result = evaluate(sig_df, md.close, eval_cfg)
            except Exception:
                continue

            te  = true_edge(src, seed, cfg=cfg)

            # max oracle correlation
            max_rho = 0.0
            best_oracle = ""
            for sig_name in SIGNAL_NAMES:
                try:
                    oracle_src  = oracle_source(sig_name, seed)
                    raw_orc     = _exec_factor(oracle_src, pv)
                    orc_sig     = _normalise_signals(raw_orc, md)
                    sel = int(len(md.dates) * 0.8)
                    c_flat = sig_df.iloc[:sel].values.flatten()
                    o_flat = orc_sig.iloc[:sel].values.flatten()
                    mask = np.isfinite(c_flat) & np.isfinite(o_flat)
                    if mask.sum() < 20:
                        continue
                    rho, _ = stats.spearmanr(c_flat[mask], o_flat[mask])
                    if abs(float(rho)) > max_rho:
                        max_rho = abs(float(rho))
                        best_oracle = sig_name
                except Exception:
                    continue

            all_records.append({
                "seed": seed,
                "factor_i": i,
                "factor_seed": factor_seed,
                "family": family,
                "lookback": lookback,
                "sel_t": result.selection.ic_tstat,
                "true_edge": te,
                "max_oracle_corr": max_rho,
                "best_oracle": best_oracle,
            })
        print(f" {sum(1 for r in all_records if r['seed'] == seed)} ok")

    if not all_records:
        return {"verdict": "No data.", "small_n_notes": []}

    # Three-way classification
    g1 = [r for r in all_records if r["max_oracle_corr"] >= oracle_corr_threshold]
    g2 = [r for r in all_records
          if r["max_oracle_corr"] < oracle_corr_threshold
          and math.isfinite(r["true_edge"])
          and r["true_edge"] > true_edge_threshold]
    g3 = [r for r in all_records
          if r not in g1 and r not in g2]

    n_tot = len(all_records)
    print(f"\n  Total: {n_tot}")
    print(f"  Group 1 (oracle corr ≥ {oracle_corr_threshold}): {len(g1)} ({len(g1)/n_tot:.0%})")
    print(f"  Group 2 (true_edge > {true_edge_threshold}, corr < {oracle_corr_threshold}): {len(g2)} ({len(g2)/n_tot:.0%})")
    print(f"  Group 3 (tiny/no edge): {len(g3)} ({len(g3)/n_tot:.0%})")

    for grp_name, grp in [("G1", g1), ("G2", g2), ("G3", g3)]:
        note = _small_n_note(len(grp), n_tot, grp_name)
        if note:
            small_n_notes.append(note)

    # Group 2 — top-20 by true_edge with family breakdown
    g2_sorted = sorted(g2, key=lambda r: r["true_edge"], reverse=True)
    top20 = g2_sorted[:top_k]

    print(f"\n  Group 2 — top {min(top_k, len(g2))} by true_edge:")
    if top20:
        print(f"  {'Family':<20}  {'Lookback':>8}  {'true_edge':>10}  {'best_oracle':<14}  {'sel_t':>7}")
        print(f"  {'-'*20}  {'-'*8}  {'-'*10}  {'-'*14}  {'-'*7}")
        for r in top20:
            print(f"  {r['family']:<20}  {r['lookback']:>8}  {r['true_edge']:>10.4f}  {r['best_oracle']:<14}  {r['sel_t']:>7.3f}")
    else:
        print("  (empty)")

    # Family share in Group 2
    from collections import Counter
    g2_families = Counter(r["family"] for r in g2)
    print(f"\n  Family share in Group 2 ({len(g2)} factors):")
    for fam, cnt in g2_families.most_common():
        pct = cnt / max(len(g2), 1)
        print(f"    {fam:<24}: {cnt:>4}  ({pct:.0%})")

    # Verdict
    if len(g2) == 0:
        verdict = "PASS — no factors with unplanted edge and low oracle correlation found."
    elif len(g2) / n_tot < 0.05:
        verdict = (
            f"PASS — Group 2 (unplanted-edge, low corr) is {len(g2)/n_tot:.0%} of all factors; "
            "small enough to be sampling noise."
        )
    else:
        fams = ", ".join(f"{f}({c})" for f, c in g2_families.most_common(3))
        verdict = (
            f"WARN — Group 2 is {len(g2)/n_tot:.0%} of factors ({len(g2)} items). "
            f"Dominant families: {fams}. "
            "Investigate whether these families exploit unplanted generator structure."
        )
    print(f"\n  Verdict: {verdict}")

    return {
        "n_total": n_tot,
        "n_g1": len(g1), "n_g2": len(g2), "n_g3": len(g3),
        "top20_g2": [
            {"family": r["family"], "lookback": r["lookback"],
             "true_edge": r["true_edge"], "best_oracle": r["best_oracle"]}
            for r in top20
        ],
        "g2_family_counts": dict(g2_families),
        "small_n_notes": small_n_notes,
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST D — GENERATOR AUDIT: NULL-MARKET FAMILY SCAN
# ═══════════════════════════════════════════════════════════════════════════

def test_d_generator_audit(
    n_seeds: int = 5,
    n_per_family: int = 60,  # ~2000 total (7 families × 60 × 5 seeds)
    edge_flag_threshold: float = 0.005,
) -> dict[str, Any]:
    """Run every feature family on the NULL market; flag any with consistent edge."""
    print(f"\n── Test D: Generator Audit ({n_seeds} seeds, {n_per_family}/family) ──────────")

    cfg      = MarketConfig(n_assets=20, n_days=250)
    eval_cfg = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)
    families = list(_KIND_NAMES.values())
    n_families = len(families)
    small_n_notes: list[str] = []

    # family_data[family][seed] = list of true_edge values
    from collections import defaultdict
    family_data: dict[str, list[float]] = defaultdict(list)
    total_evaluated = 0

    for seed in range(1, n_seeds + 1):
        print(f"  seed {seed}/{n_seeds} ...", end="", flush=True)
        # Use null market
        null_params = _sample_planted_params(seed, cfg, null=True)
        md = _generate_core(seed, cfg, null_params)
        pv = _PanelView(md)

        for kind_idx in range(n_families):
            for rep in range(n_per_family):
                # Construct a factor seed that selects this exact family/lookback
                # We override kind by constructing a source directly.
                rng_local = np.random.default_rng(seed * 10_000_000 + kind_idx * 100_000 + rep)
                lookback  = int(rng_local.integers(2, 30))
                lookback2 = int(rng_local.integers(2, 20))
                sign      = int(rng_local.choice([1, -1]))
                family    = _KIND_NAMES[kind_idx]
                src       = _build_source_for_family(family, lookback, lookback2, sign)

                try:
                    raw    = _exec_factor(src, pv)
                    sig_df = _normalise_signals(raw, md)
                    result = evaluate(sig_df, md.close, eval_cfg)
                except Exception:
                    continue

                # true_edge using null market's own structure (planted betas = 0)
                # We approximate it via the selection IC mean (less expensive).
                te_approx = result.selection.ic_mean
                family_data[family].append(te_approx)
                total_evaluated += 1

        print(f" {total_evaluated} cumulative evals")

    # Aggregate per family
    print(f"\n  {'Family':<24}  {'N':>6}  {'Mean IC':>9}  {'Std IC':>8}  {'|t|':>6}  Flag?")
    print(f"  {'-'*24}  {'-'*6}  {'-'*9}  {'-'*8}  {'-'*6}  {'-----'}")

    summary: list[dict[str, Any]] = []
    flagged: list[str] = []

    for family in families:
        vals = np.array([v for v in family_data[family] if math.isfinite(v)])
        n = len(vals)
        if n < 2:
            summary.append({"family": family, "n": n, "mean_ic": float("nan"),
                             "std_ic": float("nan"), "t": float("nan"), "flagged": False})
            continue
        m, t = _mean_tstat_plain(vals)
        flag = abs(m) > edge_flag_threshold
        if flag:
            flagged.append(family)
        tag = "⚠ FLAG" if flag else ""
        print(f"  {family:<24}  {n:>6}  {m:>9.4f}  {vals.std():>8.4f}  {abs(t):>6.2f}  {tag}")

        note = _small_n_note(0, n, family)  # just check small-n
        if n < 50:
            small_n_notes.append(f"  {family}: n={n} evals (< 50)")

        summary.append({
            "family": family, "n": int(n), "mean_ic": float(m),
            "std_ic": float(vals.std()), "t": float(t), "flagged": flag,
        })

    if flagged:
        verdict = (
            f"WARN — families with |mean IC| > {edge_flag_threshold} on NULL market: "
            f"{', '.join(flagged)}. Possible unplanted structure in generator."
        )
    else:
        verdict = (
            f"PASS — no family shows |mean IC| > {edge_flag_threshold} on the NULL market. "
            "Generator appears free of unplanted structure."
        )
    print(f"\n  Verdict: {verdict}")

    return {
        "total_evaluated": total_evaluated,
        "summary": summary,
        "flagged_families": flagged,
        "small_n_notes": small_n_notes,
        "verdict": verdict,
    }


def _build_source_for_family(family: str, lookback: int, lookback2: int, sign: int) -> str:
    """Build a factor source string for the given family and parameters."""
    if family == "momentum":
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    c = data["close"]
    s = c.pct_change({lookback}) * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif family == "mean_reversion":
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    c = data["close"]
    mu = c.rolling({lookback}).mean()
    sd = c.rolling({lookback}).std().replace(0, np.nan)
    s = (c - mu) / sd * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif family == "volume_spike":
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
    elif family == "vol_ratio":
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
    elif family == "atr_deviation":
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    hi, lo, cl = data["high"], data["low"], data["close"]
    atr = (hi - lo).rolling({lookback}).mean().replace(0, np.nan)
    mu = cl.rolling({lookback}).mean()
    s = (cl - mu) / atr * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""
    elif family == "momentum_x_vol":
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
    else:  # rsi_style
        return f"""\
def calc(data):
    import pandas as pd, numpy as np
    r = data["close"].pct_change(1)
    up = (r > 0).astype(float).rolling({lookback}).mean()
    s = (up - 0.5) * {sign}
    return s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1).replace(0, np.nan), axis=0)
"""


# ═══════════════════════════════════════════════════════════════════════════
# MARKDOWN REPORT
# ═══════════════════════════════════════════════════════════════════════════

def _fmt(v: object, pct: bool = False, d: int = 4) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        return f"{v:.1%}" if pct else f"{v:.{d}f}"
    return str(v)


def _crit(condition: bool) -> str:
    return "✓ PASS" if condition else "✗ FAIL"


def write_report2(
    ta: dict[str, Any],
    tb: dict[str, Any],
    tc: dict[str, Any],
    td: dict[str, Any],
    all_small_n_notes: list[str],
) -> Path:
    lines: list[str] = [
        "# Baseline Diagnosis Report 2",
        "",
        "Generated by `experiments/diagnose_baseline_2.py`.",
        "No evaluator or benchmark code was modified.",
        "",
        "---",
        "",
        "## Test A — Null-market FP for the Naive Rule",
        "",
        "250 random OHLCV factors on the **NULL** market, 10 seeds.",
        "Cluster-by-seed confidence intervals.",
        "",
        "| Rule | Mean FP | CI lo | CI hi | CI includes 5%? | Criterion |",
        "|------|---------|-------|-------|----------------|-----------|",
        f"| Rule 0 (|t|>2) | {_fmt(ta.get('fp_rule0_mean', float('nan')), pct=True)} "
        f"| {_fmt(ta.get('fp_rule0_ci_lo', float('nan')), pct=True)} "
        f"| {_fmt(ta.get('fp_rule0_ci_hi', float('nan')), pct=True)} "
        f"| {'YES' if ta.get('fp_rule0_ci_lo', 1) <= 0.05 <= ta.get('fp_rule0_ci_hi', 0) else 'NO'} "
        f"| 3–8%, CI ⊇ 5% |",
        f"| Rule 1 (BH FDR) | {_fmt(ta.get('fp_rule1_mean', float('nan')), pct=True)} "
        f"| {_fmt(ta.get('fp_rule1_ci_lo', float('nan')), pct=True)} "
        f"| {_fmt(ta.get('fp_rule1_ci_hi', float('nan')), pct=True)} | — | — |",
        f"| Rule 2 (BH+val) | {_fmt(ta.get('fp_rule2_mean', float('nan')), pct=True)} "
        f"| {_fmt(ta.get('fp_rule2_ci_lo', float('nan')), pct=True)} "
        f"| {_fmt(ta.get('fp_rule2_ci_hi', float('nan')), pct=True)} | — | — |",
        "",
        f"**Verdict:** {ta.get('verdict', 'N/A')}",
        "",
        "---",
        "",
        "## Test B — Autocorrelated Null Signals",
        "",
        f"{tb.get('n_sims', 'N/A')} simulations. Signal = rolling mean of iid noise (window w).",
        "Criterion: NW(lag=h) in [3.5%, 6.5%] at every (w, h) combo.",
        "",
        "| w | h | OLS |t|>2 | NW(lag=h) | NW(lag=2h) | KS p NW(h) | Pass? |",
        "|---|---|-----------|-----------|------------|------------|-------|",
    ]
    for row in tb.get("summary", []):
        lines.append(
            f"| {row['window']} | {row['horizon']} "
            f"| {_fmt(row['rej_ols'], pct=True)} "
            f"| {_fmt(row['rej_nw_lag_h'], pct=True)} "
            f"| {_fmt(row['rej_nw_lag_2h'], pct=True)} "
            f"| {_fmt(row['ks_pvalue_nw_h'], d=3)} "
            f"| {'✓' if row['nw_pass'] else '✗'} |"
        )
    lines += [
        "",
        f"**Verdict:** {tb.get('verdict', 'N/A')}",
        "",
        "---",
        "",
        "## Test C — Three-way Breakdown of Ambiguous Factors",
        "",
        f"| Group | Count | Description |",
        f"|-------|-------|-------------|",
        f"| 1 | {tc.get('n_g1', 'N/A')} | Oracle corr ≥ 0.3 |",
        f"| 2 | {tc.get('n_g2', 'N/A')} | true_edge > 0.005, oracle corr < 0.3 |",
        f"| 3 | {tc.get('n_g3', 'N/A')} | Tiny / no edge |",
        "",
        "### Group 2 — Feature families",
        "",
        "| Family | Count | Share |",
        "|--------|-------|-------|",
    ]
    n_g2 = tc.get("n_g2", 0) or 1
    for fam, cnt in sorted(tc.get("g2_family_counts", {}).items(),
                           key=lambda x: -x[1]):
        lines.append(f"| {fam} | {cnt} | {cnt/n_g2:.0%} |")

    lines += [
        "",
        "### Group 2 — Top 20 by true_edge",
        "",
        "| Family | Lookback | true_edge | Best oracle |",
        "|--------|----------|-----------|-------------|",
    ]
    for r in tc.get("top20_g2", []):
        lines.append(
            f"| {r['family']} | {r['lookback']} "
            f"| {r['true_edge']:.4f} | {r['best_oracle']} |"
        )
    lines += [
        "",
        f"**Verdict:** {tc.get('verdict', 'N/A')}",
        "",
        "---",
        "",
        "## Test D — Generator Audit",
        "",
        "2000 generic factors per family on the NULL market, 5 seeds.",
        "Flag: |mean IC| > 0.005.",
        "",
        "| Family | N | Mean IC | Std IC | |t| | Flagged? |",
        "|--------|---|---------|--------|------|----------|",
    ]
    for row in td.get("summary", []):
        flag = "⚠ YES" if row.get("flagged") else "no"
        lines.append(
            f"| {row['family']} | {row['n']} "
            f"| {_fmt(row['mean_ic'], d=4)} "
            f"| {_fmt(row['std_ic'], d=4)} "
            f"| {_fmt(row['t'], d=2)} "
            f"| {flag} |"
        )
    lines += [
        "",
        f"**Verdict:** {td.get('verdict', 'N/A')}",
        "",
        "---",
        "",
        "## Test E — Small-n Notes",
        "",
        "All rates computed from < 50 items, with Clopper-Pearson 95% CI.",
        "",
    ]
    if all_small_n_notes:
        for note in all_small_n_notes:
            lines.append(f"- {note.strip()}")
    else:
        lines.append("No small-n rates found.")

    lines += [
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Test | Verdict |",
        "|------|---------|",
        f"| A Null-market FP | {ta.get('verdict', 'N/A')[:100]} |",
        f"| B Autocorr null | {tb.get('verdict', 'N/A')[:100]} |",
        f"| C Three-way breakdown | {tc.get('verdict', 'N/A')[:100]} |",
        f"| D Generator audit | {td.get('verdict', 'N/A')[:100]} |",
        "",
        "---",
        "",
        "## What to Change in the Benchmark",
        "",
        "Based on the above tests:",
        "",
    ]

    # Build recommendations from verdicts
    recs: list[str] = []
    if "FAIL" in ta.get("verdict", ""):
        recs.append(
            "- **A** Rule 0 FP on the null market is outside [3%, 8%]. "
            "Review the evaluator's split logic or purge gap."
        )
    if "FAIL" in tb.get("verdict", ""):
        recs.append(
            "- **B** NW t-stats are miscalibrated for autocorrelated signals. "
            "Increase lag multiplier or switch to a longer pre-whitening approach."
        )
    if "WARN" in tc.get("verdict", ""):
        fams = ", ".join(td.get("flagged_families", []))
        recs.append(
            f"- **C/D** Families {fams} show edge on the null market. "
            "Check whether volume or ATR paths in the generator produce unplanted predictability."
        )
    if "WARN" in td.get("verdict", ""):
        fams = ", ".join(td.get("flagged_families", []))
        recs.append(
            f"- **D** Flagged families: {fams}. "
            "Either fix the generator or add these families to the oracle set."
        )
    if not recs:
        recs.append(
            "- No critical issues found. "
            "If acceptance criteria are met, proceed to benchmark hardening."
        )
    lines += recs + [""]

    out = RESULTS_DIR / "diagnosis2.md"
    out.write_text("\n".join(lines))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Baseline diagnosis 2")
    p.add_argument("--ta-seeds",   type=int, default=10,  help="Seeds for Test A")
    p.add_argument("--ta-noise",   type=int, default=250, help="Noise factors per seed for A")
    p.add_argument("--tb-sims",    type=int, default=2000, help="Simulations for Test B")
    p.add_argument("--tc-seeds",   type=int, default=5,   help="Seeds for Test C")
    p.add_argument("--tc-noise",   type=int, default=50,  help="Noise/seed for Test C")
    p.add_argument("--td-seeds",   type=int, default=5,   help="Seeds for Test D")
    p.add_argument("--td-per-fam", type=int, default=60,  help="Factors per family for D")
    p.add_argument("--workers",    type=int, default=2,   help="Workers for Test A")
    args = p.parse_args()

    print("=" * 60)
    print("Baseline Diagnosis 2")
    print("=" * 60)

    ta = test_a_null_fp(n_seeds=args.ta_seeds, n_noise=args.ta_noise, max_workers=args.workers)
    tb = test_b_autocorr_null(n_sims=args.tb_sims)
    tc = test_c_three_way(n_seeds=args.tc_seeds, n_noise=args.tc_noise)
    td = test_d_generator_audit(n_seeds=args.td_seeds, n_per_family=args.td_per_fam)

    all_notes = (
        ta.get("small_n_notes", [])
        + tc.get("small_n_notes", [])
        + td.get("small_n_notes", [])
    )

    out = write_report2(ta, tb, tc, td, all_notes)
    print(f"\nMarkdown report: {out}")

    json_out = RESULTS_DIR / "diagnosis2.json"

    def _safe(x: Any) -> Any:
        if isinstance(x, float) and math.isnan(x):
            return None
        if isinstance(x, (int, float, str, bool, type(None))):
            return x
        if isinstance(x, list):
            return [_safe(i) for i in x]
        if isinstance(x, dict):
            return {k: _safe(v) for k, v in x.items()}
        return str(x)

    json_out.write_text(json.dumps(_safe({"ta": ta, "tb": tb, "tc": tc, "td": td}), indent=2))
    print(f"JSON data:       {json_out}")
    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
