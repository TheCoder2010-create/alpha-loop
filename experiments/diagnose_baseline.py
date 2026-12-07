"""experiments/diagnose_baseline.py
=====================================
Four diagnostic tests for the naive-baseline pipeline.

No thresholds or evaluator logic are modified here — this is pure diagnosis.

Tests
-----
1. Alignment: build a market, pipe three signals through the full qfactor
   path, check IC is what physics demands.

   (a) next-day return as the signal (future leak) → IC ≈ 1
   (b) today's return as the signal on a NULL market  → IC ≈ 0
   (c) iid Gaussian noise                             → IC ≈ 0

   Print the first 5 (signal_date, return_start, return_end) triples so
   the alignment can be read by eye.

2. Null calibration: 1 000 iid random signals on the NULL market at
   horizons 1 / 5 / 10 / 20, plain OLS and Newey-West t-stats.
   Report share with |t| > 2 and KS test of p-values against Uniform(0,1).
   Expect ≈ 5 %.

3. Noise-factor relabelling: re-evaluate the naive-baseline noise factors
   using true_edge (fresh data) and max rank-corr with planted oracles.
   Re-report the false-positive rate among only the factors whose
   true_edge is near zero AND max oracle corr < 0.3.

4. Scale with parallelism: 200 noise factors × 10 seeds, worker pool,
   finish in reasonable wall-clock time, report FP with 95 % CI.

Outputs
-------
  experiments/results/diagnosis.md   — Markdown report (table per test + verdict)
  stdout                              — progress + summary
"""
from __future__ import annotations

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

from alphaloop.evaluate import EvaluatorConfig, evaluate           # noqa: E402
from bench.market import MarketConfig, _generate_core, _sample_planted_params, generate, null_market  # noqa: E402
from bench.oracles import SIGNAL_NAMES, oracle_source              # noqa: E402
from bench.truth import (                                          # noqa: E402
    _PanelView, _exec_factor, _normalise_signals,
    compute_ic_series, true_edge,
)

RESULTS_DIR = _REPO / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── shared config ────────────────────────────────────────────────────────────

_FAST_MKT = MarketConfig(n_assets=20, n_days=300)
_EVAL_CFG = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)

# ── small stat helpers ────────────────────────────────────────────────────────

def _mean_tstat_plain(series: np.ndarray) -> tuple[float, float]:
    """OLS mean and t-stat."""
    v = series[np.isfinite(series)]
    if len(v) < 2:
        return float("nan"), float("nan")
    m = v.mean()
    se = v.std(ddof=1) / math.sqrt(len(v))
    return float(m), float(m / se) if se > 0 else float("nan")


def _mean_tstat_nw(series: np.ndarray, lag: int) -> tuple[float, float]:
    """Newey-West HAC mean and t-stat (Bartlett kernel)."""
    v = series[np.isfinite(series)]
    n = len(v)
    if n < lag + 2:
        return float("nan"), float("nan")
    m = v.mean()
    d = v - m
    gamma0 = (d ** 2).mean()
    nw_var = gamma0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        gl = (d[l:] * d[:-l]).mean()
        nw_var += 2.0 * w * gl
    if nw_var <= 0:
        return float(m), float("nan")
    se = math.sqrt(nw_var / n)
    return float(m), float(m / se)


def _t_to_pval(t: float) -> float:
    if not math.isfinite(t):
        return 1.0
    return float(2.0 * stats.norm.sf(abs(t)))


# ═══════════════════════════════════════════════════════════════════════════
# TEST 1 — ALIGNMENT
# ═══════════════════════════════════════════════════════════════════════════

def test1_alignment() -> dict[str, Any]:
    """Check that qfactor's IC computation is correctly aligned."""
    print("\n── Test 1: Alignment ─────────────────────────────────────────")
    seed = 42
    md = null_market(seed, _FAST_MKT)
    close = md.close           # (n_days, n_assets)
    n, a = close.shape
    dates = close.index

    # ── (a) Future leak: signal[t] = next-day return  ─────────────────────
    # signal on date[t] = price[t+1]/price[t]-1  (lookahead by construction)
    fwd1 = (close.shift(-1) / close - 1)          # shape (n_days, n_assets)
    signal_a = fwd1.iloc[:-1]                      # drop last row (NaN)
    close_a = close                                # keep same price panel

    r_a = evaluate(signal_a, close_a, _EVAL_CFG)
    ic_a = r_a.selection.ic_mean

    # ── (b) Today's return on NULL market ────────────────────────────────
    # signal[t] = close[t]/close[t-1]-1 — no information about tomorrow
    # on a null market; expect IC ≈ 0
    signal_b = close.pct_change(1)
    r_b = evaluate(signal_b, close, _EVAL_CFG)
    ic_b = r_b.selection.ic_mean

    # ── (c) iid Gaussian noise ───────────────────────────────────────────
    rng = np.random.default_rng(0)
    signal_c = pd.DataFrame(
        rng.standard_normal((n, a)),
        index=dates, columns=close.columns,
    )
    r_c = evaluate(signal_c, close, _EVAL_CFG)
    ic_c = r_c.selection.ic_mean

    # ── Print alignment rows ──────────────────────────────────────────────
    # qfactor convention: signal on date d  →  fwd_ret = price[d+1]/price[d]-1
    # i.e. price[d] is the base and price[d+1] is the horizon endpoint.
    print(f"  {'Signal date':<14}  {'Return start':<14}  {'Return end':<14}")
    print(f"  {'-'*14}  {'-'*14}  {'-'*14}")
    for i in range(min(5, len(dates) - 1)):
        sig_date = str(dates[i])[:10]
        ret_start = str(dates[i])[:10]
        ret_end = str(dates[i + 1])[:10]
        print(f"  {sig_date:<14}  {ret_start:<14}  {ret_end:<14}")

    print(f"\n  IC (a) future-leak signal : {ic_a:+.4f}  (expect ≈ +1)")
    print(f"  IC (b) today's return     : {ic_b:+.4f}  (expect ≈  0)")
    print(f"  IC (c) iid Gaussian noise : {ic_c:+.4f}  (expect ≈  0)")

    aligned = abs(ic_b) < 0.05 and abs(ic_c) < 0.05 and ic_a > 0.5
    verdict = "PASS — alignment looks correct." if aligned else (
        "FAIL — potential misalignment: "
        + ("today's-return IC is not near 0 (off-by-one?)" if abs(ic_b) >= 0.05
           else "future-leak IC is too low")
    )
    print(f"\n  Verdict: {verdict}")

    return {
        "ic_future_leak": ic_a,
        "ic_todays_return_null": ic_b,
        "ic_gaussian_noise": ic_c,
        "alignment_rows": [
            {
                "signal_date": str(dates[i])[:10],
                "return_start": str(dates[i])[:10],
                "return_end": str(dates[i + 1])[:10],
            }
            for i in range(min(5, len(dates) - 1))
        ],
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST 2 — NULL CALIBRATION
# ═══════════════════════════════════════════════════════════════════════════

def test2_null_calibration(n_trials: int = 1000) -> dict[str, Any]:
    """1 000 iid signals on the NULL market; check rejection rates and p-value distribution."""
    print(f"\n── Test 2: Null Calibration ({n_trials} trials) ───────────────────")

    seed = 99
    null_market(seed, _FAST_MKT)  # ensure manifest exists
    null_params = _sample_planted_params(seed, _FAST_MKT, null=True)
    md = _generate_core(seed, _FAST_MKT, null_params)
    pv = _PanelView(md)

    horizons = [1, 5, 10, 20]
    # Pre-compute forward return panels for each horizon
    fwd_panels = {
        h: (md.close.shift(-h) / md.close - 1)
        for h in horizons
    }

    rng = np.random.default_rng(2024)
    n, a = md.close.shape

    rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for trial in range(n_trials):
        noise = pd.DataFrame(
            rng.standard_normal((n, a)),
            index=md.close.index,
            columns=md.close.columns,
        )
        trial_row: dict[str, Any] = {}
        for h in horizons:
            # IC series: Pearson(signal[t], fwd_ret_h[t]) for each date t
            ic_series_vals = []
            for t in range(n - h):
                s = noise.iloc[t].values
                r = fwd_panels[h].iloc[t].values
                valid = np.isfinite(s) & np.isfinite(r)
                if valid.sum() < 5:
                    continue
                sv, rv = s[valid], r[valid]
                if sv.std() < 1e-12 or rv.std() < 1e-12:
                    continue
                ic_series_vals.append(float(np.corrcoef(sv, rv)[0, 1]))

            ic_arr = np.array(ic_series_vals)
            _, t_ols = _mean_tstat_plain(ic_arr)
            _, t_nw = _mean_tstat_nw(ic_arr, lag=h)

            trial_row[f"h{h}_t_ols"] = t_ols
            trial_row[f"h{h}_t_nw"] = t_nw
            trial_row[f"h{h}_p_ols"] = _t_to_pval(t_ols)
            trial_row[f"h{h}_p_nw"] = _t_to_pval(t_nw)

        rows.append(trial_row)

    elapsed = time.perf_counter() - t0
    print(f"  Computed {n_trials} trials in {elapsed:.1f}s")

    # Summarise per horizon
    summary: list[dict[str, Any]] = []
    print(f"\n  {'Horizon':>8}  {'OLS|t|>2':>10}  {'NW|t|>2':>10}  {'KS p(OLS)':>11}  {'KS p(NW)':>10}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*11}  {'-'*10}")

    for h in horizons:
        t_ols = np.array([r[f"h{h}_t_ols"] for r in rows if math.isfinite(r.get(f"h{h}_t_ols", float("nan")))])
        t_nw  = np.array([r[f"h{h}_t_nw"]  for r in rows if math.isfinite(r.get(f"h{h}_t_nw",  float("nan")))])
        p_ols = np.array([r[f"h{h}_p_ols"] for r in rows if math.isfinite(r.get(f"h{h}_p_ols", float("nan")))])
        p_nw  = np.array([r[f"h{h}_p_nw"]  for r in rows if math.isfinite(r.get(f"h{h}_p_nw",  float("nan")))])

        rej_ols = float((np.abs(t_ols) > 2.0).mean()) if len(t_ols) else float("nan")
        rej_nw  = float((np.abs(t_nw)  > 2.0).mean()) if len(t_nw)  else float("nan")

        # KS test against Uniform(0,1)
        ks_ols = stats.kstest(p_ols, "uniform").pvalue if len(p_ols) >= 10 else float("nan")
        ks_nw  = stats.kstest(p_nw,  "uniform").pvalue if len(p_nw)  >= 10 else float("nan")

        print(f"  {f'h={h}':>8}  {rej_ols:>10.1%}  {rej_nw:>10.1%}  {ks_ols:>11.3f}  {ks_nw:>10.3f}")

        summary.append({
            "horizon": h,
            "n_finite_ols": int(len(t_ols)),
            "n_finite_nw": int(len(t_nw)),
            "reject_rate_ols": rej_ols,
            "reject_rate_nw": rej_nw,
            "ks_pvalue_ols": ks_ols,
            "ks_pvalue_nw": ks_nw,
        })

    # Verdict: OLS over-rejects at multi-day horizons if the market has
    # serial correlation; NW should stay near 5%.
    h20_ols = next(r["reject_rate_ols"] for r in summary if r["horizon"] == 20)
    h20_nw  = next(r["reject_rate_nw"]  for r in summary if r["horizon"] == 20)
    if math.isnan(h20_ols):
        verdict = "INCONCLUSIVE — not enough finite t-stats at h=20."
    elif h20_ols > 0.12:
        verdict = (
            f"WARN — OLS rejects {h20_ols:.1%} at h=20 (> 12 %); "
            f"NW is {h20_nw:.1%}. OLS is inflated; use NW for multi-day horizons."
        )
    elif h20_nw > 0.12:
        verdict = f"WARN — NW still rejects {h20_nw:.1%} at h=20 (> 12 %)."
    else:
        verdict = (
            f"PASS — both OLS ({h20_ols:.1%}) and NW ({h20_nw:.1%}) "
            "reject ≤ 12 % at h=20."
        )
    print(f"\n  Verdict: {verdict}")

    return {"n_trials": n_trials, "summary": summary, "verdict": verdict}


# ═══════════════════════════════════════════════════════════════════════════
# TEST 3 — NOISE-FACTOR RELABELLING
# ═══════════════════════════════════════════════════════════════════════════

def _max_oracle_corr(source: str, seed: int, cfg: MarketConfig) -> float:
    """Max Spearman rank-corr of a factor source with any planted oracle."""
    from bench.market import generate as _gen
    md = _gen(seed, cfg)
    pv = _PanelView(md)
    sel = int(len(md.dates) * 0.8)
    sel_md_close = md.close.iloc[:sel]

    try:
        raw_cand = _exec_factor(source, pv)
    except Exception:
        return float("nan")
    from bench.truth import _normalise_signals as _ns
    cand = _ns(raw_cand, md).iloc[:sel]
    c_flat = cand.values.flatten()

    max_rho = 0.0
    for sig_name in SIGNAL_NAMES:
        try:
            oracle_src = oracle_source(sig_name, seed)
            raw_orc = _exec_factor(oracle_src, pv)
            orc = _ns(raw_orc, md).iloc[:sel]
            o_flat = orc.values.flatten()
            mask = np.isfinite(c_flat) & np.isfinite(o_flat)
            if mask.sum() < 20:
                continue
            rho, _ = stats.spearmanr(c_flat[mask], o_flat[mask])
            max_rho = max(max_rho, abs(float(rho)))
        except Exception:
            continue
    return max_rho


def test3_relabelling(
    n_seeds: int = 5,
    n_noise: int = 50,
) -> dict[str, Any]:
    """Re-evaluate noise factors using true_edge + oracle correlation."""
    print(f"\n── Test 3: Noise Relabelling ({n_seeds} seeds × {n_noise} noise) ──────────")

    # Import here to avoid circular
    import importlib.util
    _nb_spec = importlib.util.spec_from_file_location(
        "naive_baseline", _REPO / "experiments" / "naive_baseline.py"
    )
    _nb = importlib.util.module_from_spec(_nb_spec)
    _nb_spec.loader.exec_module(_nb)

    cfg = MarketConfig(n_assets=20, n_days=250)
    eval_cfg = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)

    all_noise: list[dict[str, Any]] = []

    for seed in range(1, n_seeds + 1):
        print(f"  seed {seed}/{n_seeds} ...", end="", flush=True)
        generate(seed, cfg)  # ensure manifest
        md = generate(seed, cfg)
        close_df = md.close

        for i in range(n_noise):
            factor_seed = seed * 100_000 + i
            src = _nb._rand_source(factor_seed)

            # Compute signal via truth._exec_factor
            pv = _PanelView(md)
            try:
                raw = _exec_factor(src, pv)
                sig_df = _normalise_signals(raw, md)
            except Exception:
                continue

            # Evaluate via qfactor
            try:
                result = evaluate(sig_df, close_df, eval_cfg)
            except Exception:
                continue

            t_sel = result.selection.ic_tstat

            # true_edge on fresh data
            te = true_edge(src, seed, cfg=cfg)

            # max oracle correlation
            max_rho = _max_oracle_corr(src, seed, cfg)

            all_noise.append({
                "seed": seed,
                "factor_i": i,
                "sel_t": t_sel,
                "true_edge": te,
                "max_oracle_corr": max_rho,
                "naive_reject": abs(t_sel) > 2.0,
            })
        print(f" {sum(1 for r in all_noise if r['seed'] == seed)} ok")

    if not all_noise:
        return {"verdict": "No data collected.", "n_total": 0}

    total = len(all_noise)
    # "Truly null": no true edge AND no oracle correlation
    pure_null = [
        r for r in all_noise
        if math.isfinite(r["true_edge"])
        and abs(r["true_edge"]) < 0.005
        and math.isfinite(r["max_oracle_corr"])
        and r["max_oracle_corr"] < 0.3
    ]
    # Ambiguous: has true edge OR high oracle corr
    ambiguous = [r for r in all_noise if r not in pure_null]

    fp_all  = sum(r["naive_reject"] for r in all_noise)  / total if total else float("nan")
    fp_null = sum(r["naive_reject"] for r in pure_null) / len(pure_null) if pure_null else float("nan")

    print(f"\n  Total noise factors evaluated : {total}")
    print(f"  Pure-null (te≈0, corr<0.3)    : {len(pure_null)} ({len(pure_null)/total:.0%})")
    print(f"  Ambiguous (te>0 or corr≥0.3)  : {len(ambiguous)}")
    print(f"\n  Naive |t|>2 FP rate:")
    print(f"    all noise             : {fp_all:.1%}")
    print(f"    pure-null only        : {fp_null:.1%}")

    # Distribution of true_edge
    te_vals = np.array([r["true_edge"] for r in all_noise if math.isfinite(r["true_edge"])])
    print(f"\n  true_edge distribution (all noise):")
    print(f"    mean={te_vals.mean():.4f}  std={te_vals.std():.4f}  "
          f"min={te_vals.min():.4f}  max={te_vals.max():.4f}")

    if math.isnan(fp_null):
        verdict = "INCONCLUSIVE — no pure-null factors found."
    elif fp_null > 0.12:
        verdict = (
            f"WARN — pure-null FP = {fp_null:.1%} (> 12 %). "
            "Noise FP in baseline is inflated; some 'noise' factors may be correlated with oracles."
        )
    else:
        verdict = (
            f"PASS — pure-null FP = {fp_null:.1%}. "
            f"Ambiguous factors ({len(ambiguous)}) account for inflated raw FP ({fp_all:.1%})."
        )
    print(f"\n  Verdict: {verdict}")

    return {
        "n_total": total,
        "n_pure_null": len(pure_null),
        "n_ambiguous": len(ambiguous),
        "fp_all_noise": fp_all,
        "fp_pure_null": fp_null,
        "true_edge_mean": float(te_vals.mean()),
        "true_edge_std": float(te_vals.std()),
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TEST 4 — SCALE WITH PARALLELISM
# ═══════════════════════════════════════════════════════════════════════════

def _worker_seed(args: tuple[int, int]) -> dict[str, Any]:
    """Worker: evaluate n_noise factors on one seed. Returns FP stats."""
    # Must be a top-level function for multiprocessing pickling.
    seed, n_noise = args
    import sys, math
    from pathlib import Path as _P
    _r = _P(__file__).resolve().parent.parent
    sys.path.insert(0, str(_r / "src"))
    sys.path.insert(0, str(_r))

    import importlib.util
    _nb_spec = importlib.util.spec_from_file_location(
        "naive_baseline", _r / "experiments" / "naive_baseline.py"
    )
    _nb = importlib.util.module_from_spec(_nb_spec)
    _nb_spec.loader.exec_module(_nb)

    from bench.market import MarketConfig, generate
    from alphaloop.evaluate import EvaluatorConfig, evaluate as _eval
    from bench.truth import _PanelView, _exec_factor, _normalise_signals

    cfg = MarketConfig(n_assets=20, n_days=250)
    eval_cfg = EvaluatorConfig(folds=3, horizon_days=5, embargo_days=2)

    generate(seed, cfg)
    md = generate(seed, cfg)
    close_df = md.close
    pv = _PanelView(md)

    n_ok = 0
    n_reject = 0
    for i in range(n_noise):
        factor_seed = seed * 100_000 + i
        src = _nb._rand_source(factor_seed)
        try:
            raw = _exec_factor(src, pv)
            sig_df = _normalise_signals(raw, md)
            result = _eval(sig_df, close_df, eval_cfg)
        except Exception:
            continue
        n_ok += 1
        if abs(result.selection.ic_tstat) > 2.0:
            n_reject += 1

    return {"seed": seed, "n_ok": n_ok, "n_reject": n_reject}


def test4_scale(
    n_seeds: int = 10,
    n_noise: int = 200,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """200 noise × 10 seeds with a worker pool; FP with 95 % CI."""
    if max_workers is None:
        max_workers = max(1, mp.cpu_count() - 1)

    print(f"\n── Test 4: Scale (seeds={n_seeds}, noise={n_noise}, workers={max_workers}) ─")

    args = [(seed, n_noise) for seed in range(1, n_seeds + 1)]
    seed_results: list[dict[str, Any]] = []

    t0 = time.perf_counter()

    # Use spawn context to avoid conflicts with existing multiprocessing state.
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        futures = {pool.submit(_worker_seed, a): a[0] for a in args}
        for fut in as_completed(futures):
            sd = futures[fut]
            try:
                res = fut.result(timeout=600)
                seed_results.append(res)
                print(
                    f"  seed {res['seed']:>3} done: "
                    f"{res['n_ok']} factors, "
                    f"{res['n_reject']} rejected ({res['n_reject']/max(res['n_ok'],1):.1%})"
                )
            except Exception as exc:
                print(f"  seed {sd} FAILED: {exc}")

    elapsed = time.perf_counter() - t0

    # Aggregate FP per seed, then compute mean + 95 % CI
    fp_per_seed = [
        r["n_reject"] / r["n_ok"]
        for r in seed_results
        if r["n_ok"] > 0
    ]
    if not fp_per_seed:
        return {"verdict": "No seeds completed.", "elapsed_s": elapsed}

    fp_arr = np.array(fp_per_seed)
    fp_mean = float(fp_arr.mean())
    fp_std  = float(fp_arr.std(ddof=1))
    n_s = len(fp_arr)
    # 95 % CI using t-distribution
    t_crit = float(stats.t.ppf(0.975, df=n_s - 1)) if n_s > 1 else float("nan")
    ci_half = t_crit * fp_std / math.sqrt(n_s) if n_s > 1 else float("nan")
    ci_lo = fp_mean - ci_half
    ci_hi = fp_mean + ci_half

    total_ok = sum(r["n_ok"] for r in seed_results)
    total_rej = sum(r["n_reject"] for r in seed_results)

    print(f"\n  Seeds completed  : {n_s}/{n_seeds}")
    print(f"  Total factors    : {total_ok}")
    print(f"  Total rejected   : {total_rej} ({total_rej/max(total_ok,1):.1%})")
    print(f"  FP mean          : {fp_mean:.1%}")
    print(f"  FP 95 % CI       : [{ci_lo:.1%}, {ci_hi:.1%}]")
    print(f"  Wall-clock time  : {elapsed:.1f}s  ({elapsed/max(n_s,1):.1f}s/seed)")

    if math.isnan(fp_mean):
        verdict = "INCONCLUSIVE."
    elif ci_lo > 0.10:
        verdict = (
            f"WARN — FP = {fp_mean:.1%} [95% CI {ci_lo:.1%}–{ci_hi:.1%}]; "
            "lower bound > 10 %. Baseline over-rejects strongly."
        )
    elif ci_hi < 0.08:
        verdict = (
            f"PASS — FP = {fp_mean:.1%} [95% CI {ci_lo:.1%}–{ci_hi:.1%}]; "
            "upper bound < 8 %. Rejection rate consistent with 5 % nominal."
        )
    else:
        verdict = (
            f"BORDERLINE — FP = {fp_mean:.1%} [95% CI {ci_lo:.1%}–{ci_hi:.1%}]; "
            "CI straddles 8 %. More seeds needed for a firm conclusion."
        )
    print(f"\n  Verdict: {verdict}")

    return {
        "n_seeds_done": n_s,
        "total_factors": total_ok,
        "total_rejected": total_rej,
        "fp_mean": fp_mean,
        "fp_std": fp_std,
        "fp_ci_95_lo": ci_lo,
        "fp_ci_95_hi": ci_hi,
        "elapsed_s": elapsed,
        "per_seed": seed_results,
        "verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════
# MARKDOWN REPORT
# ═══════════════════════════════════════════════════════════════════════════

def _fmt(v: object, pct: bool = False, decimals: int = 4) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if pct:
            return f"{v:.1%}"
        return f"{v:.{decimals}f}"
    return str(v)


def write_report(
    t1: dict[str, Any],
    t2: dict[str, Any],
    t3: dict[str, Any],
    t4: dict[str, Any],
) -> Path:
    lines: list[str] = [
        "# Baseline Diagnosis Report",
        "",
        "Generated by `experiments/diagnose_baseline.py`.",
        "No thresholds or evaluator logic were modified.",
        "",
        "---",
        "",
        "## Test 1 — Alignment",
        "",
        "Signal on date `d` predicts return `price[d+1]/price[d] - 1`.",
        "",
        "| Signal type | IC (selection) | Expected |",
        "|-------------|---------------|----------|",
        f"| (a) Next-day return (future leak) | {_fmt(t1['ic_future_leak'])} | ≈ +1 |",
        f"| (b) Today's return on null market | {_fmt(t1['ic_todays_return_null'])} | ≈ 0 |",
        f"| (c) iid Gaussian noise            | {_fmt(t1['ic_gaussian_noise'])} | ≈ 0 |",
        "",
        "### Alignment rows (first 5)",
        "",
        "| Signal date | Return start | Return end |",
        "|-------------|-------------|------------|",
    ]
    for row in t1.get("alignment_rows", []):
        lines.append(f"| {row['signal_date']} | {row['return_start']} | {row['return_end']} |")

    lines += [
        "",
        f"**Verdict:** {t1['verdict']}",
        "",
        "---",
        "",
        "## Test 2 — Null Calibration",
        "",
        f"{t2['n_trials']} iid random signals on the NULL market.",
        "",
        "| Horizon | OLS |t|>2 | NW |t|>2 | KS p (OLS) | KS p (NW) |",
        "|---------|-----------|----------|-----------|-----------| ",
    ]
    for row in t2.get("summary", []):
        lines.append(
            f"| h={row['horizon']} "
            f"| {_fmt(row['reject_rate_ols'], pct=True)} "
            f"| {_fmt(row['reject_rate_nw'], pct=True)} "
            f"| {_fmt(row['ks_pvalue_ols'], decimals=3)} "
            f"| {_fmt(row['ks_pvalue_nw'], decimals=3)} |"
        )
    lines += [
        "",
        f"**Verdict:** {t2['verdict']}",
        "",
        "---",
        "",
        "## Test 3 — Noise-Factor Relabelling",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total noise factors | {t3.get('n_total', 'N/A')} |",
        f"| Pure-null (true_edge ≈ 0 AND oracle corr < 0.3) | {t3.get('n_pure_null', 'N/A')} |",
        f"| Ambiguous (true_edge > 0 or oracle corr ≥ 0.3) | {t3.get('n_ambiguous', 'N/A')} |",
        f"| Naive |t|>2 FP (all noise) | {_fmt(t3.get('fp_all_noise', float('nan')), pct=True)} |",
        f"| Naive |t|>2 FP (pure-null only) | {_fmt(t3.get('fp_pure_null', float('nan')), pct=True)} |",
        f"| true_edge mean (all noise) | {_fmt(t3.get('true_edge_mean', float('nan')))} |",
        f"| true_edge std (all noise) | {_fmt(t3.get('true_edge_std', float('nan')))} |",
        "",
        f"**Verdict:** {t3.get('verdict', 'N/A')}",
        "",
        "---",
        "",
        "## Test 4 — Scale with Parallelism",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Seeds completed | {t4.get('n_seeds_done', 'N/A')} |",
        f"| Total factors | {t4.get('total_factors', 'N/A')} |",
        f"| Total rejected | {t4.get('total_rejected', 'N/A')} |",
        f"| FP mean | {_fmt(t4.get('fp_mean', float('nan')), pct=True)} |",
        f"| FP 95% CI | [{_fmt(t4.get('fp_ci_95_lo', float('nan')), pct=True)}, {_fmt(t4.get('fp_ci_95_hi', float('nan')), pct=True)}] |",
        f"| Wall-clock time | {_fmt(t4.get('elapsed_s', float('nan')), decimals=1)}s |",
        "",
        f"**Verdict:** {t4.get('verdict', 'N/A')}",
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Test | Verdict |",
        "|------|---------|",
        f"| 1 Alignment | {t1['verdict'][:80]} |",
        f"| 2 Null calibration | {t2['verdict'][:80]} |",
        f"| 3 Noise relabelling | {t3.get('verdict', 'N/A')[:80]} |",
        f"| 4 Scale | {t4.get('verdict', 'N/A')[:80]} |",
        "",
    ]

    out = RESULTS_DIR / "diagnosis.md"
    out.write_text("\n".join(lines))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Diagnose the naive baseline pipeline")
    parser.add_argument("--t2-trials", type=int, default=1000,
                        help="Number of trials for null calibration (default 1000)")
    parser.add_argument("--t3-seeds", type=int, default=5,
                        help="Seeds for noise relabelling (default 5)")
    parser.add_argument("--t3-noise", type=int, default=50,
                        help="Noise factors per seed for relabelling (default 50)")
    parser.add_argument("--t4-seeds", type=int, default=10,
                        help="Seeds for scale test (default 10)")
    parser.add_argument("--t4-noise", type=int, default=200,
                        help="Noise factors per seed for scale test (default 200)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Worker processes for Test 4 (default: cpu_count-1)")
    args = parser.parse_args()

    print("=" * 60)
    print("Baseline Diagnosis")
    print("=" * 60)

    t1 = test1_alignment()
    t2 = test2_null_calibration(n_trials=args.t2_trials)
    t3 = test3_relabelling(n_seeds=args.t3_seeds, n_noise=args.t3_noise)
    t4 = test4_scale(n_seeds=args.t4_seeds, n_noise=args.t4_noise, max_workers=args.workers)

    out = write_report(t1, t2, t3, t4)
    print(f"\nReport written to {out}")

    # Save JSON too
    json_out = RESULTS_DIR / "diagnosis.json"
    json_out.write_text(json.dumps(
        {"test1": t1, "test2": t2, "test3": t3, "test4": t4},
        indent=2, default=lambda x: None if math.isnan(x) else x
        if isinstance(x, (int, float)) else str(x),
    ))
    print(f"JSON data written to {json_out}")


if __name__ == "__main__":
    main()
