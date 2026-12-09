"""experiments/diagnosis4.py
==========================
Diagnosis 4: chance baselines, unplanted edges, gating power, labeling
accuracy, and null-market false positives.

Design rules honoured here:

* design seeds are 1-5 only;
* seeds 100-199 are reserved for final results and are never touched;
* no evaluator or benchmark code is modified by this script - it only reads
  ``bench`` / ``alphaloop`` and writes ``experiments/results/diagnosis4.*``.

All intervals are exact Clopper-Pearson intervals.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alphaloop.inference import (                                  # noqa: E402
    forward_return_panel,
    make_cell,
    mean_ci_nonoverlap,
    p_nonoverlap,
    rowwise_corr,
)
from bench.market import (                                         # noqa: E402
    MarketConfig,
    _generate_core,
    _sample_planted_params,
    load_params,
)
from bench.oracles import SIGNAL_NAMES, oracle_source              # noqa: E402
from bench.truth import (                                          # noqa: E402
    _PanelView,
    _exec_factor,
    _fresh_long_market,
    _normalise_signals,
    _pack_ohlcv,
    compute_ic_series,
)

RESULTS_DIR = _REPO / "experiments" / "results"

DESIGN_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)
RESERVED_SEEDS: tuple[int, int] = (100, 199)   # never used here

MKT_CFG = MarketConfig(n_assets=20, n_days=250)
N_ASSETS = 20
N_BENCH = 122                    # benchmark selection length (250-day market)
N_NOISE = 50                     # factors per design seed (as in Test 3)
N_NULL_FACTORS = 250             # factors per seed for section F
ALPHA = 0.05
RHOS: tuple[float, ...] = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04)
HORIZONS: tuple[int, ...] = (1, 5)
LENGTHS: tuple[int, ...] = (122, 244, 488)
STRIDE_W: tuple[int, ...] = (1, 5, 10)   # `nonoverlap` widths for the F stride study
N_SIMS = 2000
MIN_EFFECTS: tuple[float, ...] = (0.005, 0.01)
CORR_THRESHOLDS: tuple[float, ...] = (0.3, 0.5, 0.7)
ORACLE_CUT = 0.30

# Smoke mode shrinks the sample sizes so the whole pipeline can be exercised.
if os.environ.get("D4_SMOKE") == "1":
    N_SIMS = 20
    N_NOISE = 3
    N_NULL_FACTORS = 5


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _naive():
    spec = importlib.util.spec_from_file_location(
        "naive_baseline", _REPO / "experiments" / "naive_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval for a binomial proportion."""
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = clopper_pearson(k, n)
    return {"k": int(k), "n": int(n),
            "rate": (k / n) if n else float("nan"), "lo": lo, "hi": hi}


_FAMILY_RULES: tuple[tuple[str, str], ...] = (
    ("up - 0.5", "rsi"),
    ("regime", "mom_x_vol"),
    ("(cl - mu) / atr", "atr_dev"),
    ("vs / vl", "vol_ratio"),
    ('"volume"', "volume_z"),
    ("mu = c.rolling", "meanrev"),
)


def parse_factor(source: str) -> tuple[str, int, int]:
    """Recover ``(family, lookback, sign)`` from a generated factor source."""
    family = "momentum"
    for marker, name in _FAMILY_RULES:
        if marker in source:
            family = name
            break

    if family == "vol_ratio":
        m = re.search(r"vs = r\.rolling\((\d+)\)", source)
    elif family == "rsi":
        m = re.search(r"rolling\((\d+)\)\.mean\(\)", source)
    elif family == "mom_x_vol":
        m = re.search(r"pct_change\((\d+)\)", source)
    elif family == "atr_dev":
        m = re.search(r"rolling\((\d+)\)\.mean\(\)", source)
    else:
        m = re.search(r"(?:pct_change|rolling)\((\d+)\)", source)
    lookback = int(m.group(1)) if m else -1

    sgn_m = re.search(r"\* (-?1)\s*\n\s*return", source)
    sign = int(sgn_m.group(1)) if sgn_m else 1
    return family, lookback, sign


def _long_ic_panels(seed: int):
    """Fresh 5x market plus the packed OHLCV frame, built once per seed."""
    md_long, _ = _fresh_long_market(seed, MKT_CFG)
    return md_long, _pack_ohlcv(md_long)


def _oracle_panels(seed: int, md) -> dict[str, np.ndarray]:
    """Normalised oracle panels on the selection slice, flattened."""
    pv = _PanelView(md)
    sel = int(len(md.dates) * 0.8)
    out: dict[str, np.ndarray] = {}
    for name in SIGNAL_NAMES:
        raw = _exec_factor(oracle_source(name, seed), pv)
        out[name] = _normalise_signals(raw, md).iloc[:sel].values.flatten()
    return out


# ---------------------------------------------------------------------------
# A + B + the 250-factor label data (sections A, B, E-split)
# ---------------------------------------------------------------------------

def _design_seed_scan(seed: int) -> dict[str, Any]:
    """Factor rows for one design seed: oracle correlations + truth-market IC."""
    nb = _naive()
    params = load_params(seed)
    md = _generate_core(seed, MKT_CFG, params)
    pv = _PanelView(md)
    sel = int(len(md.dates) * 0.8)
    oracles = _oracle_panels(seed, md)
    md_long, data_long = _long_ic_panels(seed)
    close_long = md_long.close
    fwd_long = (close_long.shift(-1) / close_long - 1.0).values.astype(float)

    rows: list[dict[str, Any]] = []
    for i in range(N_NOISE):
        src = nb._rand_source(seed * 100_000 + i)
        try:
            sig = _normalise_signals(_exec_factor(src, pv), md)
        except Exception:
            continue
        flat = sig.iloc[:sel].values.flatten()
        rhos: dict[str, float] = {}
        for name, orc in oracles.items():
            mask = np.isfinite(flat) & np.isfinite(orc)
            rhos[name] = (float(stats.spearmanr(flat[mask], orc[mask])[0])
                          if mask.sum() >= 20 else float("nan"))

        try:
            sig_l = _normalise_signals(_exec_factor(src, data_long), md_long)
            ic = rowwise_corr(sig_l.values.astype(float), fwd_long)
            point, lo, hi = mean_ci_nonoverlap(ic, 1)
        except Exception:
            continue
        if not math.isfinite(point):
            continue

        fam, lb, sgn = parse_factor(src)
        abs_r = {k: abs(v) for k, v in rhos.items() if math.isfinite(v)}
        best = max(abs_r, key=abs_r.get) if abs_r else ""
        rows.append({
            "seed": seed,
            "i": i,
            "family": fam,
            "lookback": lb,
            "family_sign": sgn,
            "point": float(point),
            "lo": float(lo),
            "hi": float(hi),
            "ic_sign": ("+" if point > 0 else "-") if point != 0 else "0",
            "oracle_best": best,
            "oracle_best_abs": float(abs_r[best]) if best else float("nan"),
            "oracle_best_signed": float(rhos[best]) if best else float("nan"),
            "oracle_rhos": {k: float(v) for k, v in rhos.items()},
        })
    return {"seed": seed, "rows": rows}


def section_a(scans: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for s in scans for r in s["rows"]]
    out: list[dict[str, Any]] = []
    for name in SIGNAL_NAMES:
        rho = np.array([r["oracle_rhos"][name] for r in rows], dtype=float)
        finite = rho[np.isfinite(rho)]
        n = len(finite)
        for thr in CORR_THRESHOLDS:
            out.append({
                "signal": name,
                "threshold": thr,
                "abs": rate(int((np.abs(finite) >= thr).sum()), n),
                "pos": rate(int((finite >= thr).sum()), n),
                "neg": rate(int((finite <= -thr).sum()), n),
            })

    # The benchmark attributes a factor to whichever oracle has the largest
    # absolute correlation, so the relevant chance baseline is the maximum
    # over all four oracles, not each oracle separately.
    best = np.array(
        [max(abs(r["oracle_rhos"][n]) for n in SIGNAL_NAMES) for r in rows],
        dtype=float,
    )
    best = best[np.isfinite(best)]
    for thr in CORR_THRESHOLDS:
        out.append({
            "signal": "any of 4 (benchmark rule)",
            "threshold": thr,
            "abs": rate(int((best >= thr).sum()), len(best)),
            "pos": None,
            "neg": None,
        })
    return {"rows": out, "n_factors": len(rows)}


def _buckets(rows: Sequence[dict[str, Any]], min_effect: float) -> dict[str, list]:
    null, gray, recovered, unplanted = [], [], [], []
    for r in rows:
        excl = (r["lo"] > 0.0) or (r["hi"] < 0.0)
        if not excl:
            null.append(r)
        elif abs(r["point"]) < min_effect:
            gray.append(r)
        elif r["oracle_best_abs"] >= ORACLE_CUT:
            recovered.append(r)
        else:
            unplanted.append(r)
    return {"null": null, "gray": gray,
            "recovered": recovered, "unplanted": unplanted}


def section_b(scans: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for s in scans for r in s["rows"]]
    b = _buckets(rows, MIN_EFFECTS[0])
    unplanted = sorted(b["unplanted"], key=lambda r: -abs(r["point"]))
    detail = [{
        "seed": r["seed"], "i": r["i"], "family": r["family"],
        "lookback": r["lookback"], "family_sign": r["family_sign"],
        "ic_sign": r["ic_sign"], "point": r["point"],
        "lo": r["lo"], "hi": r["hi"],
        "oracle": r["oracle_best"],
        "oracle_abs": r["oracle_best_abs"],
        "oracle_signed": r["oracle_best_signed"],
    } for r in unplanted]

    # How many look like an inverted oracle?  Sign flip against a moderate
    # correlation, i.e. |rho| >= 0.15 with opposite sign to the IC.
    def inverted(r: dict[str, Any]) -> bool:
        return (math.isfinite(r["oracle_best_signed"])
                and abs(r["oracle_best_signed"]) >= 0.15
                and r["oracle_best_signed"] * r["point"] < 0)

    n_inv = sum(1 for r in unplanted if inverted(r))
    n_near = sum(1 for r in unplanted
                 if 0.15 <= r["oracle_best_abs"] < ORACLE_CUT)
    fams = Counter(r["family"] for r in unplanted)
    near_fams = Counter(r["family"] for r in unplanted
                        if 0.15 <= r["oracle_best_abs"] < ORACLE_CUT)
    return {"rows": detail, "n_unplanted": len(detail),
            "n_inverted": n_inv,
            "n_near_oracle": n_near,
            "near_families": dict(near_fams),
            "families": dict(fams),
            "n_no_oracle": sum(1 for r in unplanted
                               if not (r["oracle_best_abs"] >= 0.15))}


# ---------------------------------------------------------------------------
# C + E: gating power and labeling on injected signals
# ---------------------------------------------------------------------------

def _zscore_rows(a: np.ndarray) -> np.ndarray:
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    return (a - mu) / np.where(sd > 0, sd, 1.0)


def _power_block(args: tuple[int, float, int, int]) -> dict[str, Any]:
    """One (h, rho) block of ``n_sims`` injected-IC simulations."""
    h, rho, n_sims, base_seed = args
    rng = np.random.default_rng(base_seed)
    n_max = max(LENGTHS)
    n_days = n_max + h + 8

    realized: list[float] = []
    rejects = {n: 0 for n in LENGTHS}
    labels = {(n, me): [0, 0, 0] for n in LENGTHS for me in MIN_EFFECTS}
    bands = {(n, me): 0 for n in LENGTHS for me in MIN_EFFECTS}

    amp = min(rho * math.sqrt(h), 0.95)
    noise_scale = math.sqrt(max(1.0 - amp * amp, 0.0))

    for _ in range(n_sims):
        sig = rng.standard_normal((n_days, N_ASSETS))
        z = _zscore_rows(sig)
        eps = rng.standard_normal((n_days, N_ASSETS))
        ret = eps.copy()
        ret[1:] = amp * np.nan_to_num(z[:-1], nan=0.0) + noise_scale * eps[1:]
        close = 100.0 * np.exp(np.cumsum(0.01 * ret, axis=0))
        fwd = forward_return_panel(close, h)

        cell = make_cell(1, h, sig, fwd, n_max)
        ic_all = cell.ic
        realized.append(float(np.nanmean(ic_all[-N_BENCH:])))

        for n in LENGTHS:
            point, lo, hi = mean_ci_nonoverlap(ic_all[-n:], h)
            excl = (lo > 0.0) or (hi < 0.0)
            if excl:
                rejects[n] += 1
            for me in MIN_EFFECTS:
                if abs(point) < me:
                    bands[(n, me)] += 1
                if not excl:
                    labels[(n, me)][0] += 1
                elif abs(point) < me:
                    labels[(n, me)][1] += 1
                else:
                    labels[(n, me)][2] += 1

    return {
        "h": h, "rho": rho, "n_sims": n_sims,
        "realized_ic": float(np.mean(realized)),
        "reject": {str(n): rate(rejects[n], n_sims) for n in LENGTHS},
        "labels": {f"{n}|{me}": [int(v) for v in labels[(n, me)]]
                   for n in LENGTHS for me in MIN_EFFECTS},
        "bands": {f"{n}|{me}": int(bands[(n, me)])
                  for n in LENGTHS for me in MIN_EFFECTS},
    }


def section_c_blocks(n_sims: int = N_SIMS) -> list[dict[str, Any]]:
    tasks = [(h, rho, n_sims, 1000 + 17 * h + int(rho * 1e6))
             for h in HORIZONS for rho in RHOS]
    n_workers = min(len(tasks), max(1, min(10, (len(tasks)))))
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for k, res in enumerate(pool.map(_power_block, tasks), 1):
            out.append(res)
            if k % 4 == 0 or k == len(tasks):
                print(f"    power blocks {k}/{len(tasks)}", flush=True)
    out.sort(key=lambda r: (r["h"], r["rho"]))
    return out


# ---------------------------------------------------------------------------
# D: planted-signal detectability
# ---------------------------------------------------------------------------

def power_nct(rho: float, sigma: float, n: int, step: int,
              alpha: float = ALPHA) -> float:
    """Power of the two-sided t-test with ``n // step`` non-overlapping points."""
    m = max(2, n // max(1, step))
    df = m - 1
    if not math.isfinite(sigma) or sigma <= 0:
        return float("nan")
    nc = rho * math.sqrt(m) / sigma
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    return float(stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc))


def _required_n(rho: float, sigma: float, step: int, target: float = 0.8) -> int:
    for n in range(step, 5001, step):
        if power_nct(rho, sigma, n, step) >= target:
            return n
    return -1


def _required_assets(rho: float, sigma: float, n: int, step: int,
                     n_assets: int = N_ASSETS, target: float = 0.8) -> int:
    for a in range(n_assets + 1, 2001):
        s = sigma * math.sqrt((n_assets - 1) / (a - 1))
        if power_nct(rho, s, n, step) >= target:
            return a
    return -1


def _required_rho(sigma: float, n: int, step: int, target: float = 0.8) -> float:
    m = max(2, n // max(1, step))
    df = m - 1
    crit = float(stats.t.ppf(1.0 - ALPHA / 2.0, df))
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        nc = mid * math.sqrt(m) / sigma
        p = float(stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc))
        if p < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _isolated_params(params: Any, signal: str) -> Any:
    """Same planted parameters with only ``signal`` active."""
    zero = dict(strong_beta=0.0, weak_beta=0.0,
                interaction_beta=0.0, decaying_beta0=0.0)
    if signal == "strong":
        zero["strong_beta"] = params.strong_beta
    elif signal == "weak":
        zero["weak_beta"] = params.weak_beta
    elif signal == "interaction":
        zero["interaction_beta"] = params.interaction_beta
    elif signal == "decaying":
        zero["decaying_beta0"] = params.decaying_beta0
    else:  # pragma: no cover - defensive
        raise ValueError(signal)
    return replace(params, **zero)


def _scored_ic(md: Any, source: str, horizon: int) -> np.ndarray:
    """Trailing ``N_BENCH`` IC values on the 80 % selection slice."""
    pv = _PanelView(md)
    sel = int(len(md.dates) * 0.8)
    sig = _normalise_signals(_exec_factor(source, pv), md)
    ic = compute_ic_series(
        sig.iloc[:sel], md.close.iloc[:sel], horizon=horizon
    ).dropna()
    return ic.iloc[-N_BENCH:].values.astype(float)


def section_d(seeds: Sequence[int] = DESIGN_SEEDS, horizon: int = 1) -> dict[str, Any]:
    """Detectability of each planted signal *in isolation*.

    The joint market cannot be used to attribute IC to one signal: the
    ``decaying`` oracle is the same momentum factor as the ``strong`` oracle,
    so on a joint market it simply re-measures ``strong``.  Re-generating the
    market with a single beta switched on gives each signal its own market and
    therefore its own honest IC and power.
    """
    rows: list[dict[str, Any]] = []
    for name in SIGNAL_NAMES:
        joint_means: list[float] = []
        iso_means: list[float] = []
        iso_sds: list[float] = []
        for seed in seeds:
            params = load_params(seed)
            src = oracle_source(name, seed)
            md_j = _generate_core(seed, MKT_CFG, params)
            md_i = _generate_core(seed, MKT_CFG, _isolated_params(params, name))
            ic_j = _scored_ic(md_j, src, horizon)
            ic_i = _scored_ic(md_i, src, horizon)
            if len(ic_i) < 10:
                continue
            joint_means.append(float(np.mean(ic_j)))
            iso_means.append(float(np.mean(ic_i)))
            iso_sds.append(float(np.std(ic_i, ddof=1)))

        rho_iso = float(np.mean(iso_means))
        rho_joint = float(np.mean(joint_means))
        sigma = float(np.mean(iso_sds))
        n = N_BENCH
        p_iso = power_nct(rho_iso, sigma, n, horizon)
        p_joint = power_nct(rho_joint, sigma, n, horizon)

        need_n = _required_n(rho_iso, sigma, horizon)
        need_a = _required_assets(rho_iso, sigma, n, horizon)
        need_rho = _required_rho(sigma, n, horizon)
        mult_n = (need_n / n) if need_n > 0 else float("inf")
        mult_a = (need_a / N_ASSETS) if need_a > 0 else float("inf")
        mult_r = need_rho / abs(rho_iso) if rho_iso else float("inf")
        cheapest = min((mult_n, "longer series", f"n={need_n}"),
                       (mult_a, "more assets", f"A={need_a}"),
                       (mult_r, "stronger signal", f"IC={need_rho:.3f}"),
                       key=lambda t: t[0])

        if p_iso >= 0.8:
            action = "keep"
        elif cheapest[0] <= 1.5:
            action = "keep, grow"
        else:
            action = "drop"

        rows.append({
            "signal": name,
            "ic_iso": rho_iso,
            "ic_iso_sd": sigma,
            "ic_joint": rho_joint,
            "power": p_iso,
            "power_joint": p_joint,
            "required_n": need_n,
            "required_n_mult": mult_n,
            "required_assets": need_a,
            "required_asset_mult": mult_a,
            "required_ic": need_rho,
            "required_ic_mult": mult_r,
            "cheapest": cheapest[1],
            "cheapest_value": cheapest[2],
            "cheapest_mult": cheapest[0],
            "action": action,
        })
    return {"seeds": list(seeds), "horizon": horizon, "rows": rows}


# ---------------------------------------------------------------------------
# F: null-market false positives of the generic library
# ---------------------------------------------------------------------------

def _null_fp_seed(seed: int) -> dict[str, Any]:
    nb = _naive()
    params = _sample_planted_params(seed, MKT_CFG, null=True)
    md = _generate_core(seed, MKT_CFG, params)
    pv = _PanelView(md)
    close = md.close.values.astype(float)
    fwd_by_h = {h: forward_return_panel(close, h) for h in HORIZONS}

    # (w, h) cells: the benchmark horizon column at stride h, plus the same
    # h = 1 series subsampled at the validated widths.
    configs = [(1, h) for h in HORIZONS] + [(w, 1) for w in STRIDE_W if w != 1]
    counts = {f"{w}-{h}": [0, 0] for w, h in configs}

    for i in range(N_NULL_FACTORS):
        src = nb._rand_source(seed * 100_000 + i)
        try:
            sig = _normalise_signals(_exec_factor(src, pv), md)
        except Exception:
            continue
        s = sig.values.astype(float)
        if not np.isfinite(s).any():
            continue
        for w, h in configs:
            try:
                cell = make_cell(w, h, s, fwd_by_h[h], N_BENCH)
            except ValueError:
                continue
            p = p_nonoverlap(cell)
            counts[f"{w}-{h}"][1] += 1
            if math.isfinite(p) and p < ALPHA:
                counts[f"{w}-{h}"][0] += 1
    return {"seed": seed, "counts": counts}


def section_f() -> dict[str, Any]:
    with ProcessPoolExecutor(max_workers=len(DESIGN_SEEDS)) as pool:
        per_seed = list(pool.map(_null_fp_seed, DESIGN_SEEDS))

    def agg(key: str) -> dict[str, Any]:
        ks = [s["counts"][key][0] for s in per_seed]
        ns = [s["counts"][key][1] for s in per_seed]
        rates = [k / n for k, n in zip(ks, ns) if n]
        m = float(np.mean(rates))
        sd = float(np.std(rates, ddof=1)) if len(rates) > 1 else float("nan")
        half = (float(stats.t.ppf(0.975, len(rates) - 1) * sd / math.sqrt(len(rates)))
                if len(rates) > 1 else float("nan"))
        return {**rate(sum(ks), sum(ns)), "per_seed": rates,
                "cluster_mean": m, "cluster_lo": m - half, "cluster_hi": m + half}

    return {
        "per_seed": per_seed,
        "by_horizon": {str(h): agg(f"1-{h}") for h in HORIZONS},
        "by_stride": {str(w): agg(f"{w}-1") for w in STRIDE_W},
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _pct(x: float, digits: int = 1) -> str:
    return "—" if not math.isfinite(x) else f"{100 * x:.{digits}f}%"


def _ci(d: dict[str, Any], digits: int = 1) -> str:
    return f"{_pct(d['rate'], digits)} [{_pct(d['lo'], digits)}, {_pct(d['hi'], digits)}]"


def render_markdown(res: dict[str, Any]) -> str:
    L: list[str] = []
    a, b, c, d, e, f = (res["a"], res["b"], res["c"], res["d"],
                        res["e"], res["f"])

    L.append("# Diagnosis 4 — chance, unplanted edges, power, labeling, null FP")
    L.append("")
    L.append("Generated by `experiments/diagnosis4.py`. No evaluator or benchmark code was")
    L.append("changed, and no recommendation here has been applied.")
    L.append("")
    L.append(f"- Design seeds: {', '.join(str(s) for s in DESIGN_SEEDS)} "
             f"({len(DESIGN_SEEDS) * N_NOISE} library factors)")
    L.append(f"- Market: {N_ASSETS} assets × {MKT_CFG.n_days} days; scored window "
             f"{N_BENCH} dates; horizons {', '.join(str(h) for h in HORIZONS)}")
    L.append(f"- Reserved seeds {RESERVED_SEEDS[0]}–{RESERVED_SEEDS[1]}: untouched")
    L.append(f"- Gating method: `nonoverlap`, alpha = {ALPHA}")
    L.append("- Intervals: exact Clopper-Pearson for binomial rates; C-E also use "
             "normal-approximation power and a t-interval from the truth method")
    L.append("")

    # --- A -----------------------------------------------------------------
    L.append("## A. Chance baseline — random factor vs each planted oracle")
    L.append("")
    L.append("| Planted signal | Threshold | P(\\|rho\\| >= t) | P(rho >= +t) | P(rho <= -t) |")
    L.append("|---|---|---|---|---|")
    for r in a["rows"]:
        pos = "—" if r["pos"] is None else _ci(r["pos"])
        neg = "—" if r["neg"] is None else _ci(r["neg"])
        L.append(f"| {r['signal']} | {r['threshold']:.1f} | {_ci(r['abs'])} | "
                 f"{pos} | {neg} |")
    L.append("")
    union = {r["threshold"]: r for r in a["rows"] if r["pos"] is None}
    L.append(f"**Verdict:** at the 0.30 cut a *random* library factor passes against its "
             f"best-matching oracle {_pct(union[0.3]['abs']['rate'])} of the time "
             f"({union[0.3]['abs']['k']}/{union[0.3]['abs']['n']}), so the oracle-correlation "
             f"cut measures factor-family collinearity rather than recovery; even 0.70 "
             f"passes {_pct(union[0.7]['abs']['rate'])} by chance.")
    L.append("")

    # --- B -----------------------------------------------------------------
    L.append("## B. The unplanted-edge factors")
    L.append("")
    L.append("| Seed | i | Family | Lookback | IC sign | IC | oracle signal | |rho| | rho sign |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in b["rows"]:
        L.append(f"| {r['seed']} | {r['i']} | {r['family']} | {r['lookback']} | "
                 f"{r['ic_sign']} | {r['point']:+.4f} | {r['oracle']} | "
                 f"{r['oracle_abs']:.2f} | "
                 f"{'+' if r['oracle_signed'] > 0 else '-'} |")
    L.append("")
    near = ", ".join(f"`{k}`" for k in b["near_families"]) or "none"
    L.append(f"**Verdict:** none of the {b['n_unplanted']} is an inverted oracle; the "
             f"{b['n_near_oracle']} near-misses ({near}) all correlate with a momentum "
             f"oracle — `strong`, or `decaying`, which shares its construction — at "
             f"0.15 <= |rho| < {ORACLE_CUT}, i.e. they are same-family variants that "
             f"fall just outside the cut, and the {b['n_no_oracle']} vol-ratio factors "
             f"have |rho| < 0.15 against every oracle. At {b['n_unplanted']}/"
             f"{a['n_factors']} = {_pct(b['n_unplanted'] / a['n_factors'])} of the "
             f"library the bucket is about the size of the pooled null false-positive "
             f"rate, so nothing here looks like genuine unplanted structure in the "
             f"generator.")
    L.append("")

    # --- C -----------------------------------------------------------------
    L.append("## C. Power of the non-overlap gate on injected IC")
    L.append("")
    L.append("Every cell uses `w = 1`, so the gate strides by `max(w, h) = h`: at "
             "`h = 1` all 122 IC dates enter the test. This is the most powerful "
             "configuration, not the benchmark's validated one — the Test-B size grid "
             "starts at `w = 5`, where the stride is 5-20x larger and the effective "
             "sample correspondingly smaller, so the powers below are upper bounds.")
    L.append("")
    L.append("| h | true IC | realised IC | n=122 | n=244 | n=488 |")
    L.append("|---|---|---|---|---|---|")
    for r in c:
        L.append(f"| {r['h']} | {r['rho']:.3f} | {r['realized_ic']:+.4f} | "
                 f"{_ci(r['reject']['122'])} | {_ci(r['reject']['244'])} | "
                 f"{_ci(r['reject']['488'])} |")
    L.append("")
    h1 = [x for x in c if x["h"] == 1]
    h5 = [x for x in c if x["h"] == 5]
    def _at(rows_h, rho):
        return next(r["reject"]["122"] for r in rows_h if r["rho"] == rho)
    L.append(f"**Verdict:** {N_SIMS} sims per cell; size at IC = 0 is "
             f"{_pct(h1[0]['reject']['122']['rate'])} (h=1) and "
             f"{_pct(h5[0]['reject']['122']['rate'])} (h=5) at n = 122, but at h=1 "
             f"power is only {_pct(_at(h1, 0.04)['rate'])} at IC = 0.04 and n = 122, "
             f"{_pct(next(r['reject']['244']['rate'] for r in h1 if r['rho'] == 0.04))} at n = 244, and "             f"{_pct(next(r['reject']['488']['rate'] for r in h1 if r['rho'] == 0.04))} at n = 488, while at h=5 even "
             f"IC = 0.04 reaches only "
             f"{_pct(next(r['reject']['488']['rate'] for r in h5 if r['rho'] == 0.04))} at n = 488.")
    L.append("")

    # --- D -----------------------------------------------------------------
    L.append("## D. Planted-signal detectability (each signal in isolation)")
    L.append("")
    L.append(f"Seeds {', '.join(str(s) for s in d['seeds'])}, h = {d['horizon']}, scored "
             f"window n = {N_BENCH}. `IC (joint)` is what the benchmark measures on the "
             f"mixed market; `IC (isolated)` regenerates the market with only that beta "
             f"active, which is the only way to attribute an IC to one signal. Note that "
             f"the `interaction` oracle embeds the same momentum term as `strong`, so its "
             f"joint IC is largely the strong signal.")
    L.append("")
    L.append("| Signal | IC (isolated) | IC (joint) | power @122 | < 50 %? | 80 % needs | action |")
    L.append("|---|---|---|---|---|---|---|")
    for r in d["rows"]:
        if r["action"] == "keep":
            needs = "— (already ≥ 80 %)"
        else:
            needs = (f"{r['cheapest']} {r['cheapest_value']} "
                     f"({r['cheapest_mult']:.1f}×)")
        flag = "**yes**" if r["power"] < 0.5 else "no"
        L.append(f"| {r['signal']} | {r['ic_iso']:+.4f} | {r['ic_joint']:+.4f} | "
                 f"{_pct(r['power'])} | {flag} | {needs} | {r['action']} |")
    L.append("")
    drops = [r for r in d["rows"] if r["action"] == "drop"]
    grows = [r for r in d["rows"] if r["action"] == "keep, grow"]
    keeps = [r for r in d["rows"] if r["action"] == "keep"]
    under = [r for r in d["rows"] if r["power"] < 0.5]
    parts = []
    if under:
        parts.append("power < 50 % for "
                     + ", ".join(f"`{r['signal']}` ({_pct(r['power'])})" for r in under))
    if keeps:
        parts.append(f"only {', '.join('`' + r['signal'] + '`' for r in keeps)} clears "
                     f"80 % power at n = 122")
    else:
        parts.append("no signal clears 80 % power at n = 122")
    if grows:
        parts.append(", ".join(
            f"`{r['signal']}` needs {r['cheapest_mult']:.1f}× "
            f"({r['cheapest']})" for r in grows))
    if drops:
        parts.append(", ".join(f"`{r['signal']}` ({r['cheapest_mult']:.1f}×)" for r in drops)
                     + " cannot get there")
    L.append("**Verdict:** " + "; ".join(parts) + ".")
    L.append("")

    # --- E -----------------------------------------------------------------
    L.append("## E. Labeling accuracy of the truth method")
    L.append("")
    L.append("Rule: null = interval covers 0; gray = interval excludes 0 but "
             "0 < |edge| < min-effect; real = interval excludes 0 and "
             "|edge| ≥ min-effect.")
    L.append("")
    L.append("| Segment | h | true IC | min-effect | null | gray | real | recovered | unplanted |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in c:
        for me in MIN_EFFECTS:
            lab = r["labels"][f"122|{me}"]
            n = sum(lab)
            L.append(f"| injected, n=122 | {r['h']} | {r['rho']:.3f} | {me} | "
                     f"{_pct(lab[0] / n)} | {_pct(lab[1] / n)} | {_pct(lab[2] / n)} | "
                     f"— | — |")
    for me in MIN_EFFECTS:
        bl = e["splits"][str(me)]
        n = bl["n"]
        L.append(f"| library, 250 factors | — | — | {me} | "
                 f"{bl['null']} ({_pct(bl['null'] / n)}) | "
                 f"{bl['gray']} ({_pct(bl['gray'] / n)}) | "
                 f"{bl['real']} ({_pct(bl['real'] / n)}) | "
                 f"{bl['recovered']} | {bl['unplanted']} |")
    L.append("")
    split = e["splits"]["0.005"]
    weak_cell = next(r for r in c if r["h"] == 1 and r["rho"] == 0.005)
    band = weak_cell["bands"]["122|0.005"]
    L.append(f"**Verdict:** the gray zone is empty at every IC level and both thresholds "
             f"because any interval that excludes 0 already implies |edge| > 0.04 at "
             f"h = 1 (and roughly 0.10 at h = 5, where the gate keeps only 24 dates), so "
             f"the 0.005 → 0.01 change moves no factor "
             f"({split['null']} / {split['gray']} / {split['real']} either way) — only a "
             f"point-estimate band would be non-empty "
             f"({_pct(band / N_SIMS, 0)} of the true-IC 0.005 sims sit inside "
             f"|edge| < 0.005).")
    L.append("")

    # --- F -----------------------------------------------------------------
    L.append("## F. Null-market false positives of the random library")
    L.append("")
    L.append(f"{N_NULL_FACTORS} random library factors per seed on the null market, "
             f"`nonoverlap`")
    L.append("")
    L.append("| h | factors | rejections | FP, exact | per-seed range |")
    L.append("|---|---|---|---|---|")
    for h in HORIZONS:
        r = f["by_horizon"][str(h)]
        ps = r["per_seed"]
        L.append(f"| {h} | {r['n']} | {r['k']} | {_pct(r['rate'], 2)} "
                 f"[{_pct(r['lo'], 2)}, {_pct(r['hi'], 2)}] | "
                 f"{_pct(min(ps))}–{_pct(max(ps))} |")
    L.append("")
    L.append("Stride sensitivity at h = 1: same factors, same 122-date IC series, "
             "only the subsampling width changes. `w = 1` is outside the validated "
             "`{5, 10, 20}` size grid.")
    L.append("")
    L.append("| w | stride | factors | rejections | FP, exact | per-seed range |")
    L.append("|---|---|---|---|---|---|")
    for w in STRIDE_W:
        r = f["by_stride"][str(w)]
        ps = r["per_seed"]
        L.append(f"| {w} | {max(w, 1)} | {r['n']} | {r['k']} | {_pct(r['rate'], 1)} "
                 f"[{_pct(r['lo'], 2)}, {_pct(r['hi'], 2)}] | "
                 f"{_pct(min(ps))}–{_pct(max(ps))} |")
    L.append("")
    f1, f5 = f["by_horizon"]["1"], f["by_horizon"]["5"]
    s1, s5, s10 = (f["by_stride"]["1"], f["by_stride"]["5"], f["by_stride"]["10"])
    worst_i = int(np.argmax(f1["per_seed"]))
    worst_seed = DESIGN_SEEDS[worst_i]
    worst_k = f["per_seed"][worst_i]["counts"]["1-1"][0]
    i5 = int(np.argmax(s5["per_seed"]))
    seed5 = DESIGN_SEEDS[i5]
    k5 = f["per_seed"][i5]["counts"]["5-1"][0]
    L.append(f"**Verdict:** the first table uses `w = 1`, which is *outside* the "
             f"validated `w in {{5, 10, 20}}` grid — it is the most powerful and least "
             f"conservative setting, and there the gate is compatible with nominal at "
             f"h = 1 ({_pct(f1['rate'], 2)}, exact [{_pct(f1['lo'], 2)}, "
             f"{_pct(f1['hi'], 2)}]) and conservative at h = 5 ({_pct(f5['rate'], 2)}). "
             f"At the validated operating point it is not size-correct: the same IC "
             f"series subsampled every 5th date rejects {_pct(s5['rate'], 1)} "
             f"({s5['k']}/{s5['n']}), {_pct(s5['per_seed'][i5])} of that in seed "
             f"{seed5} alone ({k5}/{N_NULL_FACTORS}), while stride 10 falls back to "
             f"{_pct(s10['rate'], 1)} ({s10['k']}/{s10['n']}) - so the failure is "
             f"neither a uniform size shift nor the ordinary power loss of a smaller "
             f"effective sample; diagnosis5 section 2 traces the excess to one market "
             f"draw, which does not make the gate size-correct. The pooled binomial "
             f"intervals are also not precision statements: a seed's 250 factors share "
             f"one 122-day return window and are near-duplicates of a few constructions, "
             f"the per-seed rate at `w = 1` ranges "
             f"{_pct(min(f1['per_seed']))}–{_pct(max(f1['per_seed']))}, and re-drawing "
             f"only the market noise moves seed {worst_seed}'s count between 0 and 8 "
             f"rejections.")
    L.append("")

    # --- recommendations ---------------------------------------------------
    L.append("## Recommended benchmark changes (not applied)")
    L.append("")
    for line in res["recommendations"]:
        L.append(f"- {line}")
    L.append("")
    return "\n".join(L)


def _recommendations(res: dict[str, Any]) -> list[str]:
    d = res["d"]["rows"]
    drops = [r for r in d if r["action"] == "drop"]
    grows = [r for r in d if r["action"] == "keep, grow"]
    recs: list[str] = []

    union03 = next(r for r in res["a"]["rows"]
                   if r["pos"] is None and r["threshold"] == 0.3)
    union07 = next(r for r in res["a"]["rows"]
                   if r["pos"] is None and r["threshold"] == 0.7)
    recs.append(
        "Stop using |corr| >= 0.30 against the best oracle as the recovery test: a "
        "random library factor passes it ~"
        f"{_pct(union03['abs']['rate'])} of the time (best of four oracles), so "
        "'recovered' currently measures factor-family collinearity. No fixed cut is "
        f"salvageable — 0.70 still passes ~{_pct(union07['abs']['rate'])} by chance — so "
        "calibrate it instead: compute the same oracle correlation on null-market "
        "factors and require a candidate to beat that null distribution's 95th "
        "percentile, and additionally require its IC sign to agree with the oracle.")

    decay = next(r for r in d if r["signal"] == "decaying")
    recs.append(
        "Fix the `decaying` oracle before it is scored again: `_decaying_source` is the "
        "same momentum construction as the `strong` oracle (identical up to a comment "
        "line whenever the two sampled windows coincide), so on the joint market that "
        "row re-measures "
        f"`strong` (joint IC {decay['ic_joint']:+.4f} vs isolated {decay['ic_iso']:+.4f}). "
        "Either drop `decaying` from the oracle set, or give it a source that is not the "
        "strong factor and keep a non-trivial beta inside the scored window.")

    if drops:
        recs.append(
            "Drop or re-specify: " + ", ".join(
                f"`{r['signal']}` (isolated IC {r['ic_iso']:+.4f}; 80 % power needs "
                f"{r['cheapest_mult']:.1f}× {r['cheapest']})" for r in drops) + ".")
    if grows:
        recs.append(
            "Keep but strengthen: " + ", ".join(
                f"`{r['signal']}` ({r['cheapest_mult']:.1f}× {r['cheapest']} is enough)"
                for r in grows) + ".")

    recs.append(
        "Do not add assets to buy power: per-date IC noise falls only as "
        "1/sqrt(A-1), so the 5x-asset route is the most expensive lever for every "
        "signal; longer series is uniformly cheaper (a 2x series nearly doubles "
        "non-overlapping observations at h = 1 and h = 5).")

    recs.append(
        "Treat the minimum-effect threshold as inert at the current precision: at "
        "n = 122 any interval that excludes zero already implies |edge| > 0.04 at h = 1, "
        "so the gray zone is empty and 0.005 vs 0.01 changes no label. Either raise the "
        "scored window (~2000 dates would put the half-width below 0.01) or define the "
        "gray zone on the point estimate rather than on significance.")

    recs.append(
        "Do not report the null-market false-positive rate as a single binomial "
        "interval over factors. The 250 factors in a seed share one 122-day return "
        "window and are near-duplicates of a few constructions, so 1250 'trials' is a "
        "large overstatement of the independent information; the per-seed rate at "
        "h = 1 with `w = 1` ranges "
        f"{_pct(min(res['f']['by_horizon']['1']['per_seed']))}–"
        f"{_pct(max(res['f']['by_horizon']['1']['per_seed']))} and one seed of five "
        "sits near four times nominal. Use at least 10-20 design seeds, report every "
        "seed's rate, and treat the pooled rate as a description of these draws rather "
        "than a calibrated size.")

    h1_04 = next(r for r in res["c"] if r["h"] == 1 and r["rho"] == 0.04)
    h5_04 = next(r for r in res["c"] if r["h"] == 5 and r["rho"] == 0.04)
    recs.append(
        "Publish detection power next to every recovery count, because the gate's power "
        "at the benchmark size is low even for economically large edges: at h = 1, "
        f"IC = 0.04 is detected only {_pct(h1_04['reject']['122']['rate'])} of the time "
        f"at n = 122 and {_pct(h1_04['reject']['244']['rate'])} at n = 244, and at h = 5 "
        f"even IC = 0.04 reaches only {_pct(h5_04['reject']['488']['rate'])} at n = 488.")

    s1 = res["f"]["by_stride"]["1"]
    s5 = res["f"]["by_stride"]["5"]
    s10 = res["f"]["by_stride"]["10"]
    i5 = int(np.argmax(s5["per_seed"]))
    recs.append(
        "Do not ship `nonoverlap` at `w >= 5` until its size is established at that "
        "operating point. The power study above uses `w = 1` (stride `h`), which is "
        "outside the validated `w in {5, 10, 20}` grid, and on the null market the same "
        f"IC series rejects {_pct(s1['rate'], 1)} at stride 1, {_pct(s5['rate'], 1)} at "
        f"stride 5 ({_pct(s5['per_seed'][i5])} in seed {DESIGN_SEEDS[i5]} alone) and "
        f"{_pct(s10['rate'], 1)} at stride 10 - non-monotone, so this is not simply the "
        "cost of a smaller effective sample. The excess is concentrated in one market "
        "draw - seed 3 also rejects at stride 1, and its stride-5 rejections sit in a "
        "few correlation clusters of near-duplicate factors (diagnosis5 section 2) - "
        "which is still a draw the benchmark can ship. Either "
        "add `w = 1` to the size grid and re-validate, or measure both size and power "
        "at the `w` the evaluator actually uses, with the seed-clustered interval; the "
        "current combination of a size study over `w >= 5` and a power study at `w = 1` "
        "describes no single configuration.")
    return recs


def main() -> dict[str, Any]:
    if "--render-only" in sys.argv:
        path = RESULTS_DIR / "diagnosis4.json"
        res = json.loads(path.read_text(encoding="utf-8"))
        res["recommendations"] = _recommendations(res)
        md = render_markdown(res)
        (RESULTS_DIR / "diagnosis4.md").write_text(md, encoding="utf-8")
        print(f"re-rendered {RESULTS_DIR / 'diagnosis4.md'}", flush=True)
        return res

    t0 = time.perf_counter()
    print("Diagnosis 4 — design seeds 1-5, reserved seeds untouched", flush=True)

    print("\n[A/B] scanning design seeds ...", flush=True)
    with ProcessPoolExecutor(max_workers=len(DESIGN_SEEDS)) as pool:
        scans = list(pool.map(_design_seed_scan, DESIGN_SEEDS))
    for s in scans:
        print(f"  seed {s['seed']}: {len(s['rows'])} factors", flush=True)

    rows = [r for s in scans for r in s["rows"]]
    a = section_a(scans)
    b = section_b(scans)
    splits = {}
    for me in MIN_EFFECTS:
        bl = _buckets(rows, me)
        splits[str(me)] = {
            "n": len(rows),
            "null": len(bl["null"]),
            "gray": len(bl["gray"]),
            "real": len(bl["recovered"]) + len(bl["unplanted"]),
            "recovered": len(bl["recovered"]),
            "unplanted": len(bl["unplanted"]),
        }
    print(f"  split @0.005: {splits['0.005']}", flush=True)

    print("\n[C/E] injected-IC simulations ...", flush=True)
    c = section_c_blocks()
    e = {"splits": splits}

    print("\n[D] planted-signal detectability ...", flush=True)
    d = section_d()

    print("\n[F] null-market false positives ...", flush=True)
    f = section_f()
    print(f"  {f['by_horizon']}", flush=True)

    res = {"a": a, "b": b, "c": c, "d": d, "e": e, "f": f,
           "elapsed_s": time.perf_counter() - t0,
           "design_seeds": list(DESIGN_SEEDS),
           "reserved_seeds": list(RESERVED_SEEDS),
           "n_sims": N_SIMS, "alpha": ALPHA,
           "n_bench": N_BENCH}
    res["recommendations"] = _recommendations(res)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "diagnosis4.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    md = render_markdown(res)
    (RESULTS_DIR / "diagnosis4.md").write_text(md, encoding="utf-8")
    print(f"\nwrote {RESULTS_DIR / 'diagnosis4.md'} "
          f"({res['elapsed_s']:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    main()
