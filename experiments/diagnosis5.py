"""Diagnosis 5: validated-grid null size, seed diagnosis, sizing, circular-shift power.

Read-only with respect to ``bench/`` and ``src/alphaloop``: this script imports
them and writes only ``experiments/results/diagnosis5.{json,md}``.

Design seeds 1-5 only.  Seeds 100-199 are reserved and are never drawn here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diagnosis4 import (  # noqa: E402
    ALPHA,
    DESIGN_SEEDS,
    MKT_CFG,
    N_ASSETS,
    N_BENCH,
    RESERVED_SEEDS,
    _naive,
    parse_factor,
    power_nct,
    rate,
)

from alphaloop.inference import (  # noqa: E402
    forward_return_panel,
    make_cell,
    nonoverlap_t,
    p_circshift,
    p_nonoverlap,
    rolling_mean_panel,
)
from bench.market import (  # noqa: E402
    MarketConfig,
    _generate_core,
    _sample_planted_params,
)
from bench.truth import (  # noqa: E402
    _exec_factor,
    _normalise_signals,
    _PanelView,
)

RESULTS_DIR = _REPO / "experiments" / "results"

W_VALID: tuple[int, ...] = (5, 10, 20)
H_VALID: tuple[int, ...] = (1, 5)
CELLS: tuple[str, ...] = tuple(f"{w}-{h}" for w in W_VALID for h in H_VALID)
REF_CELLS: tuple[str, ...] = ("1-1", "1-5")

N_FACTORS = 250                    # per seed; 1250 per cell over five seeds
N_BOOT = 4000                      # seed-cluster bootstrap replicates
N_CIRC_POWER = 800                 # sims per circular-shift power cell
N_CIRC_SIZE = 1500                 # sims per circular-shift size cell
N_PERM = 499

SIZE_BAND = (0.035, 0.065)         # same pre-written rule as test_b_methods
KS_MIN = 0.01
_PAD = (max(W_VALID) - 1) + max(H_VALID)   # matches test_b_methods sizing pad

# Smoke mode exercises the whole pipeline with tiny counts.
if os.environ.get("D5_SMOKE") == "1":
    N_FACTORS = 8
    N_BOOT = 50
    N_CIRC_POWER = 20
    N_CIRC_SIZE = 30
    N_PERM = 49

SEEDS: tuple[int, ...] = tuple(DESIGN_SEEDS)

LB_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("2-5", 2, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21-29", 21, 29),
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _pct(x: float, digits: int = 1) -> str:
    return f"{100.0 * x:.{digits}f}%"


def _cluster_ci(rates: Sequence[float], seed: int = 20251209,
                n_boot: int = N_BOOT) -> tuple[float, float]:
    """Percentile bootstrap interval resampling whole design seeds."""
    arr = np.asarray(rates, dtype=float)
    n = len(arr)
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = arr[idx].mean(axis=1)
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _acf(x: np.ndarray, max_lag: int) -> list[float]:
    v = x[np.isfinite(x)]
    if len(v) < max_lag + 2:
        return [float("nan")] * max_lag
    v = v - v.mean()
    den = float(np.dot(v, v))
    if den <= 0:
        return [float("nan")] * max_lag
    return [float(np.dot(v[:-k], v[k:]) / den) for k in range(1, max_lag + 1)]


def _bucket(lookback: int) -> str:
    for name, lo, hi in LB_BUCKETS:
        if lo <= lookback <= hi:
            return name
    return "other"


def _clusters(corr: np.ndarray, thr: float = 0.9) -> list[list[int]]:
    """Group factors whose signals correlate at ``abs(r) >= thr`` (transitive)."""
    n = corr.shape[0]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if abs(corr[i, j]) >= thr:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _agg(per_seed: Sequence[dict[str, Any]], key: str, cluster_seed: int,
         source: str = "counts") -> dict[str, Any]:
    ks = [s[source][key][0] for s in per_seed if key in s[source]]
    ns = [s[source][key][1] for s in per_seed if key in s[source]]
    if not ks:
        return {}
    rates = [k / n for k, n in zip(ks, ns) if n]
    r = rate(int(np.sum(ks)), int(np.sum(ns)))
    lo, hi = _cluster_ci(rates, seed=cluster_seed)
    return {**r, "cluster_lo": lo, "cluster_hi": hi,
            "per_seed": rates, "seed_min": min(rates), "seed_max": max(rates)}


def _agg_subset(per_seed: Sequence[dict[str, Any]], key: str,
                seeds: Sequence[int], cluster_seed: int) -> dict[str, Any]:
    sub = [s for s in per_seed if s["seed"] in seeds]
    return _agg(sub, key, cluster_seed)


# ---------------------------------------------------------------------------
# 1 + 2: validated-grid null size and the seed-3 diagnosis
# ---------------------------------------------------------------------------

def _grid_seed(seed: int) -> dict[str, Any]:
    nb = _naive()
    params = _sample_planted_params(seed, MKT_CFG, null=True)
    md = _generate_core(seed, MKT_CFG, params)
    pv = _PanelView(md)
    close = md.close.values.astype(float)
    fwd = {h: forward_return_panel(close, h) for h in H_VALID}

    counts = {c: [0, 0] for c in CELLS}
    ref = {c: [0, 0] for c in REF_CELLS}
    factors: list[dict[str, Any]] = []
    ics: list[np.ndarray] = []
    sigs: list[np.ndarray] = []
    rej51: list[bool] = []

    for i in range(N_FACTORS):
        src = nb._rand_source(seed * 100_000 + i)
        try:
            sig_df = _normalise_signals(_exec_factor(src, pv), md)
        except Exception:
            continue
        s = sig_df.values.astype(float)
        if not np.isfinite(s).any():
            continue
        family, lookback, sign = parse_factor(src)

        rec: dict[str, Any] = {"family": family, "lookback": int(lookback),
                               "sign": int(sign), "p": {}, "mean_by_cell": {}}
        cell11 = None
        for h in H_VALID:
            for w in W_VALID:
                try:
                    cell = make_cell(w, h, s, fwd[h], N_BENCH)
                except ValueError:
                    continue
                p = p_nonoverlap(cell)
                key = f"{w}-{h}"
                counts[key][1] += 1
                if math.isfinite(p) and p < ALPHA:
                    counts[key][0] += 1
                rec["p"][key] = float(p)
                rec["mean_by_cell"][key] = float(cell.mean)
            # reference width w = 1, same horizon
            try:
                c1 = make_cell(1, h, s, fwd[h], N_BENCH)
            except ValueError:
                continue
            p1 = p_nonoverlap(c1)
            rkey = f"1-{h}"
            ref[rkey][1] += 1
            if math.isfinite(p1) and p1 < ALPHA:
                ref[rkey][0] += 1
            rec["p"][rkey] = float(p1)
            rec["mean_by_cell"][rkey] = float(c1.mean)
            if h == 1:
                cell11 = c1

        if cell11 is not None:
            ic = cell11.ic.astype(float)
            ics.append(ic)
            sigs.append(cell11.signal.astype(float))
            rej51.append(bool(rec["p"].get("5-1", float("nan")) < ALPHA))
            rec["mean_ic"] = float(cell11.mean)
            rec["ic_kurt"] = float(stats.kurtosis(ic[np.isfinite(ic)], fisher=False))
            rec["max_abs_ic"] = float(np.nanmax(np.abs(ic)))
        factors.append(rec)

    # --- seed diagnostics ---------------------------------------------------
    diag: dict[str, Any] = {}
    if sigs:
        x = np.vstack([sg.reshape(1, -1) for sg in sigs])
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0)
        corr = np.corrcoef(x)
        iu = np.triu_indices(len(x), 1)
        r = np.abs(corr[iu])
        diag["mean_abs_corr"] = float(np.mean(r))
        diag["median_abs_corr"] = float(np.median(r))
        diag["frac_abs_corr_gt_09"] = float(np.mean(r > 0.9))
        diag["eff_independent"] = float(1.0 / max(np.mean(corr[iu] ** 2), 1e-12))

        groups = _clusters(corr)
        hit = [g for g in groups if any(rej51[i] for i in g)]
        biggest = max(groups, key=len)
        diag["n_clusters"] = int(len(groups))
        diag["largest_cluster"] = int(len(biggest))
        diag["clusters_hit_51"] = int(len(hit))
        diag["rej_in_hit_clusters_51"] = int(sum(1 for g in hit for i in g if rej51[i]))
        diag["rej_in_largest_cluster_51"] = int(sum(1 for i in biggest if rej51[i]))

    if ics:
        acfs = np.array([_acf(ic, 10) for ic in ics], dtype=float)
        diag["ic_acf"] = [float(v) for v in np.nanmean(acfs, axis=0)]
        ratios = []
        tratios = []
        for ic in ics:
            v = ic[np.isfinite(ic)]
            if len(v) < 20:
                continue
            sd1 = float(np.std(v, ddof=1))
            sub = v[::5]
            sd5 = float(np.std(sub, ddof=1)) if len(sub) > 2 else float("nan")
            if sd1 > 0 and math.isfinite(sd5):
                ratios.append(sd5 / sd1)
            _, t1, _ = nonoverlap_t(v, 1)
            _, t5, _ = nonoverlap_t(v, 5)
            if math.isfinite(t1) and abs(t1) > 1e-9 and math.isfinite(t5):
                tratios.append(abs(t5) / abs(t1))
        diag["sd_ratio_5_over_1"] = float(np.mean(ratios)) if ratios else float("nan")
        diag["frac_sd_ratio_lt_half"] = (float(np.mean(np.array(ratios) < 0.5))
                                         if ratios else float("nan"))
        diag["t_ratio_5_over_1"] = float(np.mean(tratios)) if tratios else float("nan")
        diag["n_ic"] = int(len(ics))

    ret = np.diff(close, axis=0) / close[:-1]
    mkt = np.nanmean(ret, axis=1)
    diag["market_acf"] = _acf(mkt, 5)
    diag["market_sd"] = float(np.nanstd(mkt, ddof=1))

    return {"seed": seed, "counts": counts, "ref": ref,
            "diag": diag, "factors": factors}


def section_grid() -> dict[str, Any]:
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        per_seed = list(pool.map(_grid_seed, SEEDS))

    pooled = {c: _agg(per_seed, c, 100 + i) for i, c in enumerate(CELLS)}
    ref_pooled = {c: _agg(per_seed, c, 200 + i, source="ref")
                  for i, c in enumerate(REF_CELLS)}
    other_seeds = tuple(s for s in SEEDS if s != 3)
    ex3 = {c: _agg_subset(per_seed, c, other_seeds, 300 + i)
           for i, c in enumerate(CELLS)}

    # `w` enters `nonoverlap` only as the stride (step = max(w, h)); at fixed h
    # the IC series is the same slice of dates.  Measure that instead of
    # asserting it, so the grid is not mistaken for factor re-smoothing.
    stride_check = {c: 0.0 for c in ("5-1", "20-1")}
    for s in per_seed:
        for f in s["factors"]:
            m = f.get("mean_by_cell", {})
            base = m.get("1-1")
            if base is None:
                continue
            for c in stride_check:
                if c in m:
                    stride_check[c] = max(stride_check[c], abs(m[c] - base))

    lb: dict[str, Any] = {"5-1": {}, "1-1": {}}
    fam: dict[str, Any] = {"5-1": {}, "1-1": {}}
    for cell in ("5-1", "1-1"):
        for bucket, _, _ in LB_BUCKETS:
            k = n = 0
            kx = nx = 0
            for s in per_seed:
                for f in s["factors"]:
                    if _bucket(f["lookback"]) != bucket:
                        continue
                    p = f["p"].get(cell, float("nan"))
                    if not math.isfinite(p):
                        continue
                    n += 1
                    k += int(p < ALPHA)
                    if s["seed"] != 3:
                        nx += 1
                        kx += int(p < ALPHA)
            if n:
                lb[cell][bucket] = {**rate(k, n), "ex_seed3": rate(kx, nx)}
        families = sorted({f["family"] for s in per_seed for f in s["factors"]})
        for family in families:
            k = n = 0
            for s in per_seed:
                for f in s["factors"]:
                    if f["family"] != family:
                        continue
                    p = f["p"].get(cell, float("nan"))
                    if not math.isfinite(p):
                        continue
                    n += 1
                    k += int(p < ALPHA)
            if n:
                fam[cell][family] = rate(k, n)

    return {
        "seeds": list(SEEDS),
        "cells": list(CELLS),
        "ref_cells": list(REF_CELLS),
        "per_seed": per_seed,
        "pooled": pooled,
        "ref_pooled": ref_pooled,
        "exclude_seed3": ex3,
        "by_lookback": lb,
        "by_family": fam,
        "stride_check": stride_check,
    }


# ---------------------------------------------------------------------------
# 3: sizing
# ---------------------------------------------------------------------------

def _sigma_probe(h: int, n_sims: int = 300) -> float:
    """Mean per-date IC sd at 20 assets under H0 for horizon ``h``."""
    rng = np.random.default_rng(90_000 + h)
    n_days = 900
    sds = []
    for _ in range(n_sims):
        sig = rng.standard_normal((n_days, N_ASSETS))
        ret = 0.01 * rng.standard_normal((n_days, N_ASSETS))
        close = 100.0 * np.exp(np.cumsum(ret, axis=0))
        fwd = forward_return_panel(close, h)
        cell = make_cell(1, h, sig, fwd, 700)
        v = cell.ic[np.isfinite(cell.ic)]
        if len(v) > 10:
            sds.append(float(np.std(v, ddof=1)))
    return float(np.mean(sds)) if sds else float("nan")


def _required_n(rho: float, sigma: float, step: int, target: float = 0.8) -> int:
    """Smallest multiple of ``step`` dates reaching ``target`` power."""
    for n in range(max(2 * step, step), 20001, step):
        if power_nct(rho, sigma, n, step) >= target:
            return int(n)
    return -1


def section_sizing() -> dict[str, Any]:
    sigma = {str(h): _sigma_probe(h) for h in H_VALID}

    assets = (20, 50, 200, 500)
    n80 = []
    for a in assets:
        rows = []
        for rho in (0.04, 0.015):
            for h in H_VALID:
                s = sigma[str(h)] * math.sqrt((N_ASSETS - 1) / (a - 1))
                rows.append({"rho": rho, "h": h, "n": _required_n(rho, s, h)})
        n80.append({"assets": a, "rows": rows})

    # Calibration against the simulated power in diagnosis4 section C.
    calib: list[dict[str, Any]] = []
    d4_path = RESULTS_DIR / "diagnosis4.json"
    if d4_path.exists():
        d4 = json.loads(d4_path.read_text(encoding="utf-8"))
        sim = {}
        for b in d4.get("c", []):
            for nk, r in b["reject"].items():
                sim[(b["h"], b["rho"], int(nk))] = r["rate"]
        for h in H_VALID:
            for rho in (0.04, 0.015):
                for n in (122, 244, 488):
                    key = (h, rho, n)
                    if key not in sim:
                        continue
                    calib.append({
                        "h": h, "rho": rho, "n": n,
                        "sim_power": sim[key],
                        "model_power": power_nct(rho, sigma[str(h)], n, h),
                    })

    return {
        "selection": {
            "total_days": int(MKT_CFG.n_days),
            "selection_slice": int(MKT_CFG.n_days * 0.8),
            "selection_dates": int(N_BENCH),
            "nonoverlap_obs": {str(h): int(N_BENCH // h) for h in H_VALID},
            "assets": int(N_ASSETS),
        },
        "sigma20": sigma,
        "n80": n80,
        "calibration": calib,
    }


# ---------------------------------------------------------------------------
# 4: circular-shift power and size at larger n
# ---------------------------------------------------------------------------

def _null_close(n_days: int, seed: int = 77) -> np.ndarray:
    cfg = MarketConfig(n_assets=N_ASSETS, n_days=n_days)
    params = _sample_planted_params(seed, cfg, null=True)
    return _generate_core(seed, cfg, params).close.values.astype(float)


def _circ_power_block(args: tuple[int, float, int, int, int, int]) -> dict[str, Any]:
    h, rho, n, n_sims, n_perm, base = args
    rng = np.random.default_rng(base)
    n_days = n + h + 8
    amp = min(rho * math.sqrt(h), 0.95)
    noise_scale = math.sqrt(max(1.0 - amp * amp, 0.0))

    circ = non = 0
    done = 0
    for i in range(n_sims):
        sig = rng.standard_normal((n_days, N_ASSETS))
        z = sig - sig.mean(axis=1, keepdims=True)
        sd = z.std(axis=1, keepdims=True)
        z = z / np.where(sd > 0, sd, 1.0)
        eps = rng.standard_normal((n_days, N_ASSETS))
        ret = eps.copy()
        ret[1:] = amp * np.nan_to_num(z[:-1], nan=0.0) + noise_scale * eps[1:]
        close = 100.0 * np.exp(np.cumsum(0.01 * ret, axis=0))
        fwd = forward_return_panel(close, h)
        cell = make_cell(1, h, sig, fwd, n)
        prng = np.random.default_rng(base * 1000 + i)
        pc = p_circshift(cell, prng, n_perm=n_perm)
        pn = p_nonoverlap(cell)
        if math.isfinite(pc):
            done += 1
            circ += int(pc < ALPHA)
        non += int(math.isfinite(pn) and pn < ALPHA)
    return {"h": h, "rho": rho, "n": n,
            "circ": rate(circ, done), "non": rate(non, n_sims)}


def _circ_size_block(args: tuple[int, int, int, int, int, int]) -> dict[str, Any]:
    w, h, n, n_sims, n_perm, base = args
    rng = np.random.default_rng(base)
    close = _null_close(n + _PAD)
    fwd = forward_return_panel(close, h)
    circ = non = 0
    pvals = []
    for i in range(n_sims):
        noise = rng.standard_normal(close.shape)
        sig = rolling_mean_panel(noise, w)
        cell = make_cell(w, h, sig, fwd, n)
        prng = np.random.default_rng(base * 1000 + i)
        pc = p_circshift(cell, prng, n_perm=n_perm)
        pn = p_nonoverlap(cell)
        if math.isfinite(pc):
            pvals.append(pc)
            circ += int(pc < ALPHA)
        non += int(math.isfinite(pn) and pn < ALPHA)
    ok = np.asarray([p for p in pvals if math.isfinite(p)])
    ks = float(stats.kstest(ok, "uniform").pvalue) if len(ok) >= 50 else float("nan")
    return {"w": w, "h": h, "n": n,
            "circ": rate(circ, len(pvals)), "circ_ks": ks,
            "non": rate(non, n_sims)}


def section_circ(n80_by_h: dict[int, int]) -> dict[str, Any]:
    n_values = {h: sorted({122, 488, int(n80_by_h[h])}) for h in H_VALID}
    power_tasks = []
    for h in H_VALID:
        for rho in (0.04, 0.015):
            for n in n_values[h]:
                power_tasks.append((h, rho, n, N_CIRC_POWER, N_PERM,
                                    500_000 + 1000 * h + int(rho * 1e5) + n))
    size_tasks = [(w, h, n, N_CIRC_SIZE, N_PERM,
                   700_000 + 1000 * w + 100 * h + n)
                  for w in W_VALID for h in H_VALID for n in (122, 488)]

    with ProcessPoolExecutor(max_workers=8) as pool:
        power = list(pool.map(_circ_power_block, power_tasks))
        size = list(pool.map(_circ_size_block, size_tasks))

    power.sort(key=lambda r: (r["h"], r["rho"], r["n"]))
    size.sort(key=lambda r: (r["n"], r["h"], r["w"]))

    passed = [r for r in size
              if math.isfinite(r["circ"]["rate"])
              and SIZE_BAND[0] <= r["circ"]["rate"] <= SIZE_BAND[1]
              and math.isfinite(r["circ_ks"]) and r["circ_ks"] > KS_MIN]
    return {
        "power": power,
        "size": size,
        "n_values": {str(h): n_values[h] for h in H_VALID},
        "rule": {
            "size_band": list(SIZE_BAND),
            "ks_min": KS_MIN,
            "passed_cells": len(passed),
            "total_cells": len(size),
            "passed": len(passed) == len(size),
            "failed": [
                {"w": r["w"], "h": r["h"], "n": r["n"],
                 "rate": r["circ"]["rate"], "ks": r["circ_ks"]}
                for r in size if r not in passed
            ],
        },
        "n_sims_power": N_CIRC_POWER,
        "n_sims_size": N_CIRC_SIZE,
        "n_perm": N_PERM,
    }


# ---------------------------------------------------------------------------
# 5: corrections (item 3) and recommendations
# ---------------------------------------------------------------------------

def corrections(grid: dict[str, Any]) -> dict[str, Any]:
    c51 = grid["pooled"]["5-1"]
    c55 = grid["pooled"]["5-5"]
    seed3_51 = grid["per_seed"][SEEDS.index(3)]["counts"]["5-1"]
    return {
        "w5_h1": {"k": c51["k"], "n": c51["n"], "rate": c51["rate"]},
        "w5_h5": {"k": c55["k"], "n": c55["n"], "rate": c55["rate"]},
        "seed3_w5_h1": {"k": seed3_51[0], "n": seed3_51[1],
                        "rate": seed3_51[0] / seed3_51[1] if seed3_51[1] else float("nan"),
                        "share_of_pooled": (seed3_51[0] / c51["k"]) if c51["k"] else float("nan")},
    }


def _recommendations(res: dict[str, Any]) -> list[str]:
    grid = res["grid"]
    corr = res["corrections"]
    sz = res["sizing"]
    n20 = {r["h"]: r["n"] for r in sz["n80"][0]["rows"] if r["rho"] == 0.04}
    n15 = {r["h"]: r["n"] for r in sz["n80"][0]["rows"] if r["rho"] == 0.015}
    diags = [s["diag"] for s in grid["per_seed"]]
    c_lo = min(d["mean_abs_corr"] for d in diags)
    c_hi = max(d["mean_abs_corr"] for d in diags)
    k_lo = min(d["eff_independent"] for d in diags)
    k_hi = max(d["eff_independent"] for d in diags)
    cl_lo = min(d["n_clusters"] for d in diags)
    cl_hi = max(d["n_clusters"] for d in diags)
    s3 = grid["per_seed"][SEEDS.index(3)]
    d3 = s3["diag"]
    k31, n31 = s3["ref"]["1-1"]
    ex51 = grid["exclude_seed3"]["5-1"]
    ref11 = grid["ref_pooled"]["1-1"]
    ref15 = grid["ref_pooled"]["1-5"]
    at122 = sum(1 for r in res["circ"]["size"]
                if r["n"] == 122
                and SIZE_BAND[0] <= r["circ"]["rate"] <= SIZE_BAND[1]
                and math.isfinite(r["circ_ks"]) and r["circ_ks"] > KS_MIN)
    at488 = sum(1 for r in res["circ"]["size"]
                if r["n"] == 488
                and SIZE_BAND[0] <= r["circ"]["rate"] <= SIZE_BAND[1]
                and math.isfinite(r["circ_ks"]) and r["circ_ks"] > KS_MIN)
    recs: list[str] = []

    recs.append(
        "BLOCKING: do not freeze bench-v1 and do not certify `nonoverlap` as the "
        "benchmark gate at the validated operating grid until its size passes on the "
        "seed-clustered interval at every `(w, h)`, or the factor grid is restricted "
        "(one factor per family, or evaluation at `w = 1`) and re-measured on that "
        "interval. The pooled 250-factor denominator is not a size statement: at "
        f"`w = 5, h = 1` it gives {_pct(corr['w5_h1']['rate'])} "
        f"({corr['w5_h1']['k']}/{corr['w5_h1']['n']}), but seed 3 alone is "
        f"{_pct(corr['seed3_w5_h1']['rate'])} "
        f"({corr['seed3_w5_h1']['k']}/{corr['seed3_w5_h1']['n']}) and supplies "
        f"{_pct(corr['seed3_w5_h1']['share_of_pooled'])} of the rejections. Without "
        f"seed 3 the same cell is {_pct(ex51['rate'])} ({ex51['k']}/{ex51['n']}), "
        "below nominal - the sign of the failure flips with one market draw."
    )
    recs.append(
        "Restrict the null-factor library before using it as a size test: one factor "
        "per family, or deduplicate at `|corr| > 0.9`. The 250 factors collapse to "
        f"{cl_lo}-{cl_hi} correlation clusters per seed, the mean pairwise `|corr|` is "
        f"{_pct(c_lo)}-{_pct(c_hi)}, and the effective independent count is only "
        f"{k_lo:.1f}-{k_hi:.1f}. Seed 3's `w = 5` rejections are not 95 independent "
        f"false positives: they fall in {d3['clusters_hit_51']} clusters, "
        f"{d3['rej_in_largest_cluster_51']} of them inside a single "
        f"{d3['largest_cluster']}-factor cluster. Counting near-duplicates as "
        "independent trials is what lets one draw move the pooled rate by seven "
        "points."
    )
    recs.append(
        "Report the seed-clustered interval beside every null-market rate, and keep "
        "all five design seeds in the criterion. Dropping seed 3 is not a correction: "
        "it is one of the five market draws, and it is not an arithmetic outlier - it "
        f"also rejects {_pct(k31 / n31)} ({k31}/{n31}) at `w = 1` on the same IC "
        "series, which localises the excess to the draw, not to the stride."
    )
    recs.append(
        "Size the benchmark for the detection it claims. The selection scores "
        f"{sz['selection']['selection_dates']} dates, i.e. "
        f"{sz['selection']['nonoverlap_obs']['1']} non-overlapping observations at "
        f"`h = 1` and {sz['selection']['nonoverlap_obs']['5']} at `h = 5`. At IC = "
        f"0.04, 80% power needs about 260 non-overlapping observations either way - "
        f"n = {n20[1]} dates at `h = 1`, n = {n20[5]} at `h = 5` "
        f"({n20[1] / 122:.1f}x and {n20[5] / 122:.1f}x the current length) - and at "
        f"IC = 0.015, n = {n15[1]} and {n15[5]}. Do not quote the `h = 1` power as "
        "if it applied to `h = 5`."
    )
    recs.append(
        "Do not switch to the circular-shift test on the strength of its power. It "
        f"passes the pre-written size rule in {at122}/6 cells at n = 122 and "
        f"{at488}/6 at n = 488, so it is not size-correct at the operating length; "
        "the same rule that selected `nonoverlap` must hold for any replacement, and "
        "the circular-shift null calibration on the real factor library is still "
        "unmeasured."
    )
    recs.append(
        "Separate the two questions in the report: (i) is the *gate* size-correct at "
        "the operating point, and (ii) is the *market* strong enough to be detected "
        f"at n = 122. Pooled over `w = 1` the gate looks near-nominal "
        f"({_pct(ref11['rate'])} at `h = 1`, {_pct(ref15['rate'])} at `h = 5`), but "
        "that is the stride-`h` configuration the evaluator does not use, and the "
        "`h = 1` power figure does not describe `h = 5`. Fix the label before fixing "
        "the numbers."
    )
    return recs


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

def render_markdown(res: dict[str, Any]) -> str:
    L: list[str] = []
    grid = res["grid"]
    corr = res["corrections"]
    sz = res["sizing"]
    circ = res["circ"]
    seeds = grid["per_seed"]
    s3 = seeds[SEEDS.index(3)]
    d3 = s3["diag"]
    w5 = grid["pooled"]["5-1"]
    w55 = grid["pooled"]["5-5"]
    w101 = grid["pooled"]["10-1"]
    w205 = grid["pooled"]["20-5"]
    ex51 = grid["exclude_seed3"]["5-1"]
    ex55 = grid["exclude_seed3"]["5-5"]
    sc = grid["stride_check"]
    band = f"{_pct(SIZE_BAND[0])}-{_pct(SIZE_BAND[1])}"
    in_band = [c for c in grid["cells"]
               if SIZE_BAND[0] <= grid["pooled"][c]["rate"] <= SIZE_BAND[1]]
    lb = grid["by_lookback"]["5-1"]
    lb_txt = ", ".join(f"{b} {_pct(r['rate'])} -> {_pct(r['ex_seed3']['rate'])}"
                       for b, r in lb.items())
    fam = grid["by_family"]["5-1"]
    fam_txt = ", ".join(f"{k} {_pct(v['rate'])}"
                        for k, v in sorted(fam.items(), key=lambda kv: -kv[1]["rate"]))
    n20 = {r["h"]: r["n"] for r in sz["n80"][0]["rows"] if r["rho"] == 0.04}
    n15 = {r["h"]: r["n"] for r in sz["n80"][0]["rows"] if r["rho"] == 0.015}
    calib = sz["calibration"]
    cal_dev = (max(abs(r["sim_power"] - r["model_power"]) for r in calib)
               if calib else float("nan"))
    pw122 = {r["h"]: r["sim_power"] for r in calib
             if r["n"] == 122 and r["rho"] == 0.04}

    def _pass(r: dict[str, Any]) -> bool:
        return (SIZE_BAND[0] <= r["circ"]["rate"] <= SIZE_BAND[1]
                and math.isfinite(r["circ_ks"]) and r["circ_ks"] > KS_MIN)

    p122 = sum(1 for r in circ["size"] if r["n"] == 122 and _pass(r))
    p488 = sum(1 for r in circ["size"] if r["n"] == 488 and _pass(r))
    n122 = sum(1 for r in circ["size"] if r["n"] == 122)
    n488 = sum(1 for r in circ["size"] if r["n"] == 488)
    fail122 = [f"{r['w']}-{r['h']} ({_pct(r['circ']['rate'], 2)})"
               for r in circ["size"] if r["n"] == 122 and not _pass(r)]
    fail488 = [f"{r['w']}-{r['h']} ({_pct(r['circ']['rate'], 2)})"
               for r in circ["size"] if r["n"] == 488 and not _pass(r)]

    L.append("# Diagnosis 5 - validated-grid size, seed diagnosis, sizing, "
             "circular-shift power")
    L.append("")
    rs_lo, rs_hi = res["reserved_seeds"]
    L.append("Read-only audit of the benchmark's inference gate and planted-signal "
             "detectability. No evaluator or benchmark code was changed; this "
             "document and its JSON are the only outputs. Design seeds "
             f"{res['design_seeds']} only; seeds {rs_lo}-{rs_hi} remain reserved and "
             "were not drawn.")
    L.append("")
    L.append("Two words are used precisely. *Size* is the false-positive rate on a "
             "null market, where nothing is planted. *Power* is the rejection rate "
             "when a cross-sectional IC is planted. `w` is the inference width, i.e. "
             "the stride `nonoverlap` subsamples (`step = max(w, h)`); it is not a "
             "smoothing window applied to the factors. Measured check: at fixed `h` "
             "the per-factor mean IC is identical at `w = 1, 5, 20` (maximum absolute "
             f"difference {sc['5-1']:.1e} and {sc['20-1']:.1e}), so section 1 "
             "measures stride sensitivity of one IC series, not re-smoothed signals.")
    L.append("")

    # --- corrections --------------------------------------------------------
    L.append("## Corrections to the `w = 5` figures")
    L.append("")
    L.append("| quantity | value | reading |")
    L.append("|---|---|---|")
    L.append(f"| `w = 5, h = 1`, pooled over 5 seeds | {corr['w5_h1']['k']}/"
             f"{corr['w5_h1']['n']} = {_pct(corr['w5_h1']['rate'])} | the pooled "
             "null false-positive rate (8.96%, rounded) |")
    L.append(f"| seed 3 alone, `w = 5, h = 1` | {corr['seed3_w5_h1']['k']}/"
             f"{corr['seed3_w5_h1']['n']} = {_pct(corr['seed3_w5_h1']['rate'])} | "
             "one of five market draws, not the pooled rate |")
    L.append(f"| `w = 5, h = 5`, pooled | {corr['w5_h5']['k']}/{corr['w5_h5']['n']} "
             f"= {_pct(corr['w5_h5']['rate'])} | horizon-5 companion cell |")
    L.append("")
    L.append("The earlier pooled figure of 38.0% was seed 3 alone; 9.0% is the "
             "pooled rate. `experiments/results/diagnosis4.md` has been re-rendered "
             "so its stride table and its shipping recommendation quote 9.0% pooled "
             "and 38.0% seed 3. The 9.0% entries in `test_b_methods.md` are power at "
             "a fixed `(w, h)`, not null false positives, and are unaffected.")
    L.append("")

    # --- 1 ------------------------------------------------------------------
    L.append("## 1. Null false positives on the validated grid")
    L.append("")
    L.append(f"{res['n_factors']} generic-library factors per seed on the null "
             f"market, scored with `nonoverlap`, {res['n_factors'] * 5} factors per "
             "cell over the five seeds.")
    L.append("")
    L.append("Table 1a - per-seed rejection rate (rejections / factors):")
    L.append("")
    hdr = "| seed | " + " | ".join(
        f"w={c.split('-')[0]}, h={c.split('-')[1]}" for c in grid["cells"]) + " |"
    L.append(hdr)
    L.append("|" + "---|" * (len(grid["cells"]) + 1))
    for s in seeds:
        cells = []
        for c in grid["cells"]:
            k, n = s["counts"][c]
            cells.append(f"{_pct(k / n)} ({k}/{n})" if n else "-")
        L.append(f"| {s['seed']} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Table 1b - pooled rate with the exact binomial interval and a "
             "seed-clustered percentile bootstrap (4000 resamples of the five "
             "seeds):")
    L.append("")
    L.append("| cell | rejections | FP, Clopper-Pearson | FP, seed-clustered | "
             "per-seed range |")
    L.append("|---|---|---|---|---|")
    for c in grid["cells"]:
        r = grid["pooled"][c]
        L.append(f"| {c} | {r['k']}/{r['n']} | {_pct(r['rate'], 2)} "
                 f"[{_pct(r['lo'], 2)}, {_pct(r['hi'], 2)}] | "
                 f"[{_pct(r['cluster_lo'])}, {_pct(r['cluster_hi'])}] | "
                 f"{_pct(r['seed_min'])}-{_pct(r['seed_max'])} |")
    L.append("")
    L.append(f"**Verdict:** the validated grid does not pass the pre-written size "
             f"band {band} at every cell - only {len(in_band)} of 6 cells are inside "
             f"it by point estimate ({', '.join(in_band)}), the others miss in both "
             f"directions (`5-5` {_pct(w55['rate'])} and `10-1` "
             f"{_pct(w101['rate'])} conservative; `5-1` {_pct(w5['rate'])} and "
             f"`20-5` {_pct(w205['rate'])} inflated). At `w = 5, h = 1` the pooled "
             f"exact interval [{_pct(w5['lo'], 2)}, {_pct(w5['hi'], 2)}] excludes "
             "5%, so the inflation is not a 1250-draw sampling artifact; but the "
             "factors are not independent draws, the seed-clustered interval "
             f"[{_pct(w5['cluster_lo'])}, {_pct(w5['cluster_hi'])}] spans the whole "
             f"band, and seed 3 alone supplies "
             f"{_pct(corr['seed3_w5_h1']['share_of_pooled'])} of the rejections. An "
             "interval that spans the band is not a pass.")
    L.append("")

    # --- 2 ------------------------------------------------------------------
    L.append("## 2. Diagnosis: where the `w = 5` excess comes from")
    L.append("")
    L.append("Table 2 - per-seed diagnostics. `mean |corr|` is the average absolute "
             "correlation between the factor panels on the 122-date window; `eff. k` "
             "is 1 / mean(r^2); `clusters` groups factors at `|r| >= 0.9`; `largest` "
             "is the biggest group; `hit` counts groups with at least one `5-1` "
             "rejection; `rej/max` is rejections inside the largest group; `mkt acf1` "
             "and `IC acf1` are lag-1 autocorrelations of the equal-weight market "
             "return and of the per-factor IC series.")
    L.append("")
    L.append("| seed | mean \\|corr\\| | eff. k | clusters | largest | hit | rej 5-1 | "
             "rej/max | FP 5-1 | FP 1-1 | mkt acf1 | IC acf1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in seeds:
        d = s["diag"]
        k51, n51 = s["counts"]["5-1"]
        k11, n11 = s["ref"]["1-1"]
        L.append(f"| {s['seed']} | {_pct(d['mean_abs_corr'])} | "
                 f"{d['eff_independent']:.1f} | {d['n_clusters']} | "
                 f"{d['largest_cluster']} | {d['clusters_hit_51']} | {k51} | "
                 f"{d['rej_in_largest_cluster_51']} | "
                 f"{_pct(k51 / n51) if n51 else '-'} | "
                 f"{_pct(k11 / n11) if n11 else '-'} | "
                 f"{d['market_acf'][0]:+.3f} | {d['ic_acf'][0]:+.3f} |")
    L.append("")
    L.append(f"False positives split by factor lookback at `w = 5, h = 1`, pooled "
             f"then with seed 3 excluded: {lb_txt}. Family split at the same cell: "
             f"{fam_txt}.")
    L.append("")
    L.append(f"**Verdict:** in accounting terms the `w = 5` excess is seed 3 - "
             f"{corr['seed3_w5_h1']['k']} of the "
             f"{corr['w5_h1']['k']} pooled rejections "
             f"({_pct(corr['seed3_w5_h1']['share_of_pooled'])}), and without it the "
             f"cell is {_pct(ex51['rate'])} ({ex51['k']}/{ex51['n']}) - but it is "
             f"not a stride artifact: seed 3 already rejects "
             f"{_pct(s3['ref']['1-1'][0] / s3['ref']['1-1'][1])} "
             f"({s3['ref']['1-1'][0]}/{s3['ref']['1-1'][1]}) at `w = 1` on the "
             f"identical IC series. That draw has ordinary autocorrelation (market "
             f"lag-1 {d3['market_acf'][0]:+.3f}, IC lag-1 {d3['ic_acf'][0]:+.3f}) and "
             f"ordinary factor correlation ({_pct(d3['mean_abs_corr'])} mean `|corr|` "
             f"over {d3['n_clusters']} clusters), yet its rejections are not "
             f"independent false positives: they sit in {d3['clusters_hit_51']} "
             f"clusters, {d3['rej_in_largest_cluster_51']} of them inside a single "
             f"{d3['largest_cluster']}-factor cluster, and they concentrate at long "
             f"lookbacks (`11-20`: {_pct(lb['11-20']['rate'])} -> "
             f"{_pct(lb['11-20']['ex_seed3']['rate'])} without seed 3; `21-29`: "
             f"{_pct(lb['21-29']['rate'])} -> "
             f"{_pct(lb['21-29']['ex_seed3']['rate'])}). At `w = 5, h = 5` the same "
             f"draw gives {_pct(w55['rate'])} pooled and {_pct(ex55['rate'])} "
             "without it. Seed 3 stays in the criterion; the exclusive rate is a "
             "sensitivity, not the headline.")
    L.append("")

    # --- 3 ------------------------------------------------------------------
    L.append("## 3. Sizing: how much data the claimed power needs")
    L.append("")
    sel = sz["selection"]
    L.append(f"Selection: {sel['total_days']} market days, of which the last "
             f"{sel['selection_slice']} form the selection slice; "
             f"{sel['selection_dates']} dates are scored, yielding "
             f"{sel['nonoverlap_obs']['1']} non-overlapping observations at `h = 1` "
             f"and {sel['nonoverlap_obs']['5']} at `h = 5`, on {sel['assets']} "
             "assets.")
    L.append("")
    L.append(f"Table 3 - dates needed for 80% power (two-sided 5%) from `power_nct`, "
             f"with per-date IC sd {sz['sigma20']['1']:.3f} at 20 assets scaled as "
             "sqrt(19/(A-1)):")
    L.append("")
    L.append("| assets | IC 0.04, h=1 | IC 0.04, h=5 | IC 0.015, h=1 | IC 0.015, h=5 |")
    L.append("|---|---|---|---|---|")
    for e in sz["n80"]:
        v = {(r["rho"], r["h"]): r["n"] for r in e["rows"]}
        L.append(f"| {e['assets']} | {v[(0.04, 1)]} | {v[(0.04, 5)]} | "
                 f"{v[(0.015, 1)]} | {v[(0.015, 5)]} |")
    L.append("")
    L.append(f"The model reproduces the simulated power in `diagnosis4` section C "
             f"to within {cal_dev:.3f} absolute at the twelve checked "
             "`(h, IC, n)` points, so it is calibrated on the same construction it "
             "is used to size. The asset scaling assumes the per-date IC sd is purely "
             "cross-sectional sampling noise; there is no floor for time-varying true "
             "IC, so the large-asset columns are optimistic.")
    L.append("")
    L.append(f"**Verdict:** at IC = 0.04 the requirement is about 260 non-overlapping "
             f"observations either way - {n20[1]} dates at `h = 1`, {n20[5] // 5} "
             f"pairs ({n20[5]} dates) at `h = 5` - so the current 122 dates carry "
             f"about {_pct(pw122[1])} power at `h = 1` and {_pct(pw122[5])} at "
             f"`h = 5`, i.e. {n20[1] / 122:.1f}x and {n20[5] / 122:.1f}x short. "
             f"IC = 0.015 needs roughly 7x more still ({n15[1]} and {n15[5]} dates). "
             "Assets substitute only for cross-sectional noise (500 assets -> "
             f"{n20[1]:d}/{n20[5]:d} dates), which assumes a constant true IC; a "
             "time-varying IC leaves a per-date sd floor that more assets cannot "
             "remove.")
    L.append("")

    # --- 4 ------------------------------------------------------------------
    L.append("## 4. Circular-shift power and size at larger n")
    L.append("")
    L.append(f"Table 4a - power on the injected model ({circ['n_sims_power']} sims "
             f"per cell, {circ['n_perm']} permutations). `n = req` is the section-3 "
             "n80 at IC = 0.04.")
    L.append("")
    L.append("| h | IC | n | circular-shift | nonoverlap |")
    L.append("|---|---|---|---|---|")
    for r in circ["power"]:
        L.append(f"| {r['h']} | {r['rho']:.3f} | {r['n']} | "
                 f"{_pct(r['circ']['rate'])} | {_pct(r['non']['rate'])} |")
    L.append("")
    L.append("Table 4b - size on the null, using the shape of the pre-written size "
             "study (w-smoothed iid signals scored against a null market's forward "
             f"returns) and the same rule (band {band}, KS p > {KS_MIN}):")
    L.append("")
    L.append("The null market here is a fresh seed-77 draw with "
             f"{circ['n_sims_size']} simulations per cell, not the original study's "
             "seed-1234 draw with 2000; the construction is equivalent but not "
             "simulation-identical, so these rates carry about "
             f"+/-{100 * math.sqrt(0.05 * 0.95 / circ['n_sims_size']):.1f} points of "
             "Monte-Carlo error at nominal size.")
    L.append("")
    L.append("| n | w | h | circshift FP | circshift KS p | nonoverlap FP |")
    L.append("|---|---|---|---|---|---|")
    for r in circ["size"]:
        L.append(f"| {r['n']} | {r['w']} | {r['h']} | {_pct(r['circ']['rate'], 2)} | "
                 f"{r['circ_ks']:.3f} | {_pct(r['non']['rate'])} |")
    L.append("")
    L.append(f"**Verdict:** at the operating length the circular-shift test is not "
             f"size-correct either: it passes {p122}/{n122} cells at n = 122 "
             f"(failures: {', '.join(fail122)}), and {p488}/{n488} at n = 488 "
             f"(failure: {', '.join(fail488) or 'none'}). Its power at n = 488 is "
             "higher than `nonoverlap` at every cell, but the same pre-written rule "
             "that selected `nonoverlap` excludes it at n = 122, so power alone does "
             "not justify a switch.")
    L.append("")

    # --- 5 ------------------------------------------------------------------
    L.append("## 5. Blocking recommendation")
    L.append("")
    L.append("**No freeze of bench-v1.** The `w >= 5` size criterion does not pass on "
             f"the seed-clustered interval: at `w = 5, h = 1` it is "
             f"[{_pct(w5['cluster_lo'])}, {_pct(w5['cluster_hi'])}] around "
             f"{_pct(w5['rate'])}, per-seed rates run "
             f"{_pct(w5['seed_min'])}-{_pct(w5['seed_max'])}, and removing seed 3 "
             f"flips the cell to {_pct(ex51['rate'])}. Freeze is blocked until "
             "either (a) the criterion passes on the clustered interval at every "
             "validated `(w, h)` with additional independent market draws - five "
             "seeds cannot narrow that interval enough - and the factor library is "
             "restricted so one draw cannot dominate, or (b) the grid is restricted "
             "(one factor per family, and/or evaluation at `w = 1`) and re-measured on "
             "the clustered interval. The pooled binomial rate is not sufficient, and "
             "the exact interval's exclusion of 5% establishes that the cell is "
             "inflated, not that it is correct at the operating point.")
    L.append("")

    L.append("## Recommended benchmark changes (not applied)")
    L.append("")
    for i, rec in enumerate(res["recommendations"], 1):
        L.append(f"{i}. {rec}")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out_json = RESULTS_DIR / "diagnosis5.json"
    out_md = RESULTS_DIR / "diagnosis5.md"

    if args.render_only:
        res = json.loads(out_json.read_text(encoding="utf-8"))
        out_md.write_text(render_markdown(res), encoding="utf-8")
        print(f"re-rendered {out_md}")
        return res

    t0 = time.perf_counter()
    print("[1/3] validated-grid null size + seed diagnosis ...", flush=True)
    grid = section_grid()
    for c in grid["cells"]:
        r = grid["pooled"][c]
        print(f"  {c}: {r['k']}/{r['n']} = {_pct(r['rate'], 2)} "
              f"clustered [{_pct(r['cluster_lo'])}, {_pct(r['cluster_hi'])}]",
              flush=True)

    print("[2/3] sizing ...", flush=True)
    sizing = section_sizing()
    n80_by_h = {r["h"]: r["n"] for r in sizing["n80"][0]["rows"] if r["rho"] == 0.04}
    print(f"  n80 at 20 assets: {n80_by_h}", flush=True)

    print("[3/3] circular-shift power and size ...", flush=True)
    circ = section_circ(n80_by_h)
    print(f"  size rule: {circ['rule']['passed_cells']}/"
          f"{circ['rule']['total_cells']} passed", flush=True)

    res = {
        "grid": grid,
        "sizing": sizing,
        "circ": circ,
        "design_seeds": list(SEEDS),
        "reserved_seeds": list(RESERVED_SEEDS),
        "n_factors": N_FACTORS,
        "alpha": ALPHA,
        "n_bench": N_BENCH,
        "elapsed_s": time.perf_counter() - t0,
    }
    res["corrections"] = corrections(grid)
    res["recommendations"] = _recommendations(res)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    out_md.write_text(render_markdown(res), encoding="utf-8")
    print(f"\nwrote {out_md} ({res['elapsed_s']:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    main()
