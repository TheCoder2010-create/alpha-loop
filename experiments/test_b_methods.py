"""experiments/test_b_methods.py
==============================
Test B, extended: four alternative inference methods compared on size,
uniformity and power, at the Test-B length and at the benchmark's real
selection length.

Nothing here changes the Test-B acceptance criterion; ``test_b_autocorr_null``
keeps its own thresholds and verdict.  This module answers a separate
question: *which test of H0: E[IC] = 0 is actually size-correct on
overlapping, autocorrelated IC series, and what does it cost in power?*

Design (committed before running)
---------------------------------
Lengths      n = 245 (Test-B-comparable) and n = 122 (the qfactor selection
             slice for a 250-day market: 3 folds, horizon 5, embargo 2).
Grid         w in {5, 10, 20}, h in {1, 5, 10, 20}.
Null         rolling mean of iid noise vs forward returns on a null market,
             2000 simulations per length.
Selection rule
    qualify  : size in [3.5 %, 6.5 %] at *every* (w, h) cell, at *both*
               lengths, and KS p-value of the p-values against U(0,1) > 0.01
               at every cell at both lengths
    rank     : highest average power among the qualifiers
    If nothing qualifies, the study proposes a formal restriction of the
    (w, h) grid instead.

Power scenarios
    oracle      the four planted-signal oracles (strong, weak, interaction,
                decaying) on the real market, 5 seeds
    injected    rolling-mean signals with a planted cross-sectional IC of
                0.02 and 0.04, built from daily returns so the h-day forward
                returns overlap exactly as they do in the benchmark

Outputs
-------
experiments/results/test_b_methods.md    tables, decision table, verdict
experiments/results/test_b_methods.json  machine-readable results
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import stats

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from bench.market import (MarketConfig, _generate_core,  # noqa: E402
                          _sample_planted_params, generate, load_params)
from bench.oracles import SIGNAL_NAMES, oracle_source  # noqa: E402
from bench.truth import (_PanelView, _exec_factor,  # noqa: E402
                         _normalise_signals)
from experiments.autocorr_methods import (METHODS, Cell,  # noqa: E402
                                          forward_return_panel, make_cell,
                                          p_nonoverlap, p_value,
                                          rolling_mean_panel, unit_rows,
                                          _KV_CACHE)

RESULTS_DIR = _REPO / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

W_GRID: tuple[int, ...] = (5, 10, 20)
H_GRID: tuple[int, ...] = (1, 5, 10, 20)
N_PRIMARY = 245           # Test-B-comparable length
N_BENCH = 122             # qfactor selection slice, 250-day market
ALPHA = 0.05
SIZE_BAND = (0.035, 0.065)
KS_MIN = 0.01
RHOS: tuple[float, ...] = (0.02, 0.04)

_PAD = (max(W_GRID) - 1) + max(H_GRID)


# ---------------------------------------------------------------------------
# Panel construction helpers
# ---------------------------------------------------------------------------

def null_close(n_obs: int, seed: int = 77) -> np.ndarray:
    """Close panel long enough for every (w, h) cell to yield ``n_obs`` ICs."""
    cfg = MarketConfig(n_assets=20, n_days=n_obs + _PAD)
    params = _sample_planted_params(seed, cfg, null=True)
    return _generate_core(seed, cfg, params).close.values


def zscore_rows(panel: np.ndarray) -> np.ndarray:
    """Cross-sectionally standardise each row to mean 0, variance 1."""
    out = np.full(panel.shape, np.nan)
    finite = np.isfinite(panel).all(axis=1)
    if finite.any():
        x = panel[finite]
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        out[finite] = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    return out


def trim_mixed(sig: np.ndarray, fwd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop leading rows where a panel is NaN in some assets but not others.

    ``unit_rows`` needs row-uniform NaN structure; oracle panels can have a
    mixed warm-up row where two rolling windows disagree by one date.
    """
    def mixed(p: np.ndarray) -> np.ndarray:
        fin = np.isfinite(p)
        return fin.any(axis=1) & ~fin.all(axis=1)

    bad = mixed(sig) | mixed(fwd)
    if not bad.any():
        return sig, fwd
    start = int(np.flatnonzero(bad)[-1]) + 1
    return sig[start:], fwd[start:]


# ---------------------------------------------------------------------------
# Study 1 - size and uniformity under the null
# ---------------------------------------------------------------------------

def size_study(
    n_obs: int,
    n_sims: int = 2000,
    seed: int = 1234,
    methods: Sequence[str] = METHODS,
    progress: bool = True,
) -> dict[str, Any]:
    """Reject / KS / runtime for each method on the autocorrelated null."""
    close = null_close(n_obs)
    fwd = {h: forward_return_panel(close, h) for h in H_GRID}
    rng = np.random.default_rng(seed)

    pvals = {(w, h, m): np.full(n_sims, np.nan)
             for w in W_GRID for h in H_GRID for m in methods}
    total_time = {m: 0.0 for m in methods}
    calls = {m: 0 for m in methods}

    t_start = time.perf_counter()
    for i in range(n_sims):
        noise = rng.standard_normal(close.shape)
        sig = {w: rolling_mean_panel(noise, w) for w in W_GRID}
        rng_m = np.random.default_rng(seed + 1_000_003 * (i + 1))
        for w in W_GRID:
            for h in H_GRID:
                cell = make_cell(w, h, sig[w], fwd[h], n_obs)
                for m in methods:
                    t0 = time.perf_counter()
                    pvals[(w, h, m)][i] = p_value(m, cell, rng_m)
                    total_time[m] += time.perf_counter() - t0
                    calls[m] += 1
        if progress and ((i + 1) % 500 == 0 or i + 1 == n_sims):
            el = time.perf_counter() - t_start
            print(f"    size n={n_obs}: {i+1}/{n_sims} sims  {el:.0f}s  "
                  f"eta {el/(i+1)*(n_sims-i-1):.0f}s", flush=True)

    rows: list[dict[str, Any]] = []
    for w in W_GRID:
        for h in H_GRID:
            for m in methods:
                arr = pvals[(w, h, m)]
                ok = arr[np.isfinite(arr)]
                n = int(len(ok))
                k = int(np.sum(ok < ALPHA))
                size = k / n if n else float("nan")
                se = math.sqrt(max(size * (1 - size), 0.0) / n) if n else float("nan")
                ks_p = float(stats.kstest(ok, "uniform").pvalue) if n >= 50 else float("nan")
                rows.append({
                    "n": n_obs, "w": w, "h": h, "method": m,
                    "n_sims": n, "rejections": k,
                    "size": size, "mc_se": se, "ks_p": ks_p,
                    "runtime_ms": 1000.0 * total_time[m] / max(calls[m], 1),
                })
    elapsed = time.perf_counter() - t_start
    return {"n_obs": n_obs, "n_sims": n_sims, "alpha": ALPHA,
            "rows": rows, "elapsed_s": elapsed,
            "runtime_ms": {m: 1000.0 * total_time[m] / max(calls[m], 1) for m in methods}}


# ---------------------------------------------------------------------------
# Study 2 - power
# ---------------------------------------------------------------------------

def power_oracles(
    n_obs: int,
    seeds: Iterable[int] = (1, 2, 3, 4, 5),
    methods: Sequence[str] = METHODS,
    progress: bool = True,
) -> dict[str, Any]:
    """Rejection rate on the four planted oracles over seeds x horizons."""
    seeds = list(seeds)
    reject: dict[tuple[int, int, str], list[float]] = {
        (w, h, m): [] for w in W_GRID for h in H_GRID for m in methods
    }
    ic_means: dict[tuple[int, str], float] = {}

    for si, seed in enumerate(seeds):
        try:
            params = load_params(seed)
            canonical = MarketConfig(n_assets=20, n_days=250)
            _generate_core(seed, canonical, params)  # sanity: params load
        except FileNotFoundError:
            params = _sample_planted_params(seed, MarketConfig(n_assets=20, n_days=250))
            generate(seed, MarketConfig(n_assets=20, n_days=250))
            params = load_params(seed)

        cfg = MarketConfig(n_assets=20, n_days=n_obs + _PAD)
        md = _generate_core(seed, cfg, params)
        pv = _PanelView(md)
        close = md.close.values

        for name in SIGNAL_NAMES:
            sig = _normalise_signals(_exec_factor(oracle_source(name, seed), pv), md).values
            for h in H_GRID:
                fwd = forward_return_panel(close, h)
                s2, f2 = trim_mixed(sig, fwd)
                for w in W_GRID:
                    cell = make_cell(w, h, s2, f2, n_obs)
                    ic_means[(h, name)] = cell.mean
                    rng = np.random.default_rng(7_000_000 + 1000 * seed + 10 * h + w)
                    for m in methods:
                        p = p_value(m, cell, rng)
                        reject[(w, h, m)].append(0.0 if not math.isfinite(p) else float(p < ALPHA))
        if progress:
            print(f"    power/oracle n={n_obs}: seed {si+1}/{len(seeds)}", flush=True)

    rows = []
    for w in W_GRID:
        for h in H_GRID:
            for m in methods:
                v = reject[(w, h, m)]
                rows.append({"n": n_obs, "scenario": "oracle", "rho": None,
                             "w": w, "h": h, "method": m,
                             "n_cases": len(v), "power": float(np.mean(v)) if v else float("nan")})
    return {"rows": rows,
            "mean_ic": {f"h{h}_{k}": float(v) for (h, k), v in ic_means.items()}}


def power_injected(
    n_obs: int,
    n_sims: int = 500,
    seed: int = 4242,
    methods: Sequence[str] = METHODS,
    rho_grid: Sequence[float] = RHOS,
    progress: bool = True,
) -> dict[str, Any]:
    """Rejection rate on rolling-mean signals with a planted IC of rho."""
    n_days = n_obs + _PAD
    n_assets = 20
    rng = np.random.default_rng(seed)
    reject: dict[tuple[float, int, int, str], list[float]] = {
        (r, w, h, m): []
        for r in rho_grid for w in W_GRID for h in H_GRID for m in methods
    }
    realized: dict[tuple[float, int, int], list[float]] = {
        (r, w, h): [] for r in rho_grid for w in W_GRID for h in H_GRID
    }

    t_start = time.perf_counter()
    for i in range(n_sims):
        noise = rng.standard_normal((n_days, n_assets))
        for w in W_GRID:
            sig = rolling_mean_panel(noise, w)
            z = zscore_rows(sig)
            for h in H_GRID:
                for rho in rho_grid:
                    # Tilt the *daily* return by the signal one day earlier.
                    # Summed over the horizon this yields a cross-sectional IC
                    # near rho while keeping the h-day forward returns genuinely
                    # overlapping, so the IC series carries the same kind of
                    # autocorrelation the benchmark produces.
                    amp = rho / math.sqrt(h)
                    eps = rng.standard_normal((n_days, n_assets))
                    ret_u = eps.copy()
                    ret_u[1:] = amp * np.nan_to_num(z[:-1], nan=0.0) + \
                        math.sqrt(max(1.0 - amp * amp, 0.0)) * eps[1:]
                    # 1 % of the unit-scale shock is a valid decimal return, so
                    # the price path stays strictly positive; correlation is
                    # invariant to this positive rescaling.
                    close = 100.0 * np.exp(np.cumsum(0.01 * ret_u, axis=0))
                    fwd = forward_return_panel(close, h)
                    cell = make_cell(w, h, sig, fwd, n_obs)
                    realized[(rho, w, h)].append(cell.mean)
                    rng_m = np.random.default_rng(seed + 7919 * (i + 1))
                    for m in methods:
                        p = p_value(m, cell, rng_m)
                        reject[(rho, w, h, m)].append(
                            0.0 if not math.isfinite(p) else float(p < ALPHA))
        if progress and ((i + 1) % 100 == 0 or i + 1 == n_sims):
            el = time.perf_counter() - t_start
            print(f"    power/injected n={n_obs}: {i+1}/{n_sims} sims  {el:.0f}s", flush=True)

    rows = []
    for rho in rho_grid:
        for w in W_GRID:
            for h in H_GRID:
                for m in methods:
                    v = reject[(rho, w, h, m)]
                    rows.append({"n": n_obs, "scenario": "injected", "rho": rho,
                                 "w": w, "h": h, "method": m,
                                 "n_cases": len(v),
                                 "power": float(np.mean(v)) if v else float("nan")})
    return {"rows": rows,
            "realized_ic": {f"rho{rho}_w{w}_h{h}": float(np.mean(v))
                            for (rho, w, h), v in realized.items()}}


# ---------------------------------------------------------------------------
# Study 3 - null-market FP of the generic factor library under a method
# ---------------------------------------------------------------------------

def null_library_fp(
    method: str,
    n_obs: int = N_BENCH,
    n_seeds: int = 10,
    factors_per_seed: int = 250,
    horizons: Sequence[int] = (1, 5),
    seed0: int = 1,
    step: int | None = None,
) -> dict[str, Any]:
    """FP of ``naive_baseline._rand_source`` factors on the null market.

    Test A measures the same quantity with the naive |t| > 2 rule on the
    qfactor selection slice.  Here the decision rule is the chosen method
    applied to the same selection-length IC series, so the two rates are
    directly comparable.

    Two horizons are reported.  ``h = 1`` is what :func:`bench.truth.true_edge`
    scores, and its IC series turns out to be essentially serially
    independent.  ``h = 5`` is the horizon the qfactor evaluator actually
    uses (``EvaluatorConfig(horizon_days=5)``); there the *only* source of IC
    autocorrelation is the overlap of consecutive forward-return windows, so
    ``h = 5`` is the case where a naive test over-rejects and the method has
    to earn its keep.

    ``step`` overrides the stride of the ``nonoverlap`` method, which lets the
    caller show what happens without the stride correction (``step=1``).
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "naive_baseline", _REPO / "experiments" / "naive_baseline.py")
    nb = importlib.util.module_from_spec(spec)      # type: ignore[arg-type]
    spec.loader.exec_module(nb)                     # type: ignore[union-attr]

    horizons = tuple(horizons)
    cfg = MarketConfig(n_assets=20, n_days=250 + _PAD)
    hits = {h: 0 for h in horizons}
    total = {h: 0 for h in horizons}
    per_seed: dict[int, list[float]] = {h: [] for h in horizons}

    for seed in range(seed0, seed0 + n_seeds):
        params = _sample_planted_params(seed, cfg, null=True)
        md = _generate_core(seed, cfg, params)
        pv = _PanelView(md)
        fwd = {h: forward_return_panel(md.close.values, h) for h in horizons}
        s_hits = {h: 0 for h in horizons}
        s_total = {h: 0 for h in horizons}
        for i in range(factors_per_seed):
            src = nb._rand_source(seed * 100_000 + i)
            try:
                sig = _normalise_signals(_exec_factor(src, pv), md).values
            except Exception:                       # noqa: BLE001
                continue
            for h in horizons:
                try:
                    s2, f2 = trim_mixed(sig, fwd[h])
                    cell = make_cell(1, h, s2, f2, n_obs)
                except ValueError:
                    continue
                if step is not None and method == "nonoverlap":
                    p = p_nonoverlap(cell, step)
                else:
                    rng = np.random.default_rng(11_000_000 + seed * 1000 + i)
                    p = p_value(method, cell, rng)
                if not math.isfinite(p):
                    continue
                s_total[h] += 1
                if p < ALPHA:
                    s_hits[h] += 1
        for h in horizons:
            if s_total[h]:
                per_seed[h].append(s_hits[h] / s_total[h])
                hits[h] += s_hits[h]
                total[h] += s_total[h]
                print(f"    fp[{method}] h={h} seed {seed}: "
                      f"{s_hits[h]}/{s_total[h]}", flush=True)

    by_h: dict[str, Any] = {}
    for h in horizons:
        rate = hits[h] / total[h] if total[h] else float("nan")
        se = (math.sqrt(max(rate * (1 - rate), 0.0) / total[h])
              if total[h] else float("nan"))
        by_h[str(h)] = {"n_total": total[h], "n_hits": hits[h], "fp": rate,
                        "mc_se": se, "per_seed": per_seed[h]}
    return {"method": method, "n_seeds": n_seeds, "seed0": seed0,
            "step_override": step, "horizons": by_h}


# ---------------------------------------------------------------------------
# Decision rule
# ---------------------------------------------------------------------------

def _cells(rows: Sequence[dict[str, Any]], method: str, n: int | None = None
           ) -> list[dict[str, Any]]:
    return [r for r in rows if r["method"] == method and (n is None or r["n"] == n)]


def decide(size_tables: dict[int, dict[str, Any]],
           power_tables: list[dict[str, Any]],
           primary_n: int = N_BENCH) -> dict[str, Any]:
    """Apply the pre-committed selection rule.

    qualify = size in [3.5 %, 6.5 %] at every (w, h) at every length, and
              KS p > 0.01 at every (w, h) at every length.
    rank    = highest average power at ``primary_n``.
    """
    table: list[dict[str, Any]] = []
    for m in METHODS:
        size_ok: dict[str, bool] = {}
        ks_ok: dict[str, bool] = {}
        worst_size_gap = 0.0
        for n, table_n in size_tables.items():
            cells = _cells(table_n["rows"], m, n)
            size_ok[str(n)] = all(
                math.isfinite(c["size"]) and SIZE_BAND[0] <= c["size"] <= SIZE_BAND[1]
                for c in cells)
            ks_ok[str(n)] = all(math.isfinite(c["ks_p"]) and c["ks_p"] > KS_MIN
                                for c in cells)
            for c in cells:
                if math.isfinite(c["size"]):
                    worst_size_gap = max(
                        worst_size_gap,
                        max(SIZE_BAND[0] - c["size"], c["size"] - SIZE_BAND[1], 0.0))
        powers = [r["power"] for t in power_tables
                  for r in t["rows"] if r["method"] == m and r["n"] == primary_n]
        powers = [p for p in powers if math.isfinite(p)]
        avg_power = float(np.mean(powers)) if powers else float("nan")
        qualifies = all(size_ok.values()) and all(ks_ok.values())
        table.append({
            "method": m,
            "size_ok": size_ok, "ks_ok": ks_ok,
            "worst_size_gap": worst_size_gap,
            "avg_power": avg_power,
            "qualifies": qualifies,
        })

    qualifiers = [t for t in table if t["qualifies"]]
    if qualifiers:
        best = max(qualifiers, key=lambda t: t["avg_power"])
        winner = best["method"]
        note = "qualified"
        restriction = None
    else:
        best = min(table, key=lambda t: t["worst_size_gap"])
        winner = None
        note = "no method qualified"
        restriction = propose_restriction(size_tables, best["method"])

    return {"table": table, "winner": winner, "note": note,
            "restriction": restriction,
            "rule": {"size_band": SIZE_BAND, "ks_min": KS_MIN,
                     "primary_n": primary_n,
                     "requires_all_lengths": True}}


def propose_restriction(size_tables: dict[int, dict[str, Any]],
                        method: str) -> dict[str, Any]:
    """Largest ``w + h <= c`` sub-grid that is size-correct for ``method``."""
    bad_cells: list[tuple[int, int]] = []
    for table_n in size_tables.values():
        for c in _cells(table_n["rows"], method):
            if not (math.isfinite(c["size"]) and SIZE_BAND[0] <= c["size"] <= SIZE_BAND[1]):
                bad_cells.append((c["w"], c["h"]))
    ok = [(w, h) for w in W_GRID for h in H_GRID
          if (w, h) not in set(bad_cells)]
    threshold = None
    for cand in range(2, max(W_GRID) + max(H_GRID) + 1):
        subset = [(w, h) for w in W_GRID for h in H_GRID if w + h <= cand]
        if subset and all(cell in ok for cell in subset):
            threshold = cand
    return {"method": method, "violating_cells": sorted(set(bad_cells)),
            "passing_cells": ok, "max_w_plus_h": threshold}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt_pct(x: float) -> str:
    return "n/a" if not math.isfinite(x) else f"{x:.1%}"


def render_markdown(result: dict[str, Any]) -> str:
    out: list[str] = []
    out.append("# Test B — inference-method comparison\n")
    out.append(
        "Generated by `experiments/test_b_methods.py`.  The Test-B criterion in "
        "`test_b_autocorr_null` is unchanged; this study compares alternative "
        "tests of H0: E[IC] = 0 on the same autocorrelated null.\n")
    rule = result["decision"]["rule"]
    out.append("## Selection rule (committed before running)\n")
    out.append(f"- size in [{rule['size_band'][0]:.1%}, {rule['size_band'][1]:.1%}] "
               f"at **every** (w, h), at **both** lengths\n"
               f"- KS p-value against U(0,1) > {rule['ks_min']} at every (w, h)\n"
               f"- among qualifiers: highest average power at n = {rule['primary_n']}\n")

    for n, table in result["size"].items():
        out.append(f"\n## Size at n = {n} ({table['n_sims']} sims, alpha = 5 %)\n")
        header = "| w | h | " + " | ".join(f"{m} |" for m in METHODS)
        out.append(header)
        out.append("|---|---|" + "---|" * len(METHODS))
        for w in W_GRID:
            for h in H_GRID:
                cells = []
                for m in METHODS:
                    c = next(r for r in table["rows"]
                             if r["w"] == w and r["h"] == h and r["method"] == m)
                    flag = "" if (SIZE_BAND[0] <= c["size"] <= SIZE_BAND[1]) else "**"
                    cells.append(f"{flag}{_fmt_pct(c['size'])} ± {c['mc_se']:.1%}{flag} |")
                out.append(f"| {w} | {h} | " + " ".join(cells))
        out.append("\nKS p-values against U(0,1):\n")
        out.append("| w | h | " + " | ".join(f"{m} |" for m in METHODS))
        out.append("|---|---|" + "---|" * len(METHODS))
        for w in W_GRID:
            for h in H_GRID:
                cells = []
                for m in METHODS:
                    c = next(r for r in table["rows"]
                             if r["w"] == w and r["h"] == h and r["method"] == m)
                    flag = "" if c["ks_p"] > KS_MIN else "**"
                    cells.append(f"{flag}{c['ks_p']:.3f}{flag} |")
                out.append(f"| {w} | {h} | " + " ".join(cells))
        out.append(f"\nRuntime: " + ", ".join(
            f"{m} {table['runtime_ms'][m]:.2f} ms/call" for m in METHODS))

    out.append("\n## Power\n")
    for table in result["power"]:
        scen = table["rows"][0]["scenario"]
        label = "oracle factors" if scen == "oracle" else "injected IC"
        out.append(f"\n### {label} (n = {table['rows'][0]['n']})\n")
        if scen == "injected":
            rhos = sorted({r["rho"] for r in table["rows"]})
            for rho in rhos:
                out.append(f"\nrho = {rho}: mean realized IC across cells "
                           f"{np.nanmean([v for k, v in table['realized_ic'].items() if k.startswith(f'rho{rho}_')]):.4f}\n")
                out.append("| w | h | " + " | ".join(f"{m} |" for m in METHODS))
                out.append("|---|---|" + "---|" * len(METHODS))
                for w in W_GRID:
                    for h in H_GRID:
                        cells = []
                        for m in METHODS:
                            r = next(x for x in table["rows"] if x["rho"] == rho and
                                     x["w"] == w and x["h"] == h and x["method"] == m)
                            cells.append(f"{_fmt_pct(r['power'])} |")
                        out.append(f"| {w} | {h} | " + " ".join(cells))
        else:
            out.append("| w | h | " + " | ".join(f"{m} |" for m in METHODS))
            out.append("|---|---|" + "---|" * len(METHODS))
            for w in W_GRID:
                for h in H_GRID:
                    cells = []
                    for m in METHODS:
                        r = next(x for x in table["rows"]
                                 if x["w"] == w and x["h"] == h and x["method"] == m)
                        cells.append(f"{_fmt_pct(r['power'])} |")
                    out.append(f"| {w} | {h} | " + " ".join(cells))

    d = result["decision"]
    out.append("\n## Decision table\n")
    out.append("| Method | size ok | KS ok | worst size gap | avg power | qualifies |")
    out.append("|---|---|---|---|---|---|")
    for row in d["table"]:
        size_ok = " ".join(f"n{k}:{'Y' if v else 'N'}" for k, v in row["size_ok"].items())
        ks_ok = " ".join(f"n{k}:{'Y' if v else 'N'}" for k, v in row["ks_ok"].items())
        out.append(f"| {row['method']} | {size_ok} | {ks_ok} | "
                   f"{row['worst_size_gap']:.2%} | {row['avg_power']:.1%} | "
                   f"{'YES' if row['qualifies'] else 'no'} |")

    out.append("\n**Outcome:** " + (
        f"`{d['winner']}` qualifies under the written rule."
        if d["winner"] else
        "no method qualifies under the written rule."))
    if d["restriction"]:
        r = d["restriction"]
        out.append(f"\nProposed grid restriction for `{r['method']}`: "
                   f"`w + h <= {r['max_w_plus_h']}` "
                   f"(violating cells: {r['violating_cells']}).")

    if result.get("null_library"):
        out.append("\n## Null-market FP of the generic factor library\n")
        out.append(
            "`naive_baseline._rand_source` factors on a null market, scored on "
            "the selection-length IC series by the chosen method.  `h = 5` is "
            "the horizon the qfactor evaluator uses; it is the case where "
            "consecutive forward returns overlap and a naive test over-rejects.\n")
        out.append("| horizon | step | factors | FP | MC SE | in [3 %, 8 %] |")
        out.append("|---|---|---|---|---|---|")
        for nl in result["null_library"]:
            step = "h" if nl["step_override"] is None else str(nl["step_override"])
            for h, r in nl["horizons"].items():
                ok = 0.03 <= r["fp"] <= 0.08
                out.append(f"| {h} | {step} | {r['n_total']} | {r['fp']:.2%} | "
                           f"{r['mc_se']:.2%} | {'YES' if ok else 'NO'} |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--power-sims", type=int, default=500)
    ap.add_argument("--fp-seeds", type=int, default=10)
    ap.add_argument("--fp-factors", type=int, default=250)
    ap.add_argument("--skip-power", action="store_true")
    ap.add_argument("--skip-fp", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    print("=" * 78)
    print("Test B — inference methods: size, uniformity, power")
    print("=" * 78)

    size_tables: dict[int, dict[str, Any]] = {}
    for n in (N_PRIMARY, N_BENCH):
        print(f"\n── Size study n = {n} ({args.sims} sims) ──", flush=True)
        size_tables[n] = size_study(n, n_sims=args.sims)

    power_tables: list[dict[str, Any]] = []
    if not args.skip_power:
        for n in (N_PRIMARY, N_BENCH):
            print(f"\n── Power: oracles n = {n} ──", flush=True)
            power_tables.append(power_oracles(n))
            print(f"\n── Power: injected IC n = {n} ({args.power_sims} sims) ──", flush=True)
            power_tables.append(power_injected(n, n_sims=args.power_sims))

    decision = decide(size_tables, power_tables, primary_n=N_BENCH)
    print("\n── Decision table ──")
    for row in decision["table"]:
        print(f"  {row['method']:11s} size_ok={row['size_ok']} ks_ok={row['ks_ok']} "
              f"worst_gap={row['worst_size_gap']:.2%} avg_power={row['avg_power']:.1%} "
              f"qualifies={row['qualifies']}")
    print(f"  -> winner: {decision['winner']!r} ({decision['note']})")

    null_lib = None
    if not args.skip_fp and decision["winner"]:
        null_lib = []
        print(f"\n── Null-market FP, generic library, method={decision['winner']} ──")
        nl = null_library_fp(decision["winner"], n_seeds=args.fp_seeds,
                             factors_per_seed=args.fp_factors,
                             horizons=(1, 5))
        for h, r in nl["horizons"].items():
            print(f"  h={h}: FP = {r['fp']:.2%} ± {r['mc_se']:.2%} "
                  f"on {r['n_total']} factors")
        null_lib.append(nl)
        if decision["winner"] == "nonoverlap":
            print("  (diagnostic) same factors, h=5, stride forced to 1")
            nl1 = null_library_fp(decision["winner"], n_seeds=args.fp_seeds,
                                  factors_per_seed=args.fp_factors,
                                  horizons=(5,), step=1)
            r = nl1["horizons"]["5"]
            print(f"  h=5 step=1: FP = {r['fp']:.2%} ± {r['mc_se']:.2%} "
                  f"on {r['n_total']} factors")
            null_lib.append(nl1)

    result = {
        "size": {str(k): v for k, v in size_tables.items()},
        "power": power_tables,
        "decision": decision,
        "null_library": null_lib,
        "elapsed_s": time.perf_counter() - t_start,
        "grid": {"w": list(W_GRID), "h": list(H_GRID),
                 "lengths": [N_PRIMARY, N_BENCH], "alpha": ALPHA},
    }
    (RESULTS_DIR / "test_b_methods.json").write_text(
        json.dumps(result, indent=2, default=float))
    (RESULTS_DIR / "test_b_methods.md").write_text(render_markdown(result))
    print(f"\nWrote {RESULTS_DIR / 'test_b_methods.md'}")
    print(f"Total {result['elapsed_s']:.0f}s")
    return result


if __name__ == "__main__":
    main()
