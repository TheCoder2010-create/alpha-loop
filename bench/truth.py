"""bench/truth.py — Ground-truth evaluation for planted signals.

Public API
----------
true_edge(factor_source, seed, cfg=None) -> float
    Evaluate a factor on a fresh large draw (5× longer, new noise seed).
    Returns mean cross-sectional IC (Pearson) of factor signal vs 1-day fwd return.
    A factor with no real edge returns IC ≈ 0.

true_edge_ci(factor_source, seed, cfg=None, horizon=1, method=..., alpha=0.05)
    -> EdgeEstimate
    Same fresh large draw, but returns the mean IC together with a 95 %
    interval and a ``real`` flag that requires *both* that the interval
    excludes zero and that the point estimate clears a minimum effect size.
    The interval comes from a test that is size-correct under the overlapping
    forward returns (see ``alphaloop.inference``).

recovers(factor_source, seed, cfg=None, min_corr=0.5) -> bool
    True if the factor's cross-sectional rank-correlation with the oracle
    signal exceeds `min_corr` on the selection (first 80%) of the base market.

Both functions work directly on numpy/pandas (no sandbox overhead) so the
bench suite runs fast.  The factor source is exec'd in a restricted namespace
with the same import rules as the sandbox.

Helper
------
compute_ic_series(signals_df, close_df, horizon=1) -> pd.Series
    IC (Pearson) of cross-sectional signals vs forward returns, one value per date.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# Allow bench/ imports when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bench.market import (
    MarketConfig,
    MarketData,
    _generate_core,
    _sample_planted_params,
    generate,
    load_params,
)
from bench.oracles import oracle_source

from alphaloop.inference import (
    METHODS,
    Cell,
    mean_ci_blockboot,
    mean_ci_circshift,
    mean_ci_fixedb,
    mean_ci_nonoverlap,
    rowwise_corr,
)

#: Minimum |mean IC| for a factor to count as having a real edge.  Matches the
#: tolerance Test 3 used before the interval-based definition.
MIN_EFFECT = 0.005


# ---------------------------------------------------------------------------
# Allowed imports for exec'd factor source (mirrors sandbox allowlist).
# ---------------------------------------------------------------------------

_ALLOWED = frozenset({
    "numpy", "pandas", "scipy", "math", "functools", "itertools",
    "collections", "typing", "dataclasses", "abc", "numbers",
    "operator", "copy", "warnings", "sys",
})


def _restricted_import(name: str, *args: Any, **kwargs: Any) -> Any:
    import builtins
    top = name.split(".")[0]
    if top == "importlib" or top not in _ALLOWED:
        raise ImportError(f"import '{name}' is not allowed")
    return builtins.__import__(name, *args, **kwargs)


def _exec_factor(source: str, data: pd.DataFrame) -> pd.DataFrame:
    """Execute a factor source in a restricted namespace and return signals."""
    import builtins
    safe = vars(builtins).copy()
    safe["__import__"] = _restricted_import
    ns: dict[str, Any] = {"__builtins__": safe}
    exec(compile(source, "<oracle>", "exec"), ns)  # noqa: S102
    fn = ns.get("calc")
    if fn is None or not callable(fn):
        raise ValueError("Factor source must define calc(data)")
    return fn(data)


# ---------------------------------------------------------------------------
# OHLCV panel packer — factors expect a wide-panel DataFrame
# ---------------------------------------------------------------------------

def _pack_ohlcv(md: MarketData) -> pd.DataFrame:
    """Pack OHLCV into a single wide DataFrame with MultiIndex columns.

    The factor receives a DataFrame where columns are MultiIndex (field, asset).
    For backward-compat we also expose 'close' and 'volume' as top-level attrs
    by using a custom view.  Simplest: pass the close panel directly when the
    factor only needs close; use a combined panel otherwise.

    For robustness we pass a combined DataFrame with columns named
    'close' (a panel) stored as a plain wide frame by using a custom accessor.

    The simplest universal approach used here: each factor receives a
    'namespace object' (SimpleNamespace) that is also subscriptable:
      data["close"] → close DataFrame
      data["volume"] → volume DataFrame
    """
    return _PanelView(md)


class _PanelView:
    """Thin wrapper so factor code can do data["close"], data["volume"] etc."""

    _FIELDS = {"open", "high", "low", "close", "volume"}

    def __init__(self, md: MarketData) -> None:
        self._md = md
        # Expose columns attribute pointing at close columns for compatibility.
        self.columns = pd.Index(list(self._FIELDS))  # so "close" in data.columns works
        self.index = md.close.index
        self.shape = md.close.shape

    def __getitem__(self, key: str) -> pd.DataFrame:
        return getattr(self._md, key)

    def __contains__(self, key: object) -> bool:
        return key in self._FIELDS

    def pct_change(self, n: int = 1) -> pd.DataFrame:  # noqa: D102
        return self._md.close.pct_change(n)


# ---------------------------------------------------------------------------
# IC computation
# ---------------------------------------------------------------------------

def compute_ic_series(
    signals: pd.DataFrame,
    close: pd.DataFrame,
    horizon: int = 1,
) -> pd.Series:
    """Pearson IC of cross-sectional signals vs `horizon`-day forward returns.

    Parameters
    ----------
    signals : (n_days, n_assets) signal values
    close   : (n_days, n_assets) close prices
    horizon : forward return horizon in trading days

    Returns
    -------
    pd.Series of IC values, one per date (NaN where insufficient data).
    """
    fwd_ret = close.shift(-horizon) / close - 1  # shape (n_days, n_assets)

    ics: list[float] = []
    for t in range(len(signals)):
        s = signals.iloc[t].dropna()
        r = fwd_ret.iloc[t].dropna()
        common = s.index.intersection(r.index)
        if len(common) < 5:
            ics.append(float("nan"))
            continue
        sv = s[common].values
        rv = r[common].values
        if sv.std() < 1e-12 or rv.std() < 1e-12:
            ics.append(float("nan"))
            continue
        ics.append(float(np.corrcoef(sv, rv)[0, 1]))

    return pd.Series(ics, index=signals.index)


def _normalise_signals(raw: Any, md: MarketData) -> pd.DataFrame:
    """Coerce factor output to a (n_days, n_assets) DataFrame aligned to md."""
    n_days = len(md.close)
    n_assets = len(md.assets)

    if isinstance(raw, pd.DataFrame):
        # Wide panel: rows = dates, columns = assets (may be string-named)
        if raw.shape == (n_days, n_assets):
            result = raw.copy()
            result.index = md.close.index
            result.columns = md.assets
            return result
        # Partial rows (oracle may not compute first window rows)
        if raw.shape[1] == n_assets:
            full = pd.DataFrame(np.nan, index=md.close.index, columns=md.assets)
            full.iloc[:len(raw)] = raw.values
            return full
        # Single column → broadcast to all assets
        if raw.shape[1] == 1:
            col = raw.iloc[:, 0]
            full = pd.DataFrame(np.nan, index=md.close.index, columns=md.assets)
            for a in md.assets:
                full[a] = col.values[:n_days] if len(col) >= n_days else np.pad(
                    col.values, (0, n_days - len(col)), constant_values=np.nan
                )
            return full
        # MultiIndex columns with a 'signal' level — flatten
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.droplevel(0, axis=1)
            return _normalise_signals(raw, md)
        # Rename columns to assets
        full = pd.DataFrame(np.nan, index=md.close.index, columns=md.assets)
        full.iloc[:min(len(raw), n_days), :min(raw.shape[1], n_assets)] = \
            raw.values[:min(len(raw), n_days), :min(raw.shape[1], n_assets)]
        return full

    if isinstance(raw, pd.Series):
        full = pd.DataFrame(np.nan, index=md.close.index, columns=md.assets)
        vals = raw.values[:n_days]
        for a in md.assets:
            full[a][:len(vals)] = vals
        return full

    raise TypeError(f"Factor returned unexpected type {type(raw)}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _fresh_long_market(seed: int, cfg: MarketConfig) -> tuple[MarketData, MarketConfig]:
    """The 5×-longer market used for ground truth, with a fresh noise seed.

    Same planted parameters as the base market, so the edge is the same object,
    but a different noise draw, so a factor cannot be scored on the price path
    it was selected on.
    """
    params = load_params(seed)
    long_cfg = MarketConfig(
        n_assets=cfg.n_assets,
        n_days=cfg.n_days * 5,
        annual_vol=cfg.annual_vol,
        market_beta=cfg.market_beta,
        market_vol=cfg.market_vol,
        drift=cfg.drift,
        target_ic_strong=cfg.target_ic_strong,
        target_ic_weak=cfg.target_ic_weak,
        target_ic_interaction=cfg.target_ic_interaction,
        target_ic_decaying_start=cfg.target_ic_decaying_start,
        base_volume=cfg.base_volume,
        vol_vol=cfg.vol_vol,
    )
    # New noise seed = seed XOR a large prime, different from original.
    noise_seed = (seed ^ 0x5F3759DF) & 0xFFFF_FFFF
    return _generate_core(seed, long_cfg, params, noise_seed=noise_seed), long_cfg


def _fresh_ic_series(
    factor_source: str,
    seed: int,
    cfg: MarketConfig,
    horizon: int,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """IC series of a factor on the fresh long market, with the panels behind it.

    Returns ``(ic_series, signals, forward_returns)`` where the two frames are
    aligned date-for-date with ``ic_series`` and have the assets as columns.
    """
    md, _ = _fresh_long_market(seed, cfg)
    data = _pack_ohlcv(md)

    try:
        raw = _exec_factor(factor_source, data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Factor failed on true-edge market: {exc}") from exc

    signals = _normalise_signals(raw, md)
    ic_series = compute_ic_series(signals, md.close, horizon=horizon)
    fwd = md.close.shift(-horizon) / md.close - 1.0
    return ic_series, signals, fwd


def edge_ic_series(
    factor_source: str,
    seed: int,
    cfg: MarketConfig | None = None,
    horizon: int = 1,
) -> pd.Series:
    """IC series of ``factor_source`` on the fresh 5×-longer market."""
    if cfg is None:
        cfg = MarketConfig()
    ic_series, _, _ = _fresh_ic_series(factor_source, seed, cfg, horizon)
    return ic_series


def true_edge(
    factor_source: str,
    seed: int,
    cfg: MarketConfig | None = None,
    horizon: int = 1,
) -> float:
    """Evaluate a factor on a fresh large market draw (5× longer, new noise).

    Returns mean IC across all dates. Positive IC indicates a real edge.
    IC ≈ 0 means no edge.

    The same planted structure (params) is used but with a fresh noise seed
    so the factor cannot memorise the specific price path.

    This is the point estimate only.  Use :func:`true_edge_ci` to also get an
    interval and a significance flag; a mean IC of 0.008 on 500 overlapping
    dates is not the same evidence as 0.008 on 500 independent ones.
    """
    if cfg is None:
        cfg = MarketConfig()
    ic_series = edge_ic_series(factor_source, seed, cfg=cfg, horizon=horizon)
    finite = ic_series.dropna()
    if len(finite) < 10:
        return float("nan")
    return float(finite.mean())


@dataclass(frozen=True)
class EdgeEstimate:
    """Mean IC on the ground-truth market plus an interval and a flag."""

    point: float
    lo: float
    hi: float
    n: int
    horizon: int
    method: str
    alpha: float
    min_effect: float

    @property
    def excludes_zero(self) -> bool:
        """True if the interval lies entirely on one side of zero."""
        return (math.isfinite(self.lo) and math.isfinite(self.hi)
                and (self.lo > 0.0 or self.hi < 0.0))

    @property
    def exceeds_min_effect(self) -> bool:
        """True if the point estimate clears the minimum effect size."""
        return math.isfinite(self.point) and abs(self.point) >= self.min_effect

    @property
    def real(self) -> bool:
        """``True`` only for a statistically and economically meaningful edge."""
        return self.excludes_zero and self.exceeds_min_effect

    @property
    def significant(self) -> bool:
        """Alias for :attr:`excludes_zero`, kept for readable call sites."""
        return self.excludes_zero

    @property
    def direction(self) -> str:
        """``"positive"``, ``"negative"`` or ``"none"``."""
        if not self.excludes_zero:
            return "none"
        return "positive" if self.point > 0 else "negative"

    def as_dict(self) -> dict[str, Any]:
        """Flat representation for JSON results."""
        return {
            "true_edge": self.point,
            "ci_lo": self.lo,
            "ci_hi": self.hi,
            "n_dates": self.n,
            "horizon": self.horizon,
            "method": self.method,
            "alpha": self.alpha,
            "min_effect": self.min_effect,
            "excludes_zero": self.excludes_zero,
            "exceeds_min_effect": self.exceeds_min_effect,
            "significant": self.significant,
            "real": self.real,
            "direction": self.direction,
        }


def true_edge_ci(
    factor_source: str,
    seed: int,
    cfg: MarketConfig | None = None,
    horizon: int = 1,
    method: str = "nonoverlap",
    alpha: float = 0.05,
    min_effect: float = MIN_EFFECT,
) -> EdgeEstimate:
    """Mean IC on the fresh long market with a 95 % interval and a sign flag.

    The IC series is autocorrelated because the forward returns overlap by
    ``horizon`` dates, so a plain t-test on it is badly over-confident.
    ``method`` selects a test from :mod:`alphaloop.inference` that keeps its
    nominal size on exactly this kind of series; ``nonoverlap`` is the default
    because it is the only one of the five that stays within 3.5-6.5 % at
    every ``(w, h)`` on both the 245-date and the 122-date selection lengths
    (see ``experiments/results/test_b_methods.md``).

    A factor is ``real`` only when the interval excludes zero *and* the point
    estimate is at least ``min_effect`` in magnitude: a large sample can make
    an economically irrelevant edge statistically unambiguous.
    """
    if cfg is None:
        cfg = MarketConfig()
    ic_series, signals, fwd = _fresh_ic_series(factor_source, seed, cfg, horizon)
    ic = ic_series.to_numpy(dtype=float)
    finite = ic[np.isfinite(ic)]
    if len(finite) < 10:
        return EdgeEstimate(float("nan"), float("nan"), float("nan"), len(finite),
                            horizon, method, alpha, min_effect)

    if method == "nonoverlap":
        point, lo, hi = mean_ci_nonoverlap(ic, max(1, horizon), alpha=alpha)
    elif method in ("fixedb_h", "fixedb_2h"):
        bandwidth = horizon if method == "fixedb_h" else 2 * horizon
        point, lo, hi = mean_ci_fixedb(ic, bandwidth, alpha=alpha)
    elif method == "blockboot":
        point, lo, hi = mean_ci_blockboot(ic, max(1, 2 * horizon), alpha=alpha)
    elif method == "circshift":
        point, lo, hi = mean_ci_circshift(
            _panel_cell(signals, fwd, max(1, horizon)), np.random.default_rng(0),
            alpha=alpha)
    else:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")

    return EdgeEstimate(
        point=float(point), lo=float(lo), hi=float(hi), n=int(len(finite)),
        horizon=horizon, method=method, alpha=alpha, min_effect=min_effect,
    )


def _panel_cell(signals: pd.DataFrame, fwd: pd.DataFrame, horizon: int) -> Cell:
    """Build an inference ``Cell`` from the factor's panels.

    Only the shift test needs the panels rather than just the IC series.  Rows
    that are not fully finite are dropped, because the shift test requires
    row-uniform NaN structure.

    ``w = 1`` because a generic factor carries no rolling *signal* window of
    its own: the only autocorrelation in its IC series comes from the overlap
    of the ``horizon``-day forward returns.  ``make_cell`` is deliberately not
    used here, because it re-slices the panels to force exactly ``n_obs``
    observations and would discard a row and change the series.
    """
    sig = signals.to_numpy(dtype=float)
    fw = fwd.to_numpy(dtype=float)
    keep = np.isfinite(sig).all(axis=1) & np.isfinite(fw).all(axis=1)
    s, f = sig[keep], fw[keep]
    return Cell(w=1, h=int(horizon), ic=rowwise_corr(s, f), signal=s, fwd=f)


def recovers(
    factor_source: str,
    seed: int,
    cfg: MarketConfig | None = None,
    signal_name: str = "strong",
    min_corr: float = 0.5,
    selection_fraction: float = 0.8,
) -> bool:
    """True if the factor's rank-correlation with a planted oracle exceeds min_corr.

    Evaluates on the *selection* (first `selection_fraction`) of the base
    market so it matches what an ML loop would see during factor search.

    Parameters
    ----------
    factor_source    : factor to evaluate
    seed             : market seed
    signal_name      : planted oracle to compare against
    min_corr         : minimum Spearman rank correlation threshold
    selection_fraction : fraction of data to use as selection period
    """
    if cfg is None:
        cfg = MarketConfig()

    # Regenerate the base market (uses same seed → deterministic).
    md = generate(seed, cfg)
    n = len(md.dates)
    sel = int(n * selection_fraction)

    # Selection slice.
    sel_md = MarketData(
        dates=md.dates[:sel],
        assets=md.assets,
        open=md.open.iloc[:sel],
        high=md.high.iloc[:sel],
        low=md.low.iloc[:sel],
        close=md.close.iloc[:sel],
        volume=md.volume.iloc[:sel],
        seed=md.seed,
        config=md.config,
    )
    data = _pack_ohlcv(sel_md)

    # Evaluate the candidate factor.
    try:
        raw_candidate = _exec_factor(factor_source, data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Candidate factor failed: {exc}") from exc

    # Evaluate the oracle.
    oracle_src = oracle_source(signal_name, seed)
    try:
        raw_oracle = _exec_factor(oracle_src, data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Oracle factor failed: {exc}") from exc

    cand_signals = _normalise_signals(raw_candidate, sel_md)
    oracle_signals = _normalise_signals(raw_oracle, sel_md)

    # Flatten to 1-D for rank correlation.
    c_flat = cand_signals.values.flatten()
    o_flat = oracle_signals.values.flatten()

    # Remove NaN pairs.
    mask = np.isfinite(c_flat) & np.isfinite(o_flat)
    if mask.sum() < 20:
        return False

    rho, _ = stats.spearmanr(c_flat[mask], o_flat[mask])
    return float(rho) >= min_corr
