"""bench/truth.py — Ground-truth evaluation for planted signals.

Public API
----------
true_edge(factor_source, seed, cfg=None) -> float
    Evaluate a factor on a fresh large draw (5× longer, new noise seed).
    Returns mean cross-sectional IC (Pearson) of factor signal vs 1-day fwd return.
    A factor with no real edge returns IC ≈ 0.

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

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# Allow bench/ imports when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.market import (
    MarketConfig,
    MarketData,
    _generate_core,
    _sample_planted_params,
    generate,
    load_params,
)
from bench.oracles import oracle_source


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
    """
    if cfg is None:
        cfg = MarketConfig()

    params = load_params(seed)

    # Build 5× longer market with new noise.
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

    md = _generate_core(seed, long_cfg, params, noise_seed=noise_seed)
    data = _pack_ohlcv(md)

    try:
        raw = _exec_factor(factor_source, data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Factor failed on true-edge market: {exc}") from exc

    signals = _normalise_signals(raw, md)

    ic_series = compute_ic_series(signals, md.close, horizon=horizon)
    finite = ic_series.dropna()
    if len(finite) < 10:
        return float("nan")
    return float(finite.mean())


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
