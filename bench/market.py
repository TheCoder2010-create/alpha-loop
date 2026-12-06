"""bench/market.py — Seeded synthetic market generator.

Public API
----------
MarketConfig      Difficulty / shape parameters.
generate(seed, cfg) -> MarketData
    Returns OHLCV panels + plants the truth manifest at bench_truth/<seed>.json.
null_market(seed, cfg) -> MarketData
    Same structure but zero planted signal betas.
MarketData        Named container for all panels + config snapshot.

Design
------
Price dynamics: each asset follows geometric Brownian motion with
  - a common market factor (correlated cross-sectionally)
  - idiosyncratic noise

Planted signals inject a small return predictability component:

  ret[t+1] += beta(t) * z_signal[t]   (z_signal is the latent factor)

The beta and signal parameters are deterministic functions of *seed* so
every draw from the same seed reproduces the same structure, but different
seeds produce different windows/thresholds/betas so the generator cannot
be memorised.

Truth manifest (bench_truth/<seed>.json) is written OUTSIDE the data/
directory tree that sandbox workers see.  It records the planted parameters
so truth.py can evaluate recovery.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Directory for truth manifests (sibling of bench/, not inside data/).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
TRUTH_DIR = _REPO_ROOT / "bench_truth"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MarketConfig:
    """Shape and difficulty settings for the synthetic market.

    All parameters here are *structural* (not signal-specific); signal
    parameters are derived from the seed so they vary per draw.
    """
    n_assets: int = 50
    n_days: int = 500

    # Annualised GBM parameters.
    annual_vol: float = 0.30        # typical stock vol
    market_beta: float = 0.60       # cross-sectional correlation driver
    market_vol: float = 0.18        # common factor vol
    drift: float = 0.08             # annual drift (largely irrelevant for IC)

    # Target IC for planted signals (before noise); actual IC will vary.
    target_ic_strong: float = 0.04
    target_ic_weak: float = 0.015
    target_ic_interaction: float = 0.025
    # Decaying signal: IC decays from this value to ~0 over n_days.
    target_ic_decaying_start: float = 0.035

    # Volume parameters.
    base_volume: float = 1_000_000.0
    vol_vol: float = 0.5             # log-normal vol of volume


# ---------------------------------------------------------------------------
# Public container
# ---------------------------------------------------------------------------

class MarketData(NamedTuple):
    """Container for all OHLCV panels produced by the generator."""

    dates: pd.DatetimeIndex          # shape (n_days,)
    assets: list[str]                # length n_assets

    open: pd.DataFrame               # shape (n_days, n_assets)
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    # Planted parameters serialised into the truth manifest.
    seed: int
    config: MarketConfig


# ---------------------------------------------------------------------------
# Planted-signal parameter sampler
# ---------------------------------------------------------------------------

@dataclass
class PlantedParams:
    """Signal-specific parameters derived deterministically from seed."""

    # strong: momentum window (days)
    strong_window: int = 5
    # strong: fraction of return variance explained by the planted factor
    strong_beta: float = 0.0

    # weak: volume lookback window
    weak_vol_window: int = 20
    # weak: spike threshold (z-score above this triggers the signal)
    weak_spike_z: float = 1.5
    # weak: sign (+1 mean-reversion, -1 momentum)
    weak_sign: int = -1
    weak_beta: float = 0.0

    # interaction: same momentum window as strong, vol-regime threshold
    interaction_vol_percentile: float = 50.0
    interaction_vol_lookback: int = 20
    interaction_beta: float = 0.0

    # decaying: initial beta, decays linearly to zero
    decaying_window: int = 5
    decaying_beta0: float = 0.0

    # Whether this is a null market (all betas zero).
    is_null: bool = False


def _sample_planted_params(
    seed: int, cfg: MarketConfig, null: bool = False
) -> PlantedParams:
    """Draw planted parameters from seed so they vary per draw."""
    rng = np.random.default_rng(seed ^ 0xDEADBEEF)

    # Daily vol ≈ annual_vol / sqrt(252)
    daily_vol = cfg.annual_vol / math.sqrt(252)

    # --- strong signal ---
    # We want: Corr(signal[t], ret[t+1]) ≈ target_ic_strong
    # ret[t+1] += beta_s * z[t] where z[t] = pct_change(w)
    # β_s is chosen so the target IC is achieved approximately.
    strong_window = int(rng.integers(4, 7))  # 4–6 days
    # IC ≈ beta_s / sqrt(beta_s² + noise²); noise ≈ daily_vol
    # → beta_s ≈ IC * daily_vol / sqrt(1 - IC²)
    ic_s = cfg.target_ic_strong
    strong_beta = ic_s * daily_vol / math.sqrt(1 - ic_s ** 2 + 1e-9)

    # --- weak signal ---
    weak_vol_window = int(rng.integers(15, 25))
    weak_spike_z = float(rng.uniform(1.2, 2.0))
    weak_sign = int(rng.choice([-1, 1]))  # mean-reversion or momentum
    ic_w = cfg.target_ic_weak
    weak_beta = ic_w * daily_vol / math.sqrt(1 - ic_w ** 2 + 1e-9)

    # --- interaction signal ---
    interaction_vol_percentile = float(rng.uniform(40.0, 60.0))
    interaction_vol_lookback = int(rng.integers(10, 25))
    ic_i = cfg.target_ic_interaction
    interaction_beta = ic_i * daily_vol / math.sqrt(1 - ic_i ** 2 + 1e-9)

    # --- decaying signal ---
    decaying_window = int(rng.integers(4, 7))
    ic_d0 = cfg.target_ic_decaying_start
    decaying_beta0 = ic_d0 * daily_vol / math.sqrt(1 - ic_d0 ** 2 + 1e-9)

    if null:
        strong_beta = 0.0
        weak_beta = 0.0
        interaction_beta = 0.0
        decaying_beta0 = 0.0

    return PlantedParams(
        strong_window=strong_window,
        strong_beta=strong_beta,
        weak_vol_window=weak_vol_window,
        weak_spike_z=weak_spike_z,
        weak_sign=weak_sign,
        weak_beta=weak_beta,
        interaction_vol_percentile=interaction_vol_percentile,
        interaction_vol_lookback=interaction_vol_lookback,
        interaction_beta=interaction_beta,
        decaying_window=decaying_window,
        decaying_beta0=decaying_beta0,
        is_null=null,
    )


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def _generate_core(
    seed: int,
    cfg: MarketConfig,
    params: PlantedParams,
    noise_seed: int | None = None,
) -> MarketData:
    """Generate OHLCV panels given planted parameters.

    `noise_seed` overrides the noise component seed — used by truth.py to
    draw fresh noise while keeping the same planted structure.
    """
    if noise_seed is None:
        noise_seed = seed

    rng = np.random.default_rng(noise_seed)
    n = cfg.n_days
    a = cfg.n_assets
    dt = 1.0 / 252.0  # one trading day
    drift_daily = (cfg.drift - 0.5 * cfg.annual_vol ** 2) * dt
    vol_daily = cfg.annual_vol * math.sqrt(dt)
    mkt_vol_daily = cfg.market_vol * math.sqrt(dt)

    # --- Common market factor shocks ---
    mkt_shocks = rng.standard_normal(n)  # shape (n,)

    # --- Idiosyncratic shocks ---
    idio_vol = math.sqrt(max(vol_daily ** 2 - (cfg.market_beta * mkt_vol_daily) ** 2, 1e-9))
    idio_shocks = rng.standard_normal((n, a))  # shape (n, a)

    # --- Latent signal values (lagged by 1) ---
    # We compute the latent z signals one day ahead of their effect.

    # strong latent: z[t] = standardised rolling momentum at time t
    # We bootstrap the first `window` days with iid noise.
    z_strong = rng.standard_normal((n, a)) * 0.01   # small noise base
    # actual momentum computed below after close is built; we use pre-noise close here.
    # To avoid circularity we build the latent z from pure noise first, then bake
    # it into the return shocks, then reconstruct close.

    # Build a *pure-noise* log-return matrix first to derive the signal values.
    pure_log_ret = (
        drift_daily
        + cfg.market_beta * mkt_shocks[:, None] * mkt_vol_daily
        + idio_shocks * idio_vol
    )  # shape (n, a)

    # Cumulative close from pure noise.
    pure_close = 100.0 * np.exp(np.cumsum(pure_log_ret, axis=0))

    # ── Compute latent signal values from pure-noise close ────────────────

    # strong: z_s[t] = standardised pct_change(w) at t (lagged; used at t for t+1)
    w_s = params.strong_window
    z_s = np.full((n, a), np.nan)
    for t in range(w_s, n):
        raw = pure_close[t] / pure_close[t - w_s] - 1.0
        mu = raw.mean()
        sd = raw.std() + 1e-9
        z_s[t] = (raw - mu) / sd

    # weak: volume-spike z-score
    # Volume is lognormal; we simulate it here just for the latent signal.
    log_vol_base = np.log(cfg.base_volume) + rng.standard_normal((n, a)) * cfg.vol_vol
    pure_volume = np.exp(log_vol_base)
    w_v = params.weak_vol_window
    z_w = np.full((n, a), np.nan)
    for t in range(w_v, n):
        log_v = np.log(pure_volume[t - w_v:t] + 1e-9)
        mu_v = log_v.mean(axis=0)
        sd_v = log_v.std(axis=0) + 1e-9
        z_w[t] = (np.log(pure_volume[t] + 1e-9) - mu_v) / sd_v

    # interaction: z_int[t] = z_s[t] if realised vol > percentile, else 0
    w_iv = params.interaction_vol_lookback
    high_vol_regime = np.zeros((n, a))
    for t in range(w_iv, n):
        realised_vol = np.abs(pure_log_ret[t - w_iv:t]).std(axis=0)
        threshold = np.percentile(
            [np.abs(pure_log_ret[max(0, t - w_iv * 4):t]).std(axis=0).mean()],
            params.interaction_vol_percentile,
        )
        high_vol_regime[t] = (realised_vol > threshold).astype(float)

    z_int = z_s * high_vol_regime

    # decaying: same as strong but beta fades linearly
    decay_schedule = np.linspace(1.0, 0.0, n)  # shape (n,)

    # ── Inject planted signal into returns ───────────────────────────────
    # Return at t = noise[t] + beta_s * z_s[t-1] + beta_w * z_w[t-1] + ...
    # (z values at t-1 predict returns at t)

    signal_component = np.zeros((n, a))

    for t in range(1, n):
        if not np.all(np.isnan(z_s[t - 1])):
            zs = np.nan_to_num(z_s[t - 1])
            signal_component[t] += params.strong_beta * zs

        if not np.all(np.isnan(z_w[t - 1])):
            zw = np.nan_to_num(z_w[t - 1])
            signal_component[t] += params.weak_beta * params.weak_sign * (-zw)
            # negative: high volume spike → mean reversion (future return down)

        if not np.all(np.isnan(z_int[t - 1])):
            zi = np.nan_to_num(z_int[t - 1])
            signal_component[t] += params.interaction_beta * zi

        # decaying: beta decays linearly
        decaying_beta_t = params.decaying_beta0 * decay_schedule[t]
        if not np.all(np.isnan(z_s[t - 1])):
            zs = np.nan_to_num(z_s[t - 1])
            signal_component[t] += decaying_beta_t * zs

    # Final log returns with signal baked in.
    final_log_ret = pure_log_ret + signal_component  # shape (n, a)

    # ── Build OHLCV ───────────────────────────────────────────────────────

    # Close: cumulative from initial price 100.
    close_arr = 100.0 * np.exp(np.cumsum(final_log_ret, axis=0))

    # Intraday range: sampled from beta distribution for realistic H/L.
    intraday_range_pct = rng.beta(2, 10, size=(n, a)) * 0.03  # up to ~3%
    intraday_mid_pct = rng.uniform(-0.5, 0.5, size=(n, a))

    high_arr = close_arr * (1 + intraday_range_pct * (0.5 + intraday_mid_pct))
    low_arr = close_arr * (1 - intraday_range_pct * (0.5 - intraday_mid_pct))

    prev_close = np.vstack([np.full((1, a), 100.0), close_arr[:-1]])
    # Open near previous close with a small gap.
    open_gap = rng.uniform(-0.005, 0.005, size=(n, a))
    open_arr = prev_close * (1 + open_gap)
    high_arr = np.maximum(high_arr, open_arr)
    low_arr = np.minimum(low_arr, open_arr)

    # Volume: lognormal, with vol spikes when price moves a lot.
    vol_shock_factor = 1.0 + 2.0 * np.abs(final_log_ret) / (vol_daily + 1e-9)
    volume_arr = pure_volume * vol_shock_factor

    # ── Assemble DataFrames ───────────────────────────────────────────────

    dates = pd.bdate_range("2015-01-02", periods=n, freq="B")
    assets = [f"A{i:03d}" for i in range(a)]

    def _df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=dates, columns=assets)

    return MarketData(
        dates=dates,
        assets=assets,
        open=_df(open_arr),
        high=_df(high_arr),
        low=_df(low_arr),
        close=_df(close_arr),
        volume=_df(volume_arr),
        seed=seed,
        config=cfg,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate(
    seed: int,
    cfg: MarketConfig | None = None,
) -> MarketData:
    """Generate a seeded synthetic market with all four planted signals.

    Writes bench_truth/<seed>.json with planted parameters.
    Returns MarketData with OHLCV panels.
    """
    if cfg is None:
        cfg = MarketConfig()

    params = _sample_planted_params(seed, cfg, null=False)
    _write_manifest(seed, cfg, params)
    return _generate_core(seed, cfg, params)


def null_market(
    seed: int,
    cfg: MarketConfig | None = None,
) -> MarketData:
    """Generate a market with zero planted signal betas (pure noise).

    Writes bench_truth/<seed>_null.json.
    Returns MarketData identical in structure to generate() but no edge.
    """
    if cfg is None:
        cfg = MarketConfig()

    params = _sample_planted_params(seed, cfg, null=True)
    _write_manifest(seed, cfg, params, suffix="_null")
    return _generate_core(seed, cfg, params)


# ---------------------------------------------------------------------------
# Truth manifest
# ---------------------------------------------------------------------------

def _write_manifest(
    seed: int,
    cfg: MarketConfig,
    params: PlantedParams,
    suffix: str = "",
) -> Path:
    """Write JSON manifest to bench_truth/<seed><suffix>.json."""
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    path = TRUTH_DIR / f"{seed}{suffix}.json"
    manifest = {
        "seed": seed,
        "config": asdict(cfg),
        "params": asdict(params),
    }
    path.write_text(json.dumps(manifest, indent=2))
    return path


def load_manifest(seed: int, null: bool = False) -> dict:
    """Load a previously written truth manifest."""
    suffix = "_null" if null else ""
    path = TRUTH_DIR / f"{seed}{suffix}.json"
    if not path.exists():
        raise FileNotFoundError(f"No manifest for seed={seed} null={null} at {path}")
    return json.loads(path.read_text())


def load_params(seed: int, null: bool = False) -> PlantedParams:
    """Reconstruct PlantedParams from a saved manifest."""
    manifest = load_manifest(seed, null=null)
    return PlantedParams(**manifest["params"])


def load_config(seed: int, null: bool = False) -> MarketConfig:
    """Reconstruct MarketConfig from a saved manifest."""
    manifest = load_manifest(seed, null=null)
    return MarketConfig(**manifest["config"])
