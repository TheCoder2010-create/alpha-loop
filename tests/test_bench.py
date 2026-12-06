"""tests/test_bench.py — Tests for bench/market.py, bench/oracles.py, bench/truth.py.

Test strategy
-------------
1. Market generation: shape, OHLCV sanity (high ≥ close ≥ low), manifest written.
2. Null market: planted betas are zero; true_edge is near zero.
3. Oracle factors: true_edge is positive for strong/weak; oracle recovers itself.
4. Noise factor: true_edge ≈ 0; does NOT recover the oracle.
5. Interaction oracle: true_edge positive.
6. Decaying oracle: IC positive on first half, lower on second half.
7. Seed variation: different seeds produce different markets.
8. Truth manifest: written outside data/; contains expected fields.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow bench/ as a top-level import when running from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.market import (
    TRUTH_DIR,
    MarketConfig,
    MarketData,
    generate,
    load_manifest,
    load_params,
    null_market,
)
from bench.oracles import SIGNAL_NAMES, make_factor, noise_factor, oracle_source
from bench.truth import compute_ic_series, recovers, true_edge

# Use a small config for speed in tests.
_FAST_CFG = MarketConfig(n_assets=20, n_days=200)
_SEED = 7


# ---------------------------------------------------------------------------
# 1. Market generation — shape and OHLCV sanity
# ---------------------------------------------------------------------------

def test_market_shape() -> None:
    md = generate(_SEED, _FAST_CFG)
    assert md.close.shape == (_FAST_CFG.n_days, _FAST_CFG.n_assets)
    assert md.open.shape == md.close.shape
    assert md.high.shape == md.close.shape
    assert md.low.shape == md.close.shape
    assert md.volume.shape == md.close.shape


def test_ohlcv_sanity() -> None:
    md = generate(_SEED, _FAST_CFG)
    # high ≥ close and high ≥ open (allow tiny float tolerance)
    assert (md.high.values >= md.close.values - 1e-9).all(), "high < close"
    assert (md.high.values >= md.open.values - 1e-9).all(), "high < open"
    # low ≤ close and low ≤ open
    assert (md.low.values <= md.close.values + 1e-9).all(), "low > close"
    assert (md.low.values <= md.open.values + 1e-9).all(), "low > open"
    # volume positive
    assert (md.volume.values > 0).all(), "non-positive volume"
    # prices positive
    assert (md.close.values > 0).all(), "non-positive close"


def test_market_assets_and_dates() -> None:
    md = generate(_SEED, _FAST_CFG)
    assert len(md.assets) == _FAST_CFG.n_assets
    assert len(md.dates) == _FAST_CFG.n_days
    assert all(a.startswith("A") for a in md.assets)


# ---------------------------------------------------------------------------
# 2. Truth manifest written outside data/
# ---------------------------------------------------------------------------

def test_manifest_created() -> None:
    generate(_SEED, _FAST_CFG)
    path = TRUTH_DIR / f"{_SEED}.json"
    assert path.exists(), f"manifest not found at {path}"


def test_manifest_outside_data_dir() -> None:
    """Truth manifest must not be under a path named 'data'."""
    generate(_SEED, _FAST_CFG)
    path = TRUTH_DIR / f"{_SEED}.json"
    assert "data" not in str(path).replace("\\", "/").split("/"), \
        f"manifest is under a 'data' directory: {path}"


def test_manifest_fields() -> None:
    generate(_SEED, _FAST_CFG)
    m = load_manifest(_SEED)
    assert "seed" in m
    assert "config" in m
    assert "params" in m
    p = m["params"]
    for field in ("strong_window", "strong_beta", "weak_vol_window",
                  "weak_beta", "interaction_beta", "decaying_beta0", "is_null"):
        assert field in p, f"missing field '{field}' in params"


def test_null_manifest_betas_zero() -> None:
    null_market(_SEED, _FAST_CFG)
    m = load_manifest(_SEED, null=True)
    p = m["params"]
    assert p["is_null"] is True
    assert p["strong_beta"] == 0.0
    assert p["weak_beta"] == 0.0
    assert p["interaction_beta"] == 0.0
    assert p["decaying_beta0"] == 0.0


# ---------------------------------------------------------------------------
# 3. Seed variation
# ---------------------------------------------------------------------------

def test_different_seeds_different_markets() -> None:
    md_a = generate(_SEED, _FAST_CFG)
    md_b = generate(_SEED + 1, _FAST_CFG)
    # Closing prices should differ substantially.
    diff = np.abs(md_a.close.values - md_b.close.values).mean()
    assert diff > 1.0, "markets for different seeds are suspiciously similar"


def test_same_seed_reproducible() -> None:
    md_a = generate(_SEED, _FAST_CFG)
    md_b = generate(_SEED, _FAST_CFG)
    np.testing.assert_array_equal(md_a.close.values, md_b.close.values)


# ---------------------------------------------------------------------------
# 4. Null market has no edge
# ---------------------------------------------------------------------------

def test_null_market_true_edge_near_zero() -> None:
    """Null market should give approximately zero IC for every oracle."""
    null_market(_SEED, _FAST_CFG)

    # We need a source that just computes momentum — it should have ~0 IC on null.
    strong_src = oracle_source("strong", _SEED)

    # We eval on null market by patching load_params to return null params.
    # Easier: re-generate null params directly and use _generate_core.
    from bench.market import _generate_core, _sample_planted_params
    null_params = _sample_planted_params(_SEED, _FAST_CFG, null=True)
    null_cfg = MarketConfig(n_assets=20, n_days=1000)
    md = _generate_core(_SEED, null_cfg, null_params, noise_seed=(_SEED ^ 0x5F3759DF) & 0xFFFFFFFF)

    from bench.truth import _exec_factor, _normalise_signals, compute_ic_series
    data = _pack_md(md)
    raw = _exec_factor(strong_src, data)
    signals = _normalise_signals(raw, md)
    ic = compute_ic_series(signals, md.close).dropna()
    mean_ic = float(ic.mean())
    assert abs(mean_ic) < 0.015, \
        f"null market should have near-zero IC, got {mean_ic:.4f}"


# ---------------------------------------------------------------------------
# 5. Oracle factors have positive true_edge
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("signal", ["strong", "weak"])
def test_oracle_true_edge_positive(signal: str) -> None:
    """Oracle factors should detect a real edge (positive mean IC)."""
    generate(_SEED, _FAST_CFG)  # ensure manifest exists
    src = oracle_source(signal, _SEED)
    edge = true_edge(src, _SEED, cfg=_FAST_CFG)
    assert edge > 0.005, \
        f"oracle '{signal}' has near-zero or negative true_edge: {edge:.4f}"


def test_noise_factor_true_edge_near_zero() -> None:
    """White noise has no edge."""
    generate(_SEED, _FAST_CFG)
    src = noise_factor().source
    edge = true_edge(src, _SEED, cfg=_FAST_CFG)
    assert abs(edge) < 0.015, \
        f"noise factor should have near-zero IC, got {edge:.4f}"


# ---------------------------------------------------------------------------
# 6. Oracle factor recovers itself
# ---------------------------------------------------------------------------

def test_oracle_recovers_itself() -> None:
    """The strong oracle should have rank-corr ≥ 0.5 with itself."""
    generate(_SEED, _FAST_CFG)
    src = oracle_source("strong", _SEED)
    result = recovers(src, _SEED, cfg=_FAST_CFG, signal_name="strong", min_corr=0.5)
    assert result, "oracle 'strong' did not recover itself (rank-corr < 0.5)"


def test_noise_does_not_recover_oracle() -> None:
    """White noise should not recover the strong oracle."""
    generate(_SEED, _FAST_CFG)
    src = noise_factor().source
    result = recovers(src, _SEED, cfg=_FAST_CFG, signal_name="strong", min_corr=0.5)
    assert not result, "noise factor spuriously recovered the oracle"


# ---------------------------------------------------------------------------
# 7. Interaction oracle
# ---------------------------------------------------------------------------

def test_interaction_oracle_true_edge_positive() -> None:
    generate(_SEED, _FAST_CFG)
    src = oracle_source("interaction", _SEED)
    edge = true_edge(src, _SEED, cfg=_FAST_CFG)
    assert edge > 0.003, \
        f"interaction oracle has near-zero true_edge: {edge:.4f}"


# ---------------------------------------------------------------------------
# 8. Decaying oracle has declining IC over time
# ---------------------------------------------------------------------------

def test_decaying_signal_ic_higher_in_first_half() -> None:
    """Decaying oracle should have higher IC in the first half than second half."""
    from bench.market import _generate_core, _sample_planted_params
    from bench.truth import _exec_factor, _normalise_signals

    # Use a longer market so both halves have enough data.
    cfg = MarketConfig(n_assets=20, n_days=600)
    generate(_SEED, cfg)
    params = load_params(_SEED)

    # Regenerate so we control params precisely.
    md = _generate_core(_SEED, cfg, params)
    src = oracle_source("decaying", _SEED)
    data = _pack_md(md)
    raw = _exec_factor(src, data)
    signals = _normalise_signals(raw, md)
    ic_series = compute_ic_series(signals, md.close).dropna()

    n = len(ic_series)
    first_half = float(ic_series.iloc[:n // 2].mean())
    second_half = float(ic_series.iloc[n // 2:].mean())
    # First half IC should be higher (signal decays).
    assert first_half > second_half, \
        f"expected IC to decay: first_half={first_half:.4f}, second_half={second_half:.4f}"


# ---------------------------------------------------------------------------
# Helper: pack MarketData for truth.py
# ---------------------------------------------------------------------------

def _pack_md(md: MarketData) -> "bench.truth._PanelView":  # type: ignore[name-defined]
    """Wrap MarketData for truth.py _exec_factor."""
    from bench.truth import _PanelView
    return _PanelView(md)
