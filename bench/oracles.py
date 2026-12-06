"""bench/oracles.py — Reference Factor source strings for each planted signal.

Each oracle is a valid Factor.source string (passed to SandboxRunner / exec'd
directly).  It uses only past OHLCV data, matching exactly what the planted
generator bakes in.

The oracle parameters are loaded from the truth manifest so they precisely
mirror the planted signal for a given seed.

Public API
----------
oracle_source(signal_name, seed) -> str
    Return a Factor.source string tuned to the seed's planted parameters.

SIGNAL_NAMES : tuple[str, ...]
    All valid signal names.

make_factor(signal_name, seed) -> Factor
    Convenience: build a Factor object ready for SandboxRunner.
"""
from __future__ import annotations

from alphaloop.factor import Factor
from bench.market import load_params

SIGNAL_NAMES: tuple[str, ...] = ("strong", "weak", "interaction", "decaying")


# ---------------------------------------------------------------------------
# Source templates (parametrised at build time, not at exec time)
# ---------------------------------------------------------------------------

def _strong_source(window: int) -> str:
    return f"""\
def calc(data):
    import pandas as pd
    import numpy as np
    close = data["close"]
    raw = close.pct_change({window})
    mu = raw.mean(axis=1)
    sd = raw.std(axis=1).replace(0, np.nan)
    z = raw.sub(mu, axis=0).div(sd, axis=0)
    return z.to_frame("signal") if isinstance(z, pd.Series) else z.rename(columns=lambda c: "signal_" + str(c))
"""


def _strong_source_panel(window: int) -> str:
    """Panel-aware version: data is a wide DataFrame, one column per asset."""
    return f"""\
def calc(data):
    import pandas as pd
    import numpy as np
    close = data["close"]
    raw = close.pct_change({window})
    # Cross-sectional standardise each row.
    mu = raw.mean(axis=1)
    sd = raw.std(axis=1).replace(0, np.nan)
    return raw.sub(mu, axis=0).div(sd, axis=0)
"""


def _weak_source(vol_window: int, spike_z: float, sign: int) -> str:
    direction = -sign
    return f"""\
def calc(data):
    import pandas as pd
    import numpy as np
    vol = data["volume"]
    log_vol = np.log(vol + 1)
    mu = log_vol.rolling({vol_window}).mean()
    sd = log_vol.rolling({vol_window}).std().replace(0, np.nan)
    z = (log_vol - mu) / sd
    signal = z * {direction}
    mu_cs = signal.mean(axis=1)
    sd_cs = signal.std(axis=1).replace(0, np.nan)
    return signal.sub(mu_cs, axis=0).div(sd_cs, axis=0)
"""


def _interaction_source(momentum_window: int, vol_lookback: int, vol_percentile: float) -> str:
    return f"""\
def calc(data):
    import pandas as pd
    import numpy as np
    close = data["close"]
    mom = close.pct_change({momentum_window})
    daily_ret = close.pct_change(1)
    realised_vol = daily_ret.rolling({vol_lookback}).std()
    vol_median = realised_vol.median(axis=1)
    high_vol = (realised_vol.gt(vol_median, axis=0)).astype(float)
    signal = mom * high_vol
    mu = signal.mean(axis=1)
    sd = signal.std(axis=1).replace(0, np.nan)
    return signal.sub(mu, axis=0).div(sd, axis=0)
"""


def _decaying_source(window: int) -> str:
    return f"""\
def calc(data):
    import pandas as pd
    import numpy as np
    close = data["close"]
    raw = close.pct_change({window})
    mu = raw.mean(axis=1)
    sd = raw.std(axis=1).replace(0, np.nan)
    return raw.sub(mu, axis=0).div(sd, axis=0)
"""


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def oracle_source(signal_name: str, seed: int) -> str:
    """Return a Factor.source string tuned to `seed`'s planted parameters."""
    params = load_params(seed)

    if signal_name == "strong":
        return _strong_source_panel(params.strong_window)
    if signal_name == "weak":
        return _weak_source(params.weak_vol_window, params.weak_spike_z, params.weak_sign)
    if signal_name == "interaction":
        return _interaction_source(
            params.strong_window,
            params.interaction_vol_lookback,
            params.interaction_vol_percentile,
        )
    if signal_name == "decaying":
        return _decaying_source(params.decaying_window)

    raise ValueError(
        f"Unknown signal '{signal_name}'. Valid: {SIGNAL_NAMES}"
    )


def make_factor(signal_name: str, seed: int) -> Factor:
    """Build a Factor object for the oracle signal."""
    source = oracle_source(signal_name, seed)
    window_map = {
        "strong": lambda p: p.strong_window,
        "weak": lambda p: p.weak_vol_window,
        "interaction": lambda p: p.interaction_vol_lookback,
        "decaying": lambda p: p.decaying_window,
    }
    params = load_params(seed)
    window = window_map[signal_name](params)
    inputs = ["close", "volume"] if signal_name == "weak" else ["close"]
    return Factor(
        name=f"oracle_{signal_name}_s{seed}",
        window_length=window,
        inputs=inputs,
        source=source,
    )


# ---------------------------------------------------------------------------
# Noise baseline (for comparison in tests)
# ---------------------------------------------------------------------------

NOISE_SOURCE = """\
def calc(data):
    import pandas as pd
    import numpy as np
    close = data["close"]
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(close.shape)
    return pd.DataFrame(noise, index=close.index, columns=close.columns)
"""


def noise_factor() -> Factor:
    """A factor that is pure white noise — should have zero true_edge."""
    return Factor(
        name="noise_baseline",
        window_length=1,
        inputs=["close"],
        source=NOISE_SOURCE,
    )
