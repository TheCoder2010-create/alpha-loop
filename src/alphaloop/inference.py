"""Size-correct inference for the mean of an overlapping-horizon IC series.

Why this module exists
----------------------
A Newey-West t-statistic with lag equal to the prediction horizon over-rejects
on rolling-mean signals: the IC series carries slowly decaying positive
autocorrelation (the ACF is still near 0.2 at lag 10 for a 20-day window) and
the Bartlett taper truncates it, so the long-run variance is under-estimated by
12-25 %.  Widening the lag does not repair the size, because a wider Bartlett
window makes the variance *estimate* itself noisy on a couple of hundred
observations.

This module supplies five two-sided tests of ``H0: E[IC] = 0``:

    circshift    circular-shift permutation of the signal panel
    blockboot    circular block bootstrap of the IC series
    fixedb_h     Newey-West t with a fixed-b critical value, bandwidth h
    fixedb_2h    same, bandwidth 2h
    nonoverlap   subsample every max(w, h) dates, plain t-test

``circshift`` needs the signal and forward-return panels that produced the IC
series; the rest need only the series.

Circular-shift detail
---------------------
A circular shift of the IC *series* is a permutation, so the mean is exactly
invariant and such a test has ``p == 1`` by construction.  The permutation must
therefore act on the signal *panel* (rows = dates, columns = assets) and the IC
series must be recomputed after each shift: shifting the signal against a fixed
forward-return panel destroys the alignment while preserving the signal's
autocorrelation.  Shifts with ``|s| < w + h`` are excluded so the test cannot
recycle the overlap that creates the autocorrelation in the first place.

Fixed-b critical values
-----------------------
Fixed-b asymptotics: with bandwidth ``B``, ``T`` observations and ``b = B / T``,
the Bartlett-weighted t-statistic converges to a non-normal limit that depends
on ``b`` alone.  :func:`fixedb_reference` returns the *finite-sample* null
distribution of that t-statistic -- iid Gaussian data of length ``T``,
studentised with the same Bartlett bandwidth -- which is the fixed-b reference
evaluated at the realised ``(T, B)`` rather than at its ``T -> infinity``
limit.  Working in finite sample avoids discretising the Brownian quadratic
form, whose discretisation error exceeds the effect being measured at small
``b``.

That reference is the *serially independent* null.  This is the fixed-b
construction: the kernel is meant to absorb the dependence, so the reference
distribution comes from iid data and only the bandwidth carries the
serial-correlation information.  Whether that suffices on an MA``(w + h - 1)``
IC series is an empirical question, answered by
``experiments/test_b_methods.py``: it does not, except when ``B`` is close to
``T``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

MIN_ASSETS = 5
STD_EPS = 1e-12

#: Ordered registry.  ``fixedb_h`` and ``fixedb_2h`` share one implementation.
METHODS: tuple[str, ...] = (
    "circshift",
    "blockboot",
    "fixedb_h",
    "fixedb_2h",
    "nonoverlap",
)

_KV_CACHE: dict[tuple[int, int], np.ndarray] = {}


# ---------------------------------------------------------------------------
# Panel primitives
# ---------------------------------------------------------------------------


def rolling_mean_panel(a: np.ndarray, w: int) -> np.ndarray:
    """Rolling mean over axis 0 with ``min_periods=w`` (NaN in the first w-1 rows).

    Vectorised equivalent of ``DataFrame.rolling(w).mean()`` for finite input.
    """
    n = a.shape[0]
    out = np.full(a.shape, np.nan)
    if n < w or w < 1:
        return out
    cs = np.concatenate(
        [np.zeros((1, a.shape[1]), dtype=np.float64), np.cumsum(a, axis=0, dtype=np.float64)],
        axis=0,
    )
    out[w - 1 :] = (cs[w:] - cs[:-w]) / w
    return out


def forward_return_panel(close: np.ndarray, h: int) -> np.ndarray:
    """``close[t+h] / close[t] - 1`` with NaN in the final ``h`` rows."""
    out = np.full(close.shape, np.nan)
    if h <= 0:
        return close.copy()
    out[:-h] = close[h:] / close[:-h] - 1.0
    return out


def rowwise_corr(
    s: np.ndarray, r: np.ndarray, min_n: int = MIN_ASSETS, min_std: float = STD_EPS
) -> np.ndarray:
    """Row-wise Pearson correlation of two (T, A) panels, pairwise-NaN aware."""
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
    ic[(ss / np.maximum(cnt, 1) < min_std**2) | (rr / np.maximum(cnt, 1) < min_std**2)] = np.nan
    return ic


def unit_rows(panel: np.ndarray, min_std: float = STD_EPS) -> tuple[np.ndarray, np.ndarray]:
    """Centre and unit-normalise every valid row.

    Returns ``(z, valid)`` where invalid rows are all-zero (so a dot product
    against them contributes nothing) and ``valid`` marks rows that are fully
    finite with non-degenerate dispersion.

    Raises ``ValueError`` if the panel is NaN in some assets but not others:
    the shift test relies on the row-uniform structure produced by rolling
    means and forward returns.
    """
    finite = np.isfinite(panel)
    row_all = finite.all(axis=1)
    row_any = finite.any(axis=1)
    if not np.array_equal(row_any, row_all):
        raise ValueError("unit_rows requires row-uniform NaN structure")
    z = np.zeros(panel.shape, dtype=np.float64)
    valid = row_all.copy()
    if row_all.any():
        x = panel[row_all].astype(np.float64)
        x = x - x.mean(axis=1, keepdims=True)
        nrm = np.sqrt((x * x).sum(axis=1))
        good = nrm > min_std * math.sqrt(panel.shape[1])
        valid[np.flatnonzero(row_all)[~good]] = False
        zz = np.zeros_like(x)
        if good.any():
            zz[good] = x[good] / nrm[good, None]
        z[row_all] = zz
    return z, valid


def mean_ic_by_shift(
    zs: np.ndarray,
    vs: np.ndarray,
    zf: np.ndarray,
    vf: np.ndarray,
    shifts: Sequence[int],
    min_n: int = MIN_ASSETS,
    standardise: bool = True,
) -> np.ndarray:
    """Mean IC after shifting the signal panel by each lag in ``shifts``.

    ``s > 0`` moves the signal later in time: date ``t`` pairs signal row
    ``t - s`` with return row ``t``.  Both panels must already be unit-row
    normalised (see :func:`unit_rows`), which makes each date's contribution a
    plain dot product; invalid rows are zero vectors and drop out of the sum,
    while the denominator counts only dates where both rows are valid.

    A shift by ``s`` leaves only ``T - |s|`` paired dates, so the raw shifted
    mean is noisier than the observed mean by roughly ``sqrt(T / (T - |s|))``.
    ``standardise`` multiplies each shifted mean by ``sqrt(n_s / T)`` to put
    every null draw on the same effective sample size as the observed
    statistic; this is mean-preserving because ``E[m_s] = 0``.
    """
    t_len = zs.shape[0]
    n_assets = zs.shape[1]
    cross = np.zeros(2 * t_len - 1, dtype=np.float64)
    for a in range(n_assets):
        cross += np.correlate(zs[:, a], zf[:, a], mode="full")
    counts = np.correlate(vs.astype(np.float64), vf.astype(np.float64), mode="full")

    out = np.full(len(shifts), np.nan)
    for i, s in enumerate(shifts):
        if s >= t_len or s <= -t_len:
            continue
        j = t_len - 1 - int(s)  # np.correlate lag convention
        n = counts[j]
        if n < min_n:
            continue
        m = cross[j] / n
        if standardise:
            m *= math.sqrt(n / t_len)
        out[i] = m
    return out


def mean_ic_by_shift_reference(
    zs: np.ndarray,
    vs: np.ndarray,
    zf: np.ndarray,
    vf: np.ndarray,
    shifts: Sequence[int],
    min_n: int = MIN_ASSETS,
) -> np.ndarray:
    """Loop implementation of :func:`mean_ic_by_shift`, used to validate it."""
    t_len = zs.shape[0]
    out = np.full(len(shifts), np.nan)
    for i, s in enumerate(shifts):
        if s >= 0:
            a, b = zs[: t_len - s], zf[s:]
            va, vb = vs[: t_len - s], vf[s:]
        else:
            a, b = zs[-s:], zf[: t_len + s]
            va, vb = vs[-s:], vf[: t_len + s]
        m = va & vb
        n = int(m.sum())
        if n < min_n:
            continue
        out[i] = float(np.einsum("ij,ij->i", a, b).sum()) / n
    return out


# ---------------------------------------------------------------------------
# Evaluation context
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    """Everything the tests need for one (w, h) cell."""

    w: int
    h: int
    ic: np.ndarray  # observed IC series (trailing n values)
    signal: np.ndarray  # (n, A) signal panel aligned to ic
    fwd: np.ndarray  # (n, A) forward-return panel aligned to ic
    zs: np.ndarray = field(init=False)
    vs: np.ndarray = field(init=False)
    zf: np.ndarray = field(init=False)
    vf: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.zs, self.vs = unit_rows(self.signal)
        self.zf, self.vf = unit_rows(self.fwd)

    @property
    def mean(self) -> float:
        """Mean of the observed IC series."""
        v = self.ic[np.isfinite(self.ic)]
        return float(v.mean()) if len(v) else float("nan")

    def allowed_shifts(self) -> np.ndarray:
        """Shifts with ``w + h <= |s| <= T // 2``, both directions.

        The lower bound keeps the signal window clear of the return window, so
        the shift really does destroy the overlap that creates the
        autocorrelation.  The upper bound keeps at least half the dates paired;
        without it the admissible set runs down to ``T - (w + h)`` dates, where
        a handful of observations dominate the null and inflate its spread.
        """
        t_len = len(self.ic)
        gap = self.w + self.h
        hi = t_len // 2
        if hi < gap:
            return np.empty(0, dtype=int)
        pos = np.arange(gap, hi + 1)
        return np.concatenate([pos, -pos])


# ---------------------------------------------------------------------------
# Method 1 - circular-shift permutation test
# ---------------------------------------------------------------------------


def p_circshift(cell: Cell, rng: np.random.Generator, n_perm: int = 999) -> float:
    """Two-sided circular-shift permutation p-value for the mean IC.

    ``n_perm`` shifts are drawn with replacement from the admissible set;
    duplicates are collapsed before evaluation, so the cost is bounded by the
    number of distinct admissible shifts.
    """
    allowed = cell.allowed_shifts()
    if allowed.size == 0:
        return float("nan")
    draws = rng.choice(allowed, size=n_perm, replace=True)
    uniq, inverse = np.unique(draws, return_inverse=True)
    means = mean_ic_by_shift(cell.zs, cell.vs, cell.zf, cell.vf, uniq)
    null = means[inverse]
    null = null[np.isfinite(null)]
    obs = abs(cell.mean)
    if not np.isfinite(obs) or len(null) == 0:
        return float("nan")
    return float((1.0 + np.sum(np.abs(null) >= obs)) / (1.0 + len(null)))


# ---------------------------------------------------------------------------
# Method 2 - circular block bootstrap
# ---------------------------------------------------------------------------


def block_bootstrap_means(
    ic: np.ndarray, block_len: int, rng: np.random.Generator, n_boot: int = 999
) -> np.ndarray:
    """Circular block-bootstrap resample means of the IC series."""
    v = ic[np.isfinite(ic)]
    t_len = len(v)
    if t_len == 0:
        return np.empty(0)
    length = max(1, min(int(block_len), t_len))
    n_blocks = int(math.ceil(t_len / length))
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    offsets = np.arange(length)
    idx = (starts[:, :, None] + offsets[None, None, :]) % t_len
    idx = idx.reshape(n_boot, -1)[:, :t_len]
    return v[idx].mean(axis=1)


def p_blockboot(
    cell: Cell, rng: np.random.Generator, n_boot: int = 999, block_len: int | None = None
) -> float:
    """Two-sided circular block-bootstrap p-value, block length ``w + h``.

    The bootstrap distribution of the mean is centred on the observed mean, so
    it is the *recentred* distribution ``mean* - mean`` that plays the role of
    the null: H0 says the mean is zero, and what has to be wider than the
    observed deviation is the resampling distribution of the deviation.
    """
    length = block_len if block_len is not None else cell.w + cell.h
    obs = cell.mean
    if not math.isfinite(obs):
        return float("nan")
    means = block_bootstrap_means(cell.ic, length, rng, n_boot=n_boot)
    if len(means) == 0:
        return float("nan")
    dev = np.abs(means - obs)
    return float((1.0 + np.sum(dev >= abs(obs))) / (1.0 + len(dev)))


# ---------------------------------------------------------------------------
# Method 3 - Newey-West t with fixed-b critical values
# ---------------------------------------------------------------------------


def nw_mean_tstat(v: np.ndarray, lag: int) -> tuple[float, float]:
    """Mean and Bartlett-kernel Newey-West t-statistic."""
    v = v[np.isfinite(v)]
    n = len(v)
    if n < lag + 2:
        return float("nan"), float("nan")
    m = float(v.mean())
    d = v - m
    nw = float((d * d).mean())
    for ell in range(1, lag + 1):
        wgt = 1.0 - ell / (lag + 1.0)
        nw += 2.0 * wgt * float((d[ell:] * d[:-ell]).mean())
    if nw <= 0:
        return m, float("nan")
    return m, float(m / math.sqrt(nw / n))


def fixedb_reference(
    t_len: int, lag: int, n_sims: int = 20000, seed: int = 20_250_101
) -> np.ndarray:
    """Finite-sample null distribution of ``|t_NW|`` at length ``t_len``.

    Draws iid Gaussian samples of length ``t_len``, studentises each with the
    Bartlett-kernel Newey-West estimator at ``lag``, and returns the absolute
    t-values.  This is the fixed-b reference evaluated at the realised
    ``(T, B)``; the scale of the reference is set by ``B / T``, so longer
    series push the critical values towards the normal ones.  Cached by
    ``(t_len, lag)``.
    """
    key = (int(t_len), int(lag))
    if key in _KV_CACHE:
        return _KV_CACHE[key]

    lag = int(lag)
    t_len = int(t_len)
    rng = np.random.default_rng(seed + 1_000_003 * key[0] + 9176 * key[1])
    out = np.empty(n_sims, dtype=np.float64)
    chunk = max(1, min(n_sims, 4_000_000 // max(t_len, 1)))
    for start in range(0, n_sims, chunk):
        stop = min(start + chunk, n_sims)
        z = rng.standard_normal((stop - start, t_len))
        m = z.mean(axis=1)
        d = z - m[:, None]
        nw = (d * d).mean(axis=1)
        for ell in range(1, lag + 1):
            wgt = 1.0 - ell / (lag + 1.0)
            nw += 2.0 * wgt * (d[:, ell:] * d[:, :-ell]).mean(axis=1)
        nw = np.maximum(nw, 1e-12)
        out[start:stop] = np.abs(m / np.sqrt(nw / t_len))
    out = out[np.isfinite(out)]
    _KV_CACHE[key] = out
    return out


def kv_critical(t_len: int, lag: int, alpha: float = 0.05, **kwargs: Any) -> float:
    """Fixed-b two-sided critical value at length ``t_len``, bandwidth ``lag``."""
    ref = fixedb_reference(t_len, lag, **kwargs)
    return float(np.quantile(ref, 1.0 - alpha))


def p_fixedb(cell: Cell, bandwidth: int, alpha: float = 0.05, **kwargs: Any) -> float:
    """Two-sided p-value for the NW t, referred to the fixed-b reference.

    ``bandwidth`` sets both the estimator and the reference distribution, so
    the two objects are consistent by construction.
    """
    v = cell.ic[np.isfinite(cell.ic)]
    if len(v) < bandwidth + 2:
        return float("nan")
    _, t = nw_mean_tstat(v, bandwidth)
    if not math.isfinite(t):
        return float("nan")
    ref = fixedb_reference(len(v), bandwidth, **kwargs)
    if len(ref) == 0:
        return float("nan")
    return float((1.0 + np.sum(ref >= abs(t))) / (1.0 + len(ref)))


# ---------------------------------------------------------------------------
# Method 4 - non-overlapping sampling
# ---------------------------------------------------------------------------


def nonoverlap_t(ic: np.ndarray, step: int) -> tuple[float, float, int]:
    """Plain t-statistic on IC observations sampled every ``step`` dates."""
    v = ic[np.isfinite(ic)]
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    sub = v[:: max(1, int(step))]
    n = len(sub)
    if n < 2:
        return float("nan"), float("nan"), n
    sd = float(sub.std(ddof=1))
    if sd <= 0:
        return float(sub.mean()), float("nan"), n
    t = float(sub.mean() / (sd / math.sqrt(n)))
    return float(sub.mean()), t, n


def p_nonoverlap(cell: Cell, step: int | None = None) -> float:
    """Two-sided p-value from a plain t-test on non-overlapping observations."""
    stride = step if step is not None else max(cell.w, cell.h)
    _, t, n = nonoverlap_t(cell.ic, stride)
    if not math.isfinite(t):
        return float("nan")
    return float(2.0 * stats.t.sf(abs(t), df=n - 1))


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def p_value(
    method: str,
    cell: Cell,
    rng: np.random.Generator,
    *,
    n_perm: int = 999,
    n_boot: int = 999,
    alpha: float = 0.05,
    **kwargs: Any,
) -> float:
    """Dispatch a method name to its p-value."""
    if method == "circshift":
        return p_circshift(cell, rng, n_perm=n_perm)
    if method == "blockboot":
        return p_blockboot(cell, rng, n_boot=n_boot)
    if method == "fixedb_h":
        return p_fixedb(cell, cell.h, alpha=alpha, **kwargs)
    if method == "fixedb_2h":
        return p_fixedb(cell, 2 * cell.h, alpha=alpha, **kwargs)
    if method == "nonoverlap":
        return p_nonoverlap(cell)
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


# ---------------------------------------------------------------------------
# Cell construction from panels
# ---------------------------------------------------------------------------


def make_cell(w: int, h: int, signal: np.ndarray, fwd: np.ndarray, n_obs: int) -> Cell:
    """Build a :class:`Cell` whose IC series has exactly ``n_obs`` values.

    The trailing ``n_obs`` IC observations are kept, mirroring a selection
    window that ends at the most recent date.
    """
    ic_full = rowwise_corr(signal, fwd)
    first_valid = w - 1
    last_valid = len(ic_full) - h
    n_valid = last_valid - first_valid
    if n_valid < n_obs:
        raise ValueError(f"need {n_obs} IC observations for w={w}, h={h}; only {n_valid} available")
    start = last_valid - n_obs
    sl = slice(start, last_valid)
    return Cell(w=w, h=h, ic=ic_full[sl], signal=signal[sl], fwd=fwd[sl])


def make_cell_from_panels(
    w: int, h: int, signal: np.ndarray, close: np.ndarray, n_obs: int
) -> Cell:
    """Build a :class:`Cell` from a signal panel and a close price panel."""
    return make_cell(w, h, signal, forward_return_panel(close, h), n_obs)


# ---------------------------------------------------------------------------
# Intervals for the mean
# ---------------------------------------------------------------------------


def mean_ci_blockboot(
    ic: np.ndarray, block_len: int, alpha: float = 0.05, n_boot: int = 999, seed: int = 0
) -> tuple[float, float, float]:
    """Point estimate and bootstrap interval for the mean.

    The interval is the symmetric percentile interval of the resampling
    deviation ``mean* - mean``, so it inverts the same recentred distribution
    the p-value uses.
    """
    v = ic[np.isfinite(ic)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = block_bootstrap_means(v, block_len, rng, n_boot=n_boot)
    if len(means) == 0:
        return float("nan"), float("nan"), float("nan")
    obs = float(v.mean())
    half = float(np.quantile(np.abs(means - obs), 1.0 - alpha))
    return obs, obs - half, obs + half


def mean_ci_fixedb(
    ic: np.ndarray, bandwidth: int, alpha: float = 0.05, **kwargs: Any
) -> tuple[float, float, float]:
    """Point estimate and fixed-b interval for the mean."""
    v = ic[np.isfinite(ic)]
    m, t = nw_mean_tstat(v, bandwidth)
    if not math.isfinite(m) or not math.isfinite(t) or t == 0:
        return float("nan"), float("nan"), float("nan")
    se = abs(m / t)
    cv = kv_critical(len(v), bandwidth, alpha=alpha, **kwargs)
    return float(m), float(m - cv * se), float(m + cv * se)


def mean_ci_nonoverlap(
    ic: np.ndarray, step: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Point estimate and t-interval from non-overlapping observations."""
    v = ic[np.isfinite(ic)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    sub = v[:: max(1, int(step))]
    n = len(sub)
    if n < 2:
        return float(v.mean()), float("nan"), float("nan")
    sd = float(sub.std(ddof=1))
    if sd <= 0:
        return float(v.mean()), float("nan"), float("nan")
    half = float(stats.t.ppf(1 - alpha / 2.0, df=n - 1) * sd / math.sqrt(n))
    return float(sub.mean()), float(sub.mean() - half), float(sub.mean() + half)


def mean_ci_circshift(
    cell: Cell, rng: np.random.Generator, n_perm: int = 999, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Point estimate and shift-null interval for the mean IC.

    The shifted means are standardised to the observed effective sample size
    and are distributed around zero under H0, so their ``1 - alpha`` absolute
    quantile is directly a half-width in mean-IC units.
    """
    allowed = cell.allowed_shifts()
    if allowed.size == 0:
        return float("nan"), float("nan"), float("nan")
    draws = rng.choice(allowed, size=n_perm, replace=True)
    uniq, inverse = np.unique(draws, return_inverse=True)
    means = mean_ic_by_shift(cell.zs, cell.vs, cell.zf, cell.vf, uniq)[inverse]
    means = means[np.isfinite(means)]
    if len(means) == 0:
        return float("nan"), float("nan"), float("nan")
    obs = cell.mean
    half = float(np.quantile(np.abs(means), 1.0 - alpha))
    return float(obs), float(obs - half), float(obs + half)


def mean_ci(
    method: str, cell: Cell, rng: np.random.Generator, alpha: float = 0.05, n_boot: int = 999
) -> tuple[float, float, float]:
    """Interval for the mean IC under a named method."""
    if method == "circshift":
        return mean_ci_circshift(cell, rng, alpha=alpha)
    if method == "blockboot":
        return mean_ci_blockboot(cell.ic, cell.w + cell.h, alpha=alpha, n_boot=n_boot)
    if method == "fixedb_h":
        return mean_ci_fixedb(cell.ic, cell.h, alpha=alpha)
    if method == "fixedb_2h":
        return mean_ci_fixedb(cell.ic, 2 * cell.h, alpha=alpha)
    if method == "nonoverlap":
        return mean_ci_nonoverlap(cell.ic, max(cell.w, cell.h), alpha=alpha)
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
