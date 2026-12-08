"""experiments/autocorr_methods.py
================================
Compatibility shim: the inference primitives now live in
``alphaloop.inference`` so that ``bench.truth`` can use them without depending
on the experiments tree.

Everything that was defined here is re-exported unchanged, so
``from experiments.autocorr_methods import Cell, p_value, ...`` keeps working.
The rationale for each method is in the module docstring of
:mod:`alphaloop.inference`.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from alphaloop.inference import (  # noqa: E402,F401
    METHODS,
    MIN_ASSETS,
    STD_EPS,
    Cell,
    _KV_CACHE,
    block_bootstrap_means,
    fixedb_reference,
    forward_return_panel,
    kv_critical,
    make_cell,
    make_cell_from_panels,
    mean_ci,
    mean_ci_blockboot,
    mean_ci_circshift,
    mean_ci_fixedb,
    mean_ci_nonoverlap,
    mean_ic_by_shift,
    mean_ic_by_shift_reference,
    nonoverlap_t,
    nw_mean_tstat,
    p_blockboot,
    p_circshift,
    p_fixedb,
    p_nonoverlap,
    p_value,
    rolling_mean_panel,
    rowwise_corr,
    unit_rows,
)

__all__ = [
    "METHODS", "MIN_ASSETS", "STD_EPS", "Cell",
    "block_bootstrap_means", "fixedb_reference", "forward_return_panel",
    "kv_critical", "make_cell", "make_cell_from_panels", "mean_ci",
    "mean_ci_blockboot", "mean_ci_circshift", "mean_ci_fixedb",
    "mean_ci_nonoverlap", "mean_ic_by_shift", "mean_ic_by_shift_reference",
    "nonoverlap_t", "nw_mean_tstat", "p_blockboot", "p_circshift",
    "p_fixedb", "p_nonoverlap", "p_value", "rolling_mean_panel",
    "rowwise_corr", "unit_rows",
]
