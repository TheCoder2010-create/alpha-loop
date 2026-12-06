//! splits.rs — purged walk-forward fold construction.
//!
//! # Design
//!
//! Given T sorted trading-day dates we build K folds.  Fold k uses:
//!
//!   train  : dates 0 .. split_k - 1
//!   purge  : trading-day gap = max(horizon_days, embargo_days) counted on the
//!            DATE INDEX (not calendar days) after the last train date.
//!   test   : the next fold-width block after the purge gap.
//!
//! For the final holdout the same rules apply, but it is kept disjoint from all
//! validation windows: it starts immediately after the last validation date plus
//! its own purge gap.
//!
//! The legacy `build_splits` function is kept for backwards compatibility but now
//! uses trading-day purge internally.

use anyhow::{bail, Result};

// ── public types ─────────────────────────────────────────────────────────────

/// One walk-forward fold: training indices and test indices over `Dataset::dates`.
#[derive(Debug, Clone)]
pub struct Fold {
    pub train: Vec<usize>,
    pub test: Vec<usize>,
}

/// The full set of walk-forward folds plus a held-out final period.
#[derive(Debug, Clone)]
pub struct WalkForward {
    pub folds: Vec<Fold>,
    /// Held-out final period (disjoint from all fold test windows).
    pub holdout: Vec<usize>,
}

/// Legacy two-way split kept for backward-compat with existing tests.
#[derive(Debug, Clone)]
pub struct Splits {
    pub selection: Vec<usize>,
    pub validation: Vec<usize>,
}

// ── core logic ────────────────────────────────────────────────────────────────

/// Build real purged walk-forward folds.
///
/// # Arguments
/// * `dates`         — sorted trading-day date strings from `Dataset::dates`
/// * `n_folds`       — number of train/test folds (≥ 2)
/// * `horizon_days`  — max forward-return horizon IN TRADING DAYS used in
///                     metric computation; this is the minimum purge gap.
/// * `embargo_days`  — additional trading-day buffer added on top of `horizon_days`.
///
/// The total purge gap in trading days is `horizon_days + embargo_days`.
///
/// Returns `WalkForward` whose `holdout` is the final fold-width block,
/// disjoint from and after the last fold's test window (plus purge).
pub fn build_walk_forward(
    dates: &[String],
    n_folds: usize,
    horizon_days: usize,
    embargo_days: usize,
) -> Result<WalkForward> {
    if n_folds < 2 {
        bail!("n_folds must be at least 2 (got {})", n_folds);
    }
    let n = dates.len();
    if n == 0 {
        bail!("dataset has no dates");
    }

    let purge_gap = horizon_days + embargo_days; // in trading days

    // We reserve the last fold-width block as the holdout.
    // Available for folds: all dates before the holdout.
    let fold_width = (n / (n_folds + 1)).max(1); // +1 because holdout takes one slot
    let holdout_start = n.saturating_sub(fold_width);

    if holdout_start == 0 {
        bail!(
            "dataset too short ({} dates) to build {} folds plus holdout",
            n,
            n_folds
        );
    }

    // Available region for folds: 0 .. holdout_start
    let avail = holdout_start;

    let mut folds: Vec<Fold> = Vec::with_capacity(n_folds);

    for k in 0..n_folds {
        // Expanding-window train: 0 .. train_end
        // The initial training window is fold_width, then grows by fold_width each fold.
        let test_end = ((k + 1) * fold_width).min(avail);
        let test_start_raw = test_end.saturating_sub(fold_width);

        // Purge: test cannot start until train_end + purge_gap + 1
        let train_end_raw = test_start_raw; // last train idx is test_start_raw - 1
        if train_end_raw == 0 {
            continue; // not enough data for a train window
        }
        let test_start = (train_end_raw + purge_gap).min(test_end);
        if test_start >= test_end {
            continue; // purge consumed the entire test window
        }

        let train: Vec<usize> = (0..train_end_raw).collect();
        let test: Vec<usize> = (test_start..test_end).collect();

        if train.is_empty() || test.is_empty() {
            continue;
        }
        folds.push(Fold { train, test });
    }

    if folds.is_empty() {
        bail!(
            "no valid folds produced (dataset too short or purge_gap={} too large)",
            purge_gap
        );
    }

    // Holdout: apply purge from the last fold's test end.
    let last_test_end = folds.last().map(|f| *f.test.last().unwrap_or(&0) + 1).unwrap_or(avail);
    let holdout_actual_start = (last_test_end + purge_gap).min(n);
    let holdout: Vec<usize> = (holdout_actual_start..n).collect();

    if holdout.is_empty() {
        bail!(
            "no holdout dates remain after purge gap of {} trading days \
             (last fold test ends at index {})",
            purge_gap,
            last_test_end.saturating_sub(1),
        );
    }

    Ok(WalkForward { folds, holdout })
}

// ── legacy helper (kept for existing tests) ───────────────────────────────────

/// Build a simple two-way selection/validation split with a trading-day purge.
///
/// `purge_days` is now interpreted as TRADING days on the date index (not
/// calendar days), matching the semantics of `build_walk_forward`.
///
/// Existing tests that pass `purge_days=0` or small values continue to work
/// because the semantics are the same when dates are calendar-day sequences.
pub fn build_splits(dates: &[String], folds: usize, purge_days: u32) -> Result<Splits> {
    if folds < 2 {
        bail!("--folds must be at least 2 (got {})", folds);
    }
    if dates.is_empty() {
        bail!("dataset has no dates");
    }

    let n = dates.len();
    let sel_count = ((n * (folds - 1)) + folds - 1) / folds;
    let sel_count = sel_count.min(n - 1).max(1);

    let selection: Vec<usize> = (0..sel_count).collect();

    // Purge: skip `purge_days` indices after the last selection index.
    let val_start = sel_count + purge_days as usize;
    if val_start >= n {
        bail!(
            "no validation dates remain after purge gap of {} trading days \
             from index {} (n={})",
            purge_days,
            sel_count - 1,
            n,
        );
    }

    let validation: Vec<usize> = (val_start..n).collect();

    Ok(Splits { selection, validation })
}

// ── fold statistics ────────────────────────────────────────────────────────────

/// Mean and standard deviation of a slice of f64 values.
/// Returns (NaN, NaN) if fewer than 2 elements.
pub fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len();
    if n < 2 {
        return (f64::NAN, f64::NAN);
    }
    let mean = vals.iter().sum::<f64>() / n as f64;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    (mean, var.sqrt())
}
