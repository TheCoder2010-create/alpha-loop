//! splits.rs — purged walk-forward fold construction.
//!
//! Splits the date index into:
//!   - `selection`: the first `ceil((N-1)/N)` fraction of dates
//!   - `purge`:     a gap of `purge_days` calendar days after selection ends
//!   - `validation`: the remaining dates after the purge gap
//!
//! "Calendar days" here means: skip dates whose string is within
//! `purge_days` days of the last selection date, treating date strings as
//! ISO-8601 (YYYY-MM-DD).

use anyhow::{bail, Result};
use chrono::NaiveDate;

/// The two index slices (selection / validation) over a `Dataset::dates` vec.
#[derive(Debug, Clone)]
pub struct Splits {
    /// Indices into `Dataset::dates` belonging to the selection (in-sample) period.
    pub selection: Vec<usize>,
    /// Indices into `Dataset::dates` belonging to the validation (out-of-sample) period.
    pub validation: Vec<usize>,
}

/// Build purged walk-forward splits.
///
/// # Arguments
/// * `dates`      — sorted date strings from `Dataset::dates`
/// * `folds`      — total number of folds N; selection uses `(N-1)/N` of the data
/// * `purge_days` — calendar-day gap between end of selection and start of validation
pub fn build_splits(dates: &[String], folds: usize, purge_days: u32) -> Result<Splits> {
    if folds < 2 {
        bail!("--folds must be at least 2 (got {})", folds);
    }
    if dates.is_empty() {
        bail!("dataset has no dates");
    }

    let n = dates.len();
    // selection: first ceil((folds-1)/folds * n) dates
    let sel_count = ((n * (folds - 1)) + folds - 1) / folds; // ceiling division
    let sel_count = sel_count.min(n - 1).max(1);

    let selection: Vec<usize> = (0..sel_count).collect();

    // Parse the last selection date.
    let last_sel_date_str = &dates[sel_count - 1];
    let last_sel_date = NaiveDate::parse_from_str(last_sel_date_str, "%Y-%m-%d")
        .map_err(|e| anyhow::anyhow!("bad date '{}': {}", last_sel_date_str, e))?;

    // Validation: dates strictly after the purge window.
    let purge_end = last_sel_date + chrono::Duration::days(purge_days as i64);

    let validation: Vec<usize> = dates
        .iter()
        .enumerate()
        .skip(sel_count)
        .filter_map(|(i, d)| {
            let nd = NaiveDate::parse_from_str(d, "%Y-%m-%d").ok()?;
            if nd > purge_end { Some(i) } else { None }
        })
        .collect();

    if validation.is_empty() {
        bail!(
            "no validation dates remain after purge gap of {} days \
             from {} (selection ends at index {})",
            purge_days,
            last_sel_date_str,
            sel_count - 1,
        );
    }

    Ok(Splits { selection, validation })
}
