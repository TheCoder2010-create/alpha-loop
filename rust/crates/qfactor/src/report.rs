//! report.rs — full evaluation report serialised to JSON.

use crate::metrics::SliceMetrics;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Report {
    pub selection: SliceMetrics,
    pub validation: SliceMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test: Option<SliceMetrics>,
    /// Mean IC across walk-forward folds.
    pub ic_fold_mean: f64,
    /// Std of IC across walk-forward folds.
    pub ic_fold_std: f64,
    /// Mean rank-IC across walk-forward folds.
    pub rank_ic_fold_mean: f64,
    /// Std of rank-IC across walk-forward folds.
    pub rank_ic_fold_std: f64,
    /// Number of folds that produced valid metrics.
    pub n_folds: usize,
}
