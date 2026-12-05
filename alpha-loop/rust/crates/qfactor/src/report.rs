//! report.rs — full evaluation report serialised to JSON.

use crate::metrics::SliceMetrics;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Report {
    pub selection: SliceMetrics,
    pub validation: SliceMetrics,
    /// Test-period metrics, present only when `--test-period` was passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test: Option<SliceMetrics>,
}
