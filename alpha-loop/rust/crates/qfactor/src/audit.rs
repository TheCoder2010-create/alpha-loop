//! audit.rs — test-period access guard.
//!
//! When `--test-period` is NOT passed, any attempt to read test-period rows
//! causes the program to abort with a clear message.  When it IS passed,
//! every access is logged to stderr with a timestamp so the caller has an
//! audit trail.

use std::io::Write;

/// Guard for test-period data access.
#[derive(Debug, Clone)]
pub struct TestPeriodGuard {
    enabled: bool,
}

impl TestPeriodGuard {
    /// Create a guard.  `enabled = true` means the caller passed `--test-period`.
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    /// Call before accessing any test-period row.
    ///
    /// * If `enabled` — log to stderr and return `Ok(())`.
    /// * If not `enabled` — write a hard error to stderr and `std::process::exit(1)`.
    pub fn access(&self, context: &str) {
        if self.enabled {
            let ts = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.3f");
            let _ = writeln!(
                std::io::stderr(),
                "[AUDIT] {ts} test-period access: {context}"
            );
        } else {
            let _ = writeln!(
                std::io::stderr(),
                "[ERROR] Test-period data accessed without --test-period flag: {context}\n\
                 Pass --test-period to unlock holdout data."
            );
            std::process::exit(1);
        }
    }
}

/// Wraps the test-period date indices.  Every iteration must call `guard.access()`.
pub struct GuardedSlice<'a> {
    pub indices: &'a [usize],
    guard: &'a TestPeriodGuard,
    label: String,
}

impl<'a> GuardedSlice<'a> {
    pub fn new(indices: &'a [usize], guard: &'a TestPeriodGuard, label: &str) -> Self {
        Self { indices, guard, label: label.to_owned() }
    }

    /// Return the indices after recording access.
    pub fn unlock(&self) -> &[usize] {
        self.guard.access(&self.label);
        self.indices
    }
}
