//! qfactor — quantitative factor evaluator.
//!
//! Usage:
//!   qfactor --signal signals.csv --prices prices.csv [OPTIONS]
//!
//! Outputs a JSON report to stdout.  Every access to test-period data is
//! logged to stderr; without `--test-period` the program aborts instead.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;

use qfactor::audit::{GuardedSlice, TestPeriodGuard};
use qfactor::data::{self, align, load_prices, load_signal};
use qfactor::metrics::compute_metrics;
use qfactor::report::Report;
use qfactor::splits::build_splits;

/// Quantitative factor evaluator.
#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Cli {
    /// Signal CSV (long format: date,asset,signal).
    #[arg(long, short = 's')]
    signal: PathBuf,

    /// Prices CSV (long format: date,asset,price).
    #[arg(long, short = 'p')]
    prices: PathBuf,

    /// Reference signal CSVs for cross-correlation (may be repeated).
    #[arg(long = "ref", short = 'r')]
    refs: Vec<PathBuf>,

    /// Number of walk-forward folds.  Selection = (folds-1)/folds of dates.
    #[arg(long, default_value = "5")]
    folds: usize,

    /// Calendar days to purge between selection end and validation start.
    #[arg(long, default_value = "21")]
    purge_days: u32,

    /// Enable access to the test (holdout) period and log every access.
    /// Without this flag, any test-period access aborts the program.
    #[arg(long)]
    test_period: bool,

    /// Pretty-print the JSON output.
    #[arg(long)]
    pretty: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // ── load data ──────────────────────────────────────────────────────────
    let signal_panel = load_signal(&cli.signal)?;
    let price_panel = load_prices(&cli.prices)?;

    let ds = align(&signal_panel, &price_panel)?;

    // ── load reference signals ─────────────────────────────────────────────
    let refs: Vec<(String, data::Panel)> = cli
        .refs
        .iter()
        .map(|p| {
            let stem = p
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let panel = load_signal(p)?;
            Ok((stem, panel))
        })
        .collect::<Result<_>>()?;

    // ── build splits ──────────────────────────────────────────────────────
    let splits = build_splits(&ds.dates, cli.folds, cli.purge_days)?;

    // ── compute metrics ───────────────────────────────────────────────────
    let selection_metrics = compute_metrics(&ds, &splits.selection, &refs);
    let validation_metrics = compute_metrics(&ds, &splits.validation, &refs);

    // ── optional test-period ──────────────────────────────────────────────
    // The "test period" is the last 1/folds slice of the data, completely
    // separate from the purged validation window.  Here we define it as the
    // last ceil(n / folds) rows that are NOT in validation — i.e., the user
    // explicitly re-carves for a held-out test when they pass --test-period.
    let guard = TestPeriodGuard::new(cli.test_period);

    let test_metrics = if cli.test_period {
        // Define test as the final 1/folds proportion of ALL dates.
        let n = ds.dates.len();
        let test_start = n - (n / cli.folds).max(1);
        let test_indices: Vec<usize> = (test_start..n).collect();
        let guarded = GuardedSlice::new(&test_indices, &guard, "full test period");
        let idx = guarded.unlock();
        Some(compute_metrics(&ds, idx, &refs))
    } else {
        None
    };

    // ── emit report ───────────────────────────────────────────────────────
    let report = Report {
        selection: selection_metrics,
        validation: validation_metrics,
        test: test_metrics,
    };

    let json = if cli.pretty {
        serde_json::to_string_pretty(&report)?
    } else {
        serde_json::to_string(&report)?
    };

    println!("{json}");
    Ok(())
}
