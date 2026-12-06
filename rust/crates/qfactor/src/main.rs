//! qfactor — quantitative factor evaluator.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;

use qfactor::audit::{GuardedSlice, TestPeriodGuard};
use qfactor::data::{self, align, load_prices, load_signal};
use qfactor::metrics::compute_metrics;
use qfactor::report::Report;
use qfactor::splits::{build_walk_forward, mean_std};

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

    /// Number of walk-forward folds (≥ 2).
    #[arg(long, default_value = "5")]
    folds: usize,

    /// Max forward-return horizon in trading days (sets minimum purge gap).
    #[arg(long, default_value = "20")]
    horizon_days: usize,

    /// Additional trading-day embargo on top of horizon_days.
    #[arg(long, default_value = "5")]
    embargo_days: usize,

    /// Enable access to the test (holdout) period and log every access.
    #[arg(long)]
    test_period: bool,

    /// Path for the append-only JSON-line audit log.
    #[arg(long)]
    audit_log: Option<PathBuf>,

    /// Pretty-print the JSON output.
    #[arg(long)]
    pretty: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let signal_panel = load_signal(&cli.signal)?;
    let price_panel = load_prices(&cli.prices)?;
    let ds = align(&signal_panel, &price_panel)?;

    let refs: Vec<(String, data::Panel)> = cli
        .refs
        .iter()
        .map(|p| {
            let stem = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let panel = load_signal(p)?;
            Ok((stem, panel))
        })
        .collect::<Result<_>>()?;

    let wf = build_walk_forward(&ds.dates, cli.folds, cli.horizon_days, cli.embargo_days)?;

    // Per-fold metrics → mean and std across folds.
    let mut fold_ic_means: Vec<f64> = Vec::new();
    let mut fold_rank_ic_means: Vec<f64> = Vec::new();

    for fold in &wf.folds {
        let m = compute_metrics(&ds, &fold.test, &refs);
        fold_ic_means.push(m.ic_mean);
        fold_rank_ic_means.push(m.rank_ic_mean);
    }

    // Build selection = union of all fold train sets; validation = union of test sets.
    let selection_indices: Vec<usize> = {
        let mut v: Vec<usize> = wf.folds.iter().flat_map(|f| f.train.iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let validation_indices: Vec<usize> = {
        let mut v: Vec<usize> = wf.folds.iter().flat_map(|f| f.test.iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    };

    let selection_metrics = compute_metrics(&ds, &selection_indices, &refs);
    let validation_metrics = compute_metrics(&ds, &validation_indices, &refs);

    let (ic_fold_mean, ic_fold_std) = mean_std(&fold_ic_means);
    let (rank_ic_fold_mean, rank_ic_fold_std) = mean_std(&fold_rank_ic_means);

    // Holdout.
    let guard = TestPeriodGuard::new(
        cli.test_period,
        cli.audit_log.clone(),
        Some(cli.signal.as_path()),
    );

    let test_metrics = if cli.test_period {
        let guarded = GuardedSlice::new(&wf.holdout, &guard, "holdout period");
        let idx = guarded.unlock();
        Some(compute_metrics(&ds, idx, &refs))
    } else {
        None
    };

    let report = Report {
        selection: selection_metrics,
        validation: validation_metrics,
        test: test_metrics,
        ic_fold_mean,
        ic_fold_std,
        rank_ic_fold_mean,
        rank_ic_fold_std,
        n_folds: wf.folds.len(),
    };

    let json = if cli.pretty {
        serde_json::to_string_pretty(&report)?
    } else {
        serde_json::to_string(&report)?
    };

    println!("{json}");
    Ok(())
}
