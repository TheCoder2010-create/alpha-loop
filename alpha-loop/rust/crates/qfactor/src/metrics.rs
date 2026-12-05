//! metrics.rs — IC, rank-IC, turnover, decay, valid-ratio, cross-correlation.

use std::collections::HashMap;

use crate::data::{Dataset, Panel, HORIZONS};

// ── small statistics helpers ───────────────────────────────────────────────

/// Pearson correlation of two equal-length finite-value slices.
/// Returns NaN if fewer than 2 valid paired observations.
pub fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let pairs: Vec<(f64, f64)> = xs
        .iter()
        .zip(ys.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(&x, &y)| (x, y))
        .collect();
    let n = pairs.len();
    if n < 2 {
        return f64::NAN;
    }
    let n_f = n as f64;
    let mean_x = pairs.iter().map(|(x, _)| x).sum::<f64>() / n_f;
    let mean_y = pairs.iter().map(|(_, y)| y).sum::<f64>() / n_f;
    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    for (x, y) in &pairs {
        let dx = x - mean_x;
        let dy = y - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    if var_x == 0.0 || var_y == 0.0 {
        return f64::NAN;
    }
    cov / (var_x.sqrt() * var_y.sqrt())
}

/// Rank a slice, assigning average ranks to ties.  NaN values are excluded
/// and their positions in the output are set to NaN.
pub fn rank(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();
    // Collect (value, original_index) for finite values.
    let mut indexed: Vec<(f64, usize)> = xs
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (v, i))
        .collect();
    indexed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut ranks = vec![f64::NAN; n];
    let m = indexed.len();
    let mut i = 0;
    while i < m {
        let val = indexed[i].0;
        // Find the run of equal values.
        let mut j = i + 1;
        while j < m && indexed[j].0 == val {
            j += 1;
        }
        // Average rank (1-based) for this tied group.
        let avg_rank = (i + 1 + j) as f64 / 2.0; // = (sum of 1-based ranks) / count
        for k in i..j {
            ranks[indexed[k].1] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Spearman rank correlation.
pub fn spearman(xs: &[f64], ys: &[f64]) -> f64 {
    let rx = rank(xs);
    let ry = rank(ys);
    pearson(&rx, &ry)
}

/// Mean and t-stat of a slice of possibly-NaN values.
pub fn mean_tstat(vals: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n < 2 {
        return (f64::NAN, f64::NAN);
    }
    let mean = finite.iter().sum::<f64>() / n as f64;
    let var = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    let tstat = if se == 0.0 { f64::NAN } else { mean / se };
    (mean, tstat)
}

// ── public metric types ────────────────────────────────────────────────────

#[derive(Debug, Clone, serde::Serialize)]
pub struct DecayStats {
    pub h1: f64,
    pub h5: f64,
    pub h10: f64,
    pub h20: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SliceMetrics {
    /// Mean IC (Pearson).
    pub ic_mean: f64,
    /// t-stat of IC across dates.
    pub ic_tstat: f64,
    /// Mean rank-IC (Spearman).
    pub rank_ic_mean: f64,
    /// t-stat of rank-IC across dates.
    pub rank_ic_tstat: f64,
    /// Average daily turnover.
    pub turnover_mean: f64,
    /// Mean IC at each forward-return horizon (h1 is the primary horizon).
    pub decay: DecayStats,
    /// Fraction of (date, asset) entries with a finite signal.
    pub valid_ratio: f64,
    /// Pearson correlation to each reference signal, keyed by filename stem.
    pub xcorr: HashMap<String, f64>,
    /// Number of dates in this slice.
    pub n_dates: usize,
}

// ── metric computation ─────────────────────────────────────────────────────

/// Compute all metrics for a contiguous slice of the dataset.
///
/// `date_indices` — which rows of `ds` to include.
/// `refs`         — reference signal panels for cross-correlation.
pub fn compute_metrics(
    ds: &Dataset,
    date_indices: &[usize],
    refs: &[(String, Panel)],
) -> SliceMetrics {
    if date_indices.is_empty() {
        return empty_metrics(refs);
    }

    // ── IC per date (horizon 0 = h1) ──────────────────────────────────────
    let mut ic_per_date: Vec<f64> = Vec::with_capacity(date_indices.len());
    let mut rank_ic_per_date: Vec<f64> = Vec::with_capacity(date_indices.len());

    // ── decay: IC per date per horizon ────────────────────────────────────
    let mut horizon_ics: [Vec<f64>; 4] = [vec![], vec![], vec![], vec![]];

    // ── turnover ──────────────────────────────────────────────────────────
    let mut turnover_per_step: Vec<f64> = Vec::new();
    let mut prev_ranks: Option<Vec<f64>> = None;

    // ── valid ratio ───────────────────────────────────────────────────────
    let mut total_entries = 0usize;
    let mut valid_entries = 0usize;

    for &di in date_indices {
        let sig = &ds.signal[di];
        total_entries += sig.len();
        valid_entries += sig.iter().filter(|v| v.is_finite()).count();

        // IC at each horizon
        for (hi, _) in HORIZONS.iter().enumerate() {
            let ret_h: Vec<f64> = ds.fwd_ret[di].iter().map(|r| r[hi]).collect();
            let ic_h = pearson(sig, &ret_h);
            horizon_ics[hi].push(ic_h);
        }

        // Primary IC (h1) for overall stats
        ic_per_date.push(horizon_ics[0].last().copied().unwrap_or(f64::NAN));

        // Rank-IC (h1)
        let ret_h1: Vec<f64> = ds.fwd_ret[di].iter().map(|r| r[0]).collect();
        rank_ic_per_date.push(spearman(sig, &ret_h1));

        // Turnover: compare rank quantile memberships between consecutive days
        let curr_ranks = rank(sig);
        if let Some(ref prev) = prev_ranks {
            let n_assets = curr_ranks.len() as f64;
            let changed = curr_ranks
                .iter()
                .zip(prev.iter())
                .filter(|(c, p)| {
                    // Both finite and in different tercile (top/mid/bottom)
                    if !c.is_finite() && !p.is_finite() {
                        return false;
                    }
                    if !c.is_finite() || !p.is_finite() {
                        return true; // appeared / disappeared
                    }
                    let tercile = |r: f64| (r / n_assets * 3.0).floor() as i32;
                    tercile(**c) != tercile(**p)
                })
                .count();
            if !curr_ranks.is_empty() {
                turnover_per_step.push(changed as f64 / n_assets);
            }
        }
        prev_ranks = Some(curr_ranks);
    }

    let (ic_mean, ic_tstat) = mean_tstat(&ic_per_date);
    let (rank_ic_mean, rank_ic_tstat) = mean_tstat(&rank_ic_per_date);
    let (turnover_mean, _) = mean_tstat(&turnover_per_step);

    let decay_means: Vec<f64> = horizon_ics.iter().map(|v| mean_tstat(v).0).collect();
    let decay = DecayStats {
        h1: decay_means[0],
        h5: decay_means[1],
        h10: decay_means[2],
        h20: decay_means[3],
    };

    let valid_ratio = if total_entries == 0 {
        f64::NAN
    } else {
        valid_entries as f64 / total_entries as f64
    };

    // ── cross-signal correlations ─────────────────────────────────────────
    let xcorr = compute_xcorr(ds, date_indices, refs);

    SliceMetrics {
        ic_mean,
        ic_tstat,
        rank_ic_mean,
        rank_ic_tstat,
        turnover_mean,
        decay,
        valid_ratio,
        xcorr,
        n_dates: date_indices.len(),
    }
}

fn compute_xcorr(
    ds: &Dataset,
    date_indices: &[usize],
    refs: &[(String, Panel)],
) -> HashMap<String, f64> {
    let mut result = HashMap::new();
    for (name, ref_panel) in refs {
        // Collect paired (signal, ref_signal) values across all (date, asset) pairs.
        let mut sig_vals: Vec<f64> = Vec::new();
        let mut ref_vals: Vec<f64> = Vec::new();
        for &di in date_indices {
            let date = &ds.dates[di];
            let ref_row = ref_panel.get(date.as_str());
            for (ai, asset) in ds.assets.iter().enumerate() {
                let s = ds.signal[di][ai];
                let r = ref_row
                    .and_then(|row| row.get(asset.as_str()))
                    .copied()
                    .unwrap_or(f64::NAN);
                sig_vals.push(s);
                ref_vals.push(r);
            }
        }
        result.insert(name.clone(), pearson(&sig_vals, &ref_vals));
    }
    result
}

fn empty_metrics(refs: &[(String, Panel)]) -> SliceMetrics {
    let xcorr = refs.iter().map(|(n, _)| (n.clone(), f64::NAN)).collect();
    SliceMetrics {
        ic_mean: f64::NAN,
        ic_tstat: f64::NAN,
        rank_ic_mean: f64::NAN,
        rank_ic_tstat: f64::NAN,
        turnover_mean: f64::NAN,
        decay: DecayStats { h1: f64::NAN, h5: f64::NAN, h10: f64::NAN, h20: f64::NAN },
        valid_ratio: f64::NAN,
        xcorr,
        n_dates: 0,
    }
}
