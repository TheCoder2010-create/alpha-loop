//! data.rs — CSV loading and alignment.
//!
//! Signal CSV format (long):
//!   date,asset,signal
//!   2020-01-02,AAPL,0.42
//!
//! Prices CSV format (long):
//!   date,asset,price
//!   2020-01-02,AAPL,300.0
//!
//! Both files must use ISO-8601 dates (YYYY-MM-DD).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

// ── raw row types ──────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct SignalRow {
    date: String,
    asset: String,
    signal: f64,
}

#[derive(Debug, Deserialize)]
struct PriceRow {
    date: String,
    asset: String,
    price: f64,
}

// ── public types ───────────────────────────────────────────────────────────

/// A panel: dates × assets → value.  Outer key is date string (YYYY-MM-DD).
pub type Panel = BTreeMap<String, HashMap<String, f64>>;

/// Aligned dataset ready for metric computation.
#[derive(Debug, Clone)]
pub struct Dataset {
    /// Sorted unique dates.
    pub dates: Vec<String>,
    /// Sorted unique assets.
    pub assets: Vec<String>,
    /// signal[d][a] — may be NaN for missing entries.
    pub signal: Vec<Vec<f64>>,
    /// fwd_ret[d][a][h] — forward return at horizon h (1/5/10/20).
    /// fwd_ret[d] is indexed the same as `assets`.
    /// Horizons: index 0=h1, 1=h5, 2=h10, 3=h20.
    pub fwd_ret: Vec<Vec<[f64; 4]>>,
}

pub const HORIZONS: [usize; 4] = [1, 5, 10, 20];

/// Load a signal panel from a CSV file.
pub fn load_signal<P: AsRef<Path>>(path: P) -> Result<Panel> {
    let path = path.as_ref();
    let mut panel: Panel = BTreeMap::new();
    let mut rdr = csv::Reader::from_path(path)
        .with_context(|| format!("opening signal file {}", path.display()))?;
    for result in rdr.deserialize() {
        let row: SignalRow =
            result.with_context(|| format!("parsing signal row in {}", path.display()))?;
        panel
            .entry(row.date)
            .or_default()
            .insert(row.asset, row.signal);
    }
    Ok(panel)
}

/// Load a price panel from a CSV file.
pub fn load_prices<P: AsRef<Path>>(path: P) -> Result<Panel> {
    let path = path.as_ref();
    let mut panel: Panel = BTreeMap::new();
    let mut rdr = csv::Reader::from_path(path)
        .with_context(|| format!("opening price file {}", path.display()))?;
    for result in rdr.deserialize() {
        let row: PriceRow =
            result.with_context(|| format!("parsing price row in {}", path.display()))?;
        panel
            .entry(row.date)
            .or_default()
            .insert(row.asset, row.price);
    }
    Ok(panel)
}

/// Align signal and prices into a [`Dataset`].
///
/// Forward returns are computed as `price[t+h] / price[t] - 1`.
/// If either endpoint is missing the entry is `f64::NAN`.
pub fn align(signal: &Panel, prices: &Panel) -> Result<Dataset> {
    // Collect all dates and assets that appear in the signal.
    let mut date_set: HashSet<&str> = HashSet::new();
    let mut asset_set: HashSet<&str> = HashSet::new();
    for (d, row) in signal {
        date_set.insert(d.as_str());
        for a in row.keys() {
            asset_set.insert(a.as_str());
        }
    }

    if date_set.is_empty() {
        bail!("signal file contains no rows");
    }

    let mut dates: Vec<String> = date_set.into_iter().map(str::to_owned).collect();
    dates.sort();
    let mut assets: Vec<String> = asset_set.into_iter().map(str::to_owned).collect();
    assets.sort();

    // Build price lookup: sorted list of all price dates for binary search.
    let price_dates: Vec<&str> = prices.keys().map(|s| s.as_str()).collect();

    let nd = dates.len();
    let na = assets.len();

    let mut sig_mat: Vec<Vec<f64>> = vec![vec![f64::NAN; na]; nd];
    let mut fwd_mat: Vec<Vec<[f64; 4]>> = vec![vec![[f64::NAN; 4]; na]; nd];

    for (di, date) in dates.iter().enumerate() {
        // signal values
        if let Some(row) = signal.get(date.as_str()) {
            for (ai, asset) in assets.iter().enumerate() {
                if let Some(&v) = row.get(asset.as_str()) {
                    sig_mat[di][ai] = v;
                }
            }
        }

        // forward returns at each horizon
        for (ai, asset) in assets.iter().enumerate() {
            // base price on date
            let p0 = prices
                .get(date.as_str())
                .and_then(|r| r.get(asset.as_str()))
                .copied();

            for (hi, &h) in HORIZONS.iter().enumerate() {
                let ph = price_at_offset(&price_dates, prices, date, h, asset);
                fwd_mat[di][ai][hi] = match (p0, ph) {
                    (Some(base), Some(fut)) if base != 0.0 => fut / base - 1.0,
                    _ => f64::NAN,
                };
            }
        }
    }

    Ok(Dataset {
        dates,
        assets,
        signal: sig_mat,
        fwd_ret: fwd_mat,
    })
}

/// Return the price of `asset` on the trading day that is exactly `offset`
/// positions after `base_date` in the sorted list of price dates.
fn price_at_offset(
    price_dates: &[&str],
    prices: &Panel,
    base_date: &str,
    offset: usize,
    asset: &str,
) -> Option<f64> {
    // Find position of base_date in price_dates (binary search).
    let pos = price_dates.partition_point(|&d| d < base_date);
    // Check it actually matches.
    if price_dates.get(pos) != Some(&base_date) {
        return None;
    }
    let target_pos = pos + offset;
    let target_date = price_dates.get(target_pos)?;
    prices
        .get(*target_date)
        .and_then(|r| r.get(asset))
        .copied()
}
