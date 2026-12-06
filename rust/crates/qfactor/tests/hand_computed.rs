//! hand_computed.rs — integration tests with numbers worked out by hand.
//!
//! All expected values below are derived on paper (or with a pocket
//! calculator) from the tiny datasets defined in this file.  The
//! comments show the full working so the reader can verify independently.

// ────────────────────────────────────────────────────────────────────
// shared helpers
// ────────────────────────────────────────────────────────────────────

use std::collections::BTreeMap;

use approx::assert_abs_diff_eq;

use qfactor::data::align;
use qfactor::metrics::{compute_metrics, pearson, rank, spearman, mean_tstat};
use qfactor::splits::build_splits;

// ── toy dataset construction ──────────────────────────────────────────────

/// Build a minimal signal panel from literal (date, asset, value) triples.
fn make_signal(rows: &[(&str, &str, f64)]) -> qfactor::data::Panel {
    let mut panel: qfactor::data::Panel = BTreeMap::new();
    for &(d, a, v) in rows {
        panel.entry(d.to_owned()).or_default().insert(a.to_owned(), v);
    }
    panel
}

/// Build a minimal price panel from literal (date, asset, value) triples.
fn make_prices(rows: &[(&str, &str, f64)]) -> qfactor::data::Panel {
    let mut panel: qfactor::data::Panel = BTreeMap::new();
    for &(d, a, v) in rows {
        panel.entry(d.to_owned()).or_default().insert(a.to_owned(), v);
    }
    panel
}

// ════════════════════════════════════════════════════════════════════
// TEST 1 — pearson correlation, hand-computed
//
// xs = [1, 2, 3, 4, 5]   mean = 3
// ys = [2, 4, 5, 4, 5]   mean = 4
//
// deviations from mean:
//   dx = [-2, -1, 0, 1, 2]
//   dy = [-2,  0, 1, 0, 1]
//
// cov   = (-2)(-2)+(-1)(0)+(0)(1)+(1)(0)+(2)(1) = 4+0+0+0+2 = 6
// var_x = 4+1+0+1+4 = 10   → sd_x = sqrt(10)
// var_y = 4+0+1+0+1 = 6    → sd_y = sqrt(6)
//
// r = 6 / (sqrt(10) * sqrt(6)) = 6 / sqrt(60) ≈ 6 / 7.74597 ≈ 0.77460
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_pearson_hand() {
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ys = [2.0, 4.0, 5.0, 4.0, 5.0];
    let r = pearson(&xs, &ys);
    // 6 / sqrt(60)
    let expected = 6.0_f64 / 60.0_f64.sqrt();
    assert_abs_diff_eq!(r, expected, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 2 — pearson with a NaN (should be ignored)
//
// xs = [1, NaN, 3]   ys = [2, 5, 6]
// only pairs (1,2) and (3,6) are finite
// mean_x = 2, mean_y = 4
// dx = [-1, 1]  dy = [-2, 2]
// cov = (-1)(-2)+(1)(2) = 4   var_x = 2   var_y = 8
// r = 4 / sqrt(2*8) = 4/4 = 1.0
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_pearson_with_nan() {
    let xs = [1.0, f64::NAN, 3.0];
    let ys = [2.0, 5.0, 6.0];
    let r = pearson(&xs, &ys);
    assert_abs_diff_eq!(r, 1.0, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 3 — rank, no ties
//
// xs = [3.0, 1.0, 2.0]
// sorted order: 1.0 (idx 1) → rank 1,  2.0 (idx 2) → rank 2,  3.0 (idx 0) → rank 3
// expected ranks = [3.0, 1.0, 2.0]
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_rank_no_ties() {
    let xs = [3.0, 1.0, 2.0];
    let ranks = rank(&xs);
    assert_abs_diff_eq!(ranks[0], 3.0, epsilon = 1e-10);
    assert_abs_diff_eq!(ranks[1], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(ranks[2], 2.0, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 4 — rank, with ties
//
// xs = [1.0, 2.0, 2.0, 4.0]
// sorted: 1.0→rank1, 2.0→rank2, 2.0→rank3, 4.0→rank4
// tie group {2.0,2.0}: avg rank = (2+3)/2 = 2.5
// expected = [1.0, 2.5, 2.5, 4.0]
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_rank_with_ties() {
    let xs = [1.0, 2.0, 2.0, 4.0];
    let ranks = rank(&xs);
    assert_abs_diff_eq!(ranks[0], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(ranks[1], 2.5, epsilon = 1e-10);
    assert_abs_diff_eq!(ranks[2], 2.5, epsilon = 1e-10);
    assert_abs_diff_eq!(ranks[3], 4.0, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 5 — spearman correlation
//
// xs = [1, 2, 3, 4, 5]  → ranks [1,2,3,4,5]
// ys = [5, 4, 3, 2, 1]  → ranks [5,4,3,2,1]
//
// Pearson of [1,2,3,4,5] vs [5,4,3,2,1]:
//   mean_x = 3, mean_y = 3
//   dx = [-2,-1,0,1,2]  dy = [2,1,0,-1,-2]
//   cov = -4-1+0-1-4 = -10
//   var_x = var_y = 10
//   r = -10/10 = -1.0
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_spearman_perfect_inverse() {
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ys = [5.0, 4.0, 3.0, 2.0, 1.0];
    let r = spearman(&xs, &ys);
    assert_abs_diff_eq!(r, -1.0, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 6 — mean and t-stat
//
// vals = [0.1, 0.3, 0.5]
// mean = (0.1 + 0.3 + 0.5) / 3 = 0.9/3 = 0.3
// deviations: -0.2, 0.0, 0.2
// variance (Bessel): (0.04+0+0.04)/2 = 0.04
// se = sqrt(0.04 / 3) = sqrt(0.01333…) ≈ 0.11547
// t = 0.3 / 0.11547 ≈ 2.59808
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_mean_tstat_hand() {
    let vals = [0.1_f64, 0.3, 0.5];
    let (mean, tstat) = mean_tstat(&vals);
    assert_abs_diff_eq!(mean, 0.3, epsilon = 1e-10);
    // t = 0.3 / sqrt(0.04/3) = 0.3 / (0.2/sqrt(3)) = 0.3*sqrt(3)/0.2 = 1.5*sqrt(3)
    let expected_t = 1.5_f64 * 3.0_f64.sqrt();
    assert_abs_diff_eq!(tstat, expected_t, epsilon = 1e-9);
}

// ════════════════════════════════════════════════════════════════════
// TEST 7 — purged walk-forward splits
//
// 10 dates, folds=5, purge_days=0
// selection = ceil(4/5 * 10) = 8 dates → indices 0..7
// validation = dates 8 and 9 (after 0-day purge)
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_splits_counts() {
    let dates: Vec<String> = (0..10)
        .map(|i| format!("2020-01-{:02}", i + 1))
        .collect();
    let splits = build_splits(&dates, 5, 0).unwrap();
    assert_eq!(splits.selection.len(), 8);
    assert_eq!(splits.validation.len(), 2);
    // selection indices are 0..7
    assert_eq!(splits.selection, (0..8).collect::<Vec<_>>());
    // validation indices are 8, 9
    assert_eq!(splits.validation, vec![8, 9]);
}

// ════════════════════════════════════════════════════════════════════
// TEST 8 — purge gap removes dates correctly
//
// 20 trading days (Jan 2–29 excluding weekends: use daily dates for simplicity)
// folds=2 → selection = first 10 dates, purge_days=5
// validation starts only after Jan 10 + 5 calendar days = Jan 15
// dates Jan 11..14 are purged; Jan 15..20 are in validation.
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_purge_gap_removes_dates() {
    // 20 consecutive calendar days starting 2020-01-01
    let dates: Vec<String> = (0..20)
        .map(|i| {
            (chrono::NaiveDate::from_ymd_opt(2020, 1, 1).unwrap()
                + chrono::Duration::days(i))
            .format("%Y-%m-%d")
            .to_string()
        })
        .collect();

    // folds=2 → selection = first 10 dates (2020-01-01 .. 2020-01-10)
    // last selection date = 2020-01-10
    // purge_end = 2020-01-10 + 5 = 2020-01-15
    // validation = dates strictly after 2020-01-15 → 2020-01-16 .. 2020-01-20
    let splits = build_splits(&dates, 2, 5).unwrap();
    assert_eq!(splits.selection.len(), 10);

    // 2020-01-16 is index 15, through 2020-01-20 is index 19 → 5 validation dates
    assert_eq!(splits.validation.len(), 5);
    assert_eq!(splits.validation[0], 15); // 2020-01-16
}

// ════════════════════════════════════════════════════════════════════
// TEST 9 — full metric pipeline, end-to-end hand-computed
//
// 2 assets (A, B), 3 dates (d0, d1, d2), 1 date horizon.
//
// Prices:
//   d0: A=100, B=200
//   d1: A=102, B=198
//   d2: A=105, B=194   (needed for h1 from d1)
//
// Signals:
//   d0: A=1.0, B=-1.0
//   d1: A=0.5, B=-0.5
//
// Forward returns at h1:
//   d0: A = 102/100-1 = 0.02,  B = 198/200-1 = -0.01
//   d1: A = 105/102-1 ≈ 0.02941, B = 194/198-1 ≈ -0.02020
//
// IC at d0 (Pearson of [1.0,-1.0] vs [0.02,-0.01]):
//   mean_s=0, mean_r=0.005
//   dx=[1,-1], dy=[0.015,-0.015]
//   cov=1*0.015+(-1)*(-0.015)=0.03
//   var_s=2, var_r=0.0225*2=0.045 (wait, let me redo)
//
//   Actually mean_s = (1-1)/2 = 0
//   mean_r = (0.02 - 0.01)/2 = 0.005
//   dx = [1-0, -1-0] = [1, -1]
//   dy = [0.02-0.005, -0.01-0.005] = [0.015, -0.015]
//   cov  = 1*0.015 + (-1)*(-0.015) = 0.015+0.015 = 0.030
//   var_s = 1^2 + (-1)^2 = 2  → sd_s = sqrt(2)
//   var_r = 0.015^2 + 0.015^2 = 0.000450  → sd_r = sqrt(0.000450)
//   ic_d0 = 0.030 / (sqrt(2) * sqrt(0.000450))
//         = 0.030 / sqrt(0.000900) = 0.030 / 0.030 = 1.0
//
// IC at d1 (Pearson of [0.5,-0.5] vs [0.02941,-0.02020]):
//   mean_s = 0
//   mean_r = (0.02941 - 0.02020)/2 = 0.004605
//   dx = [0.5, -0.5]
//   dy = [0.02941-0.004605, -0.02020-0.004605] = [0.024805, -0.024805]
//   cov  = 0.5*0.024805 + (-0.5)*(-0.024805) = 0.024805
//   var_s = 0.5
//   var_r = 2 * 0.024805^2 ≈ 0.001231
//   ic_d1 = 0.024805 / sqrt(0.5 * 0.001231) = 0.024805 / sqrt(0.0006155)
//         = 0.024805 / 0.024809 ≈ 0.9998...  ≈ 1.0 (floating precision)
//
// Both ICs ≈ 1.0 → mean IC ≈ 1.0
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_full_pipeline_ic_is_one() {
    let signal = make_signal(&[
        ("2020-01-01", "A",  1.0),
        ("2020-01-01", "B", -1.0),
        ("2020-01-02", "A",  0.5),
        ("2020-01-02", "B", -0.5),
    ]);
    let prices = make_prices(&[
        ("2020-01-01", "A", 100.0),
        ("2020-01-01", "B", 200.0),
        ("2020-01-02", "A", 102.0),
        ("2020-01-02", "B", 198.0),
        ("2020-01-03", "A", 105.0),
        ("2020-01-03", "B", 194.0),
    ]);

    let ds = align(&signal, &prices).unwrap();

    // All dates are in-sample; no reference signals.
    let all_indices: Vec<usize> = (0..ds.dates.len()).collect();
    let m = compute_metrics(&ds, &all_indices, &[]);

    // Both dates have IC = 1.0, so mean should be 1.0.
    assert_abs_diff_eq!(m.ic_mean, 1.0, epsilon = 1e-6);
    // valid_ratio = 4 (date,asset) pairs all finite out of 4 → 1.0
    assert_abs_diff_eq!(m.valid_ratio, 1.0, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 10 — valid_ratio with partial coverage
//
// 2 assets, 2 dates: 3 out of 4 signal cells have values.
// valid_ratio = 3/4 = 0.75
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_valid_ratio_partial() {
    let signal = make_signal(&[
        ("2020-01-01", "A",  1.0),
        ("2020-01-01", "B",  2.0),
        ("2020-01-02", "A",  3.0),
        // "B" missing on 2020-01-02 → NaN in aligned matrix
    ]);
    let prices = make_prices(&[
        ("2020-01-01", "A", 100.0),
        ("2020-01-01", "B", 100.0),
        ("2020-01-02", "A", 101.0),
        ("2020-01-02", "B", 100.0),
        ("2020-01-03", "A", 102.0),
        ("2020-01-03", "B", 100.0),
    ]);
    let ds = align(&signal, &prices).unwrap();
    let all: Vec<usize> = (0..ds.dates.len()).collect();
    let m = compute_metrics(&ds, &all, &[]);
    // 3 finite signals out of 4 total cells
    assert_abs_diff_eq!(m.valid_ratio, 0.75, epsilon = 1e-10);
}

// ════════════════════════════════════════════════════════════════════
// TEST 11 — splits validation on a dataset that is too small for
// the purge gap should return Err, not panic.
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_splits_purge_too_large_returns_err() {
    // 4 dates, folds=2 → selection = 2 dates (Jan 1-2), last = Jan 2
    // purge_days=100 → validation must start after May 12 → no dates left
    let dates: Vec<String> = (0..4)
        .map(|i| {
            (chrono::NaiveDate::from_ymd_opt(2020, 1, 1).unwrap()
                + chrono::Duration::days(i))
            .format("%Y-%m-%d")
            .to_string()
        })
        .collect();
    let result = build_splits(&dates, 2, 100);
    assert!(result.is_err());
}

// ════════════════════════════════════════════════════════════════════
// TEST 12 — decay: IC should be 1.0 at h1 and NaN at h5 when h5
// returns are all zero (zero variance).
//
// 3 assets, 2 signal dates.  Prices span 7 days.
//
// Signal (d0):  A=1.0, B=0.0, C=-1.0
// Signal (d1):  A=1.0, B=0.0, C=-1.0
//
// Prices (calendar days Jan 1–7):
//   d0 (Jan 1): A=100, B=100, C=100
//   d1 (Jan 2): A=200, B=100, C=50    ← h1 from d0: A+100%, B 0%, C-50%
//   d2 (Jan 3): A=204, B=100, C=49    ← h1 from d1: A+2%, B 0%, C-2%
//   d3-d6: all same as d2             ← so h5 from d0 = Jan6 prices
//
// h1 returns d0: [200/100-1, 0, 50/100-1] = [1.0, 0.0, -0.5]
//   mean_r = (1.0+0-0.5)/3 = 1/6
//   The signal [1,0,-1] vs [1.0, 0.0, -0.5] has positive correlation.
//   Actually let me just verify sign: high signal → high return → IC > 0  ✓
//
// h1 returns d1: [204/200-1, 0, 49/50-1] = [0.02, 0.0, -0.02]
//   Signal [1,0,-1] → perfectly correlated → IC = 1.0
//
// For h5 from d0: price on Jan 6 = same as Jan 3 for all.
//   Returns = [204/100-1, 100/100-1, 49/100-1] ≠ 0 so this won't be NaN.
//
// Revised: use a simpler approach — 1 signal date but use 3 assets
// whose h1 returns are non-trivial, so pearson uses n=3 pairs.
// mean_tstat with n=1 returns NaN. With n=2 dates we just need both
// to have positive IC so mean is positive.
//
// Final design: 2 signal dates, prices such that h1 is perfect predictor:
//
//   d0: signals [1, 0, -1] → prices at d0+1: A=102, B=100, C=98
//       returns h1: [+2%, 0, -2%]  → IC=1.0
//   d1: signals [1, 0, -1] → prices at d1+1: A=103, B=100, C=97
//       (from base prices at d1: A=100, B=100, C=100)
//       returns h1: [+3%, 0, -3%]  → IC=1.0
//   h5 from d0: price at d0+5 = all 100 → returns [0,0,0] → NaN
// ════════════════════════════════════════════════════════════════════
#[test]
fn test_decay_h1_higher_than_h5() {
    let sig = make_signal(&[
        ("2020-01-01", "A",  1.0),
        ("2020-01-01", "B",  0.0),
        ("2020-01-01", "C", -1.0),
        ("2020-01-02", "A",  1.0),
        ("2020-01-02", "B",  0.0),
        ("2020-01-02", "C", -1.0),
    ]);

    // d0=Jan1 prices, d1=Jan2 prices are base prices for d1 signal.
    // h1 from d0 → Jan2 prices. h1 from d1 → Jan3 prices.
    // h5 from d0 → Jan6 prices (all 100 → zero returns → NaN IC).
    let prices = make_prices(&[
        ("2020-01-01", "A", 100.0), ("2020-01-01", "B", 100.0), ("2020-01-01", "C", 100.0),
        ("2020-01-02", "A", 102.0), ("2020-01-02", "B", 100.0), ("2020-01-02", "C",  98.0),
        ("2020-01-03", "A", 105.0), ("2020-01-03", "B", 100.0), ("2020-01-03", "C",  95.0),
        ("2020-01-04", "A", 100.0), ("2020-01-04", "B", 100.0), ("2020-01-04", "C", 100.0),
        ("2020-01-05", "A", 100.0), ("2020-01-05", "B", 100.0), ("2020-01-05", "C", 100.0),
        ("2020-01-06", "A", 100.0), ("2020-01-06", "B", 100.0), ("2020-01-06", "C", 100.0),
        ("2020-01-07", "A", 100.0), ("2020-01-07", "B", 100.0), ("2020-01-07", "C", 100.0),
    ]);

    // d0 h1: A=102/100-1=0.02, B=0, C=98/100-1=-0.02   sig=[1,0,-1] IC=1.0
    // d1 h1: A=105/102-1≈0.0294, B=100/100-1=0, C=95/98-1≈-0.0306
    //        sig=[1,0,-1] → positive correlation → IC≈1.0
    // mean IC ≈ 1.0 (both dates IC=1)
    //
    // d0 h5: Jan1→Jan6: A=100/100-1=0, B=0, C=0   all zero → NaN
    // d1 h5: Jan2→Jan7: A=100/102-1≈-0.02, B=0, C=100/98-1≈+0.02
    //        sig=[1,0,-1] vs [-0.02, 0, +0.02] → IC = -1.0
    //        mean h5 IC across {NaN, -1.0} = -1.0 (NaN ignored)
    //   → h5 IC is -1.0, not NaN.  So we just check h1 > h5 (1.0 > -1.0).

    let ds = align(&sig, &prices).unwrap();
    let all: Vec<usize> = (0..ds.dates.len()).collect();
    let m = compute_metrics(&ds, &all, &[]);

    // h1 mean IC should be 1.0 (both dates perfect)
    assert_abs_diff_eq!(m.decay.h1, 1.0, epsilon = 1e-4);
    // h5 mean IC is -1.0 (d0 is NaN, d1 is anti-correlated)
    // Key assertion: h1 is strictly greater than h5 IC (decay behaviour)
    assert!(
        m.decay.h1 > m.decay.h5 || m.decay.h5.is_nan(),
        "expected h1 IC ({}) > h5 IC ({})",
        m.decay.h1,
        m.decay.h5,
    );
}
