# Diagnosis 5 - validated-grid size, seed diagnosis, sizing, circular-shift power

Read-only audit of the benchmark's inference gate and planted-signal detectability. No evaluator or benchmark code was changed; this document and its JSON are the only outputs. Design seeds [1, 2, 3, 4, 5] only; seeds 100-199 remain reserved and were not drawn.

Two words are used precisely. *Size* is the false-positive rate on a null market, where nothing is planted. *Power* is the rejection rate when a cross-sectional IC is planted. `w` is the inference width, i.e. the stride `nonoverlap` subsamples (`step = max(w, h)`); it is not a smoothing window applied to the factors. Measured check: at fixed `h` the per-factor mean IC is identical at `w = 1, 5, 20` (maximum absolute difference 0.0e+00 and 0.0e+00), so section 1 measures stride sensitivity of one IC series, not re-smoothed signals.

## Corrections to the `w = 5` figures

| quantity | value | reading |
|---|---|---|
| `w = 5, h = 1`, pooled over 5 seeds | 112/1250 = 9.0% | the pooled null false-positive rate (8.96%, rounded) |
| seed 3 alone, `w = 5, h = 1` | 95/250 = 38.0% | one of five market draws, not the pooled rate |
| `w = 5, h = 5`, pooled | 43/1250 = 3.4% | horizon-5 companion cell |

The earlier pooled figure of 38.0% was seed 3 alone; 9.0% is the pooled rate. `experiments/results/diagnosis4.md` has been re-rendered so its stride table and its shipping recommendation quote 9.0% pooled and 38.0% seed 3. The 9.0% entries in `test_b_methods.md` are power at a fixed `(w, h)`, not null false positives, and are unaffected.

## 1. Null false positives on the validated grid

250 generic-library factors per seed on the null market, scored with `nonoverlap`, 1250 factors per cell over the five seeds.

Table 1a - per-seed rejection rate (rejections / factors):

| seed | w=5, h=1 | w=5, h=5 | w=10, h=1 | w=10, h=5 | w=20, h=1 | w=20, h=5 |
|---|---|---|---|---|---|---|
| 1 | 0.4% (1/250) | 4.0% (10/250) | 4.8% (12/250) | 8.4% (21/250) | 5.6% (14/250) | 26.4% (66/250) |
| 2 | 3.2% (8/250) | 5.2% (13/250) | 2.4% (6/250) | 6.0% (15/250) | 7.6% (19/250) | 6.4% (16/250) |
| 3 | 38.0% (95/250) | 6.0% (15/250) | 2.4% (6/250) | 3.2% (8/250) | 2.8% (7/250) | 0.4% (1/250) |
| 4 | 0.4% (1/250) | 2.0% (5/250) | 0.8% (2/250) | 0.0% (0/250) | 2.0% (5/250) | 4.0% (10/250) |
| 5 | 2.8% (7/250) | 0.0% (0/250) | 3.6% (9/250) | 0.0% (0/250) | 14.0% (35/250) | 4.0% (10/250) |

Table 1b - pooled rate with the exact binomial interval and a seed-clustered percentile bootstrap (4000 resamples of the five seeds):

| cell | rejections | FP, Clopper-Pearson | FP, seed-clustered | per-seed range |
|---|---|---|---|---|
| 5-1 | 112/1250 | 8.96% [7.43%, 10.68%] | [0.9%, 23.5%] | 0.4%-38.0% |
| 5-5 | 43/1250 | 3.44% [2.50%, 4.61%] | [1.4%, 5.3%] | 0.0%-6.0% |
| 10-1 | 35/1250 | 2.80% [1.96%, 3.87%] | [1.7%, 4.0%] | 0.8%-4.8% |
| 10-5 | 44/1250 | 3.52% [2.57%, 4.70%] | [0.6%, 6.4%] | 0.0%-8.4% |
| 20-1 | 80/1250 | 6.40% [5.11%, 7.90%] | [3.0%, 10.5%] | 2.0%-14.0% |
| 20-5 | 103/1250 | 8.24% [6.78%, 9.90%] | [2.3%, 17.4%] | 0.4%-26.4% |

**Verdict:** the validated grid does not pass the pre-written size band 3.5%-6.5% at every cell - only 2 of 6 cells are inside it by point estimate (10-5, 20-1), the others miss in both directions (`5-5` 3.4% and `10-1` 2.8% conservative; `5-1` 9.0% and `20-5` 8.2% inflated). At `w = 5, h = 1` the pooled exact interval [7.43%, 10.68%] excludes 5%, so the inflation is not a 1250-draw sampling artifact; but the factors are not independent draws, the seed-clustered interval [0.9%, 23.5%] spans the whole band, and seed 3 alone supplies 84.8% of the rejections. An interval that spans the band is not a pass.

## 2. Diagnosis: where the `w = 5` excess comes from

Table 2 - per-seed diagnostics. `mean |corr|` is the average absolute correlation between the factor panels on the 122-date window; `eff. k` is 1 / mean(r^2); `clusters` groups factors at `|r| >= 0.9`; `largest` is the biggest group; `hit` counts groups with at least one `5-1` rejection; `rej/max` is rejections inside the largest group; `mkt acf1` and `IC acf1` are lag-1 autocorrelations of the equal-weight market return and of the per-factor IC series.

| seed | mean \|corr\| | eff. k | clusters | largest | hit | rej 5-1 | rej/max | FP 5-1 | FP 1-1 | mkt acf1 | IC acf1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 30.4% | 5.1 | 50 | 94 | 1 | 1 | 0 | 0.4% | 0.8% | -0.054 | +0.046 |
| 2 | 33.8% | 4.7 | 55 | 101 | 5 | 8 | 0 | 3.2% | 3.2% | -0.097 | -0.028 |
| 3 | 33.5% | 4.6 | 55 | 110 | 15 | 95 | 67 | 38.0% | 19.2% | -0.102 | -0.008 |
| 4 | 35.2% | 4.4 | 59 | 107 | 1 | 1 | 0 | 0.4% | 1.6% | -0.057 | +0.034 |
| 5 | 32.5% | 4.7 | 59 | 107 | 6 | 7 | 0 | 2.8% | 3.2% | +0.004 | +0.020 |

False positives split by factor lookback at `w = 5, h = 1`, pooled then with seed 3 excluded: 2-5 3.3% -> 2.8%, 6-10 12.4% -> 3.9%, 11-20 10.3% -> 1.1%, 21-29 8.1% -> 0.6%. Family split at the same cell: atr_dev 19.2%, meanrev 16.8%, mom_x_vol 12.1%, rsi 9.7%, vol_ratio 3.0%, momentum 1.7%, volume_z 0.0%.

**Verdict:** in accounting terms the `w = 5` excess is seed 3 - 95 of the 112 pooled rejections (84.8%), and without it the cell is 1.7% (17/1000) - but it is not a stride artifact: seed 3 already rejects 19.2% (48/250) at `w = 1` on the identical IC series. That draw has ordinary autocorrelation (market lag-1 -0.102, IC lag-1 -0.008) and ordinary factor correlation (33.5% mean `|corr|` over 55 clusters), yet its rejections are not independent false positives: they sit in 15 clusters, 67 of them inside a single 110-factor cluster, and they concentrate at long lookbacks (`11-20`: 10.3% -> 1.1% without seed 3; `21-29`: 8.1% -> 0.6%). At `w = 5, h = 5` the same draw gives 3.4% pooled and 2.8% without it. Seed 3 stays in the criterion; the exclusive rate is a sensitivity, not the headline.

## 3. Sizing: how much data the claimed power needs

Selection: 250 market days, of which the last 200 form the selection slice; 122 dates are scored, yielding 122 non-overlapping observations at `h = 1` and 24 at `h = 5`, on 20 assets.

Table 3 - dates needed for 80% power (two-sided 5%) from `power_nct`, with per-date IC sd 0.230 at 20 assets scaled as sqrt(19/(A-1)):

| assets | IC 0.04, h=1 | IC 0.04, h=5 | IC 0.015, h=1 | IC 0.015, h=5 |
|---|---|---|---|---|
| 20 | 261 | 1300 | 1841 | 9175 |
| 50 | 103 | 510 | 715 | 3565 |
| 200 | 27 | 135 | 178 | 885 |
| 500 | 12 | 60 | 72 | 360 |

The model reproduces the simulated power in `diagnosis4` section C to within 0.016 absolute at the twelve checked `(h, IC, n)` points, so it is calibrated on the same construction it is used to size. The asset scaling assumes the per-date IC sd is purely cross-sectional sampling noise; there is no floor for time-varying true IC, so the large-asset columns are optimistic.

**Verdict:** at IC = 0.04 the requirement is about 260 non-overlapping observations either way - 261 dates at `h = 1`, 260 pairs (1300 dates) at `h = 5` - so the current 122 dates carry about 49.5% power at `h = 1` and 13.7% at `h = 5`, i.e. 2.1x and 10.7x short. IC = 0.015 needs roughly 7x more still (1841 and 9175 dates). Assets substitute only for cross-sectional noise (500 assets -> 261/1300 dates), which assumes a constant true IC; a time-varying IC leaves a per-date sd floor that more assets cannot remove.

## 4. Circular-shift power and size at larger n

Table 4a - power on the injected model (800 sims per cell, 499 permutations). `n = req` is the section-3 n80 at IC = 0.04.

| h | IC | n | circular-shift | nonoverlap |
|---|---|---|---|---|
| 1 | 0.015 | 122 | 11.4% | 11.6% |
| 1 | 0.015 | 261 | 19.6% | 19.1% |
| 1 | 0.015 | 488 | 30.6% | 30.5% |
| 1 | 0.040 | 122 | 47.9% | 48.4% |
| 1 | 0.040 | 261 | 82.5% | 82.9% |
| 1 | 0.040 | 488 | 97.0% | 97.0% |
| 5 | 0.015 | 122 | 13.0% | 6.2% |
| 5 | 0.015 | 488 | 30.0% | 8.1% |
| 5 | 0.015 | 1300 | 63.5% | 18.6% |
| 5 | 0.040 | 122 | 49.2% | 13.2% |
| 5 | 0.040 | 488 | 97.0% | 40.0% |
| 5 | 0.040 | 1300 | 100.0% | 76.1% |

Table 4b - size on the null, using the shape of the pre-written size study (w-smoothed iid signals scored against a null market's forward returns) and the same rule (band 3.5%-6.5%, KS p > 0.01):

The null market here is a fresh seed-77 draw with 1500 simulations per cell, not the original study's seed-1234 draw with 2000; the construction is equivalent but not simulation-identical, so these rates carry about +/-0.6 points of Monte-Carlo error at nominal size.

| n | w | h | circshift FP | circshift KS p | nonoverlap FP |
|---|---|---|---|---|---|
| 122 | 5 | 1 | 5.60% | 0.926 | 4.6% |
| 122 | 10 | 1 | 7.27% | 0.103 | 6.1% |
| 122 | 20 | 1 | 9.20% | 0.000 | 5.3% |
| 122 | 5 | 5 | 6.53% | 0.148 | 5.1% |
| 122 | 10 | 5 | 7.33% | 0.019 | 5.0% |
| 122 | 20 | 5 | 10.07% | 0.000 | 5.0% |
| 488 | 5 | 1 | 4.80% | 0.666 | 4.7% |
| 488 | 10 | 1 | 4.87% | 0.751 | 4.9% |
| 488 | 20 | 1 | 4.73% | 0.537 | 4.6% |
| 488 | 5 | 5 | 5.93% | 0.666 | 5.7% |
| 488 | 10 | 5 | 5.20% | 0.495 | 5.0% |
| 488 | 20 | 5 | 6.07% | 0.418 | 4.9% |

**Verdict:** at the operating length the circular-shift test is not size-correct either: it passes 1/6 cells at n = 122 (failures: 10-1 (7.27%), 20-1 (9.20%), 5-5 (6.53%), 10-5 (7.33%), 20-5 (10.07%)), and 6/6 at n = 488 (failure: none). Its power at n = 488 is higher than `nonoverlap` at every cell, but the same pre-written rule that selected `nonoverlap` excludes it at n = 122, so power alone does not justify a switch.

## 5. Blocking recommendation

**No freeze of bench-v1.** The `w >= 5` size criterion does not pass on the seed-clustered interval: at `w = 5, h = 1` it is [0.9%, 23.5%] around 9.0%, per-seed rates run 0.4%-38.0%, and removing seed 3 flips the cell to 1.7%. Freeze is blocked until either (a) the criterion passes on the clustered interval at every validated `(w, h)` with additional independent market draws - five seeds cannot narrow that interval enough - and the factor library is restricted so one draw cannot dominate, or (b) the grid is restricted (one factor per family, and/or evaluation at `w = 1`) and re-measured on the clustered interval. The pooled binomial rate is not sufficient, and the exact interval's exclusion of 5% establishes that the cell is inflated, not that it is correct at the operating point.

## Recommended benchmark changes (not applied)

1. BLOCKING: do not freeze bench-v1 and do not certify `nonoverlap` as the benchmark gate at the validated operating grid until its size passes on the seed-clustered interval at every `(w, h)`, or the factor grid is restricted (one factor per family, or evaluation at `w = 1`) and re-measured on that interval. The pooled 250-factor denominator is not a size statement: at `w = 5, h = 1` it gives 9.0% (112/1250), but seed 3 alone is 38.0% (95/250) and supplies 84.8% of the rejections. Without seed 3 the same cell is 1.7% (17/1000), below nominal - the sign of the failure flips with one market draw.
2. Restrict the null-factor library before using it as a size test: one factor per family, or deduplicate at `|corr| > 0.9`. The 250 factors collapse to 50-59 correlation clusters per seed, the mean pairwise `|corr|` is 30.4%-35.2%, and the effective independent count is only 4.4-5.1. Seed 3's `w = 5` rejections are not 95 independent false positives: they fall in 15 clusters, 67 of them inside a single 110-factor cluster. Counting near-duplicates as independent trials is what lets one draw move the pooled rate by seven points.
3. Report the seed-clustered interval beside every null-market rate, and keep all five design seeds in the criterion. Dropping seed 3 is not a correction: it is one of the five market draws, and it is not an arithmetic outlier - it also rejects 19.2% (48/250) at `w = 1` on the same IC series, which localises the excess to the draw, not to the stride.
4. Size the benchmark for the detection it claims. The selection scores 122 dates, i.e. 122 non-overlapping observations at `h = 1` and 24 at `h = 5`. At IC = 0.04, 80% power needs about 260 non-overlapping observations either way - n = 261 dates at `h = 1`, n = 1300 at `h = 5` (2.1x and 10.7x the current length) - and at IC = 0.015, n = 1841 and 9175. Do not quote the `h = 1` power as if it applied to `h = 5`.
5. Do not switch to the circular-shift test on the strength of its power. It passes the pre-written size rule in 1/6 cells at n = 122 and 6/6 at n = 488, so it is not size-correct at the operating length; the same rule that selected `nonoverlap` must hold for any replacement, and the circular-shift null calibration on the real factor library is still unmeasured.
6. Separate the two questions in the report: (i) is the *gate* size-correct at the operating point, and (ii) is the *market* strong enough to be detected at n = 122. Pooled over `w = 1` the gate looks near-nominal (5.6% at `h = 1`, 3.4% at `h = 5`), but that is the stride-`h` configuration the evaluator does not use, and the `h = 1` power figure does not describe `h = 5`. Fix the label before fixing the numbers.
