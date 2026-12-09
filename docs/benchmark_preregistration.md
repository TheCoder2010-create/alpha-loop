# Benchmark application — pre-registration (2026-12-09)

This file pre-registers every threshold, cell and decision rule used to apply the
benchmark prompt below. It is committed **before any simulation is run**. No
threshold in this file may be changed after this commit; the results document
must report against these numbers, including failures.

## Scope and seed policy

- Benchmark work uses **design seeds only**.
- Design seeds are `1..30` (30 seeds, as required by items 4 and 5).
- Seeds `100..199` are reserved and are **never** drawn by any script written
  for this application.
- Every per-cell random stream is derived deterministically from a documented
  base seed; no run depends on wall-clock entropy.

## Prompt items being applied

1. Power sweep, benchmark-size choice and runtime at the chosen size.
2. Single gating horizon `h = 1`; `h = 5` becomes descriptive only.
3. Size test of the inference methods at the chosen size.
4. Full-gate false-discovery test on a random factor library, null market,
   30 design seeds.
5. Factor-library clustering at `|rho| > 0.9`, rejections per cluster, and
   effective number of independent tests.
6. Validation-criteria v2 as a labelled amendment; v1 kept in history.
7. Remove the `decaying` signal from `bench-v1` (its oracle is the `strong`
   oracle, `|rho| = 1`, so it cannot satisfy the `< 0.3` alternative).
8. `docs/benchmark_changes.md`; tag `bench-v1` only if items 1-4 pass.

## Item 1 — power sweep and benchmark size

**Cell definition.** Gate cell `w = 5`, `h = 1`. `w = 5` is the smallest feature
window in the validated gate grid of item 3, so it is the least conservative
setting that the gate will actually evaluate; `h = 1` is the single gating
horizon from item 2.

**Signals and effect sizes.** The three retained planted signals, using the
isolated ICs measured on design seeds 1-5 in `experiments/results/diagnosis4.md`
section D (they are properties of the generator, not of a particular draw):

| signal | true IC |
|---|---|
| `strong` | 0.0476 |
| `weak` | 0.0152 |
| `interaction` | 0.0156 |

**Simulation model.** For each simulation draw:

- signal panel `z` is i.i.d. standard normal, shape `(n_obs + w - 1 + h, assets)`;
- forward-return panel is `r = ic * z + sqrt(1 - ic^2) * e` with `e` i.i.d.
  standard normal of the same shape.

This is the measurement model the benchmark's truth test uses at `h = 1`: the
common market factor is removed by the row-wise demeaning inside
`rowwise_corr`, and the cross-sectional sampling noise of the IC is
`sqrt((1 - ic^2) / (assets - 1))`. The test is then run on the same `Cell`
objects the benchmark builds with `make_cell(w=5, h=1, z, r, n_obs)`.

**Sweep.** `assets in {20, 100, 200, 500}`, `scored dates in {250, 500, 750, 1000}`,
2000 simulations per cell, two methods:

- `nonoverlap` at `h = 1` (stride `max(w, h) = 5`),
- `circshift` with `n_perm = 499`.

`alpha = 0.05`, two-sided.

**Power target.** A cell qualifies only if, for **both** methods:

- `strong` power `>= 0.95`,
- `weak` power `>= 0.80`,
- `interaction` power `>= 0.80`.

**Chosen size.** The smallest `(assets, scored dates)` that qualifies; ties are
broken by smaller `assets`, then fewer scored dates.

**1/assets scaling check.** For each `assets`, at `scored dates = 1000`, the
empirical per-date IC standard deviation is computed from 2000 draws. Scaling
is reported as the OLS slope of `log(sd)` on `log(assets)` (expected `-0.5`) and
as the ratio `sd(A) * sqrt(A - 1) / (sd(20) * sqrt(19))` (expected `1`). The
check passes if every ratio lies in `[0.9, 1.1]`.

**Runtime.** Wall-clock seconds per factor evaluation at the chosen size are
reported separately for `nonoverlap` and `circshift`, measured as the mean over
200 timed calls after warm-up.

## Item 2 — single gating horizon

- Gate horizon is `h = 1` for every inference decision.
- `h = 5` may be reported descriptively and never gates admission.

## Item 3 — size test at the chosen size

At the size chosen in item 1 (`assets*`, `scored dates*`):

- `w in {5, 10, 20}`, `h = 1`, `alpha = 0.05`, 2000 simulations per cell.
- Two nulls, both required:
  - **independent**: i.i.d. standard-normal signal panel against forward
    returns from a null-market close panel (single null draw, seed 77);
  - **autocorrelated**: rolling-mean-`w` i.i.d. noise signal panel against the
    same null-market forward returns.
- **Size band:** `[3.5%, 6.5%]` (the pre-written `SIZE_BAND`).
- **Uniformity:** Kolmogorov-Smirnov p-value of the `circshift`/`nonoverlap`
  p-values against `U(0,1)` must be `> 0.01` in every cell where that method
  produces p-values.
- **Same selection rule as `experiments/test_b_methods.py`:** a method
  qualifies only if its size is inside the band **and** its KS p-value exceeds
  0.01 at **every** `w`, **both** nulls. Among qualifiers, rank by the average
  power from item 1 at the chosen size; the highest average power wins.
- Report which method qualifies; if none qualifies, item 3 fails and `bench-v1`
  is not tagged.

## Item 4 — full-gate false discovery on the null market

**Library.** 1000 random factors per seed, generated by
`experiments/naive_baseline.py::_rand_source(seed * 100_000 + i)`,
`i = 0..999`. All are noise by construction.

**Markets.** `null_market`-equivalent draws for design seeds `1..30`, at the
chosen size, with 40 extra warm-up days for factor lookbacks.

**Split.** Selection = first 70% of the scored dates; validation = last 30%,
with a 1-day embargo between them.

**Full gate (all steps applied in order):**

1. **Selection test:** `nonoverlap` (if it qualifies in item 3; otherwise the
   item-3 qualifier) at `w = 5`, `h = 1`, two-sided `p < 0.05` on the
   selection slice.
2. **Multiple testing:** Benjamini-Hochberg at `q = 0.05` across all library
   factors of that seed.
3. **Validation:** validation mean IC must have the same sign as the selection
   mean IC, and its `nonoverlap` t-statistic must satisfy `|t| > 1.65`.
4. **Novelty:** greedy admission in ascending selection p-value order; a factor
   is rejected if `|corr| >= 0.9` with an already-admitted factor (signal
   panels flattened over the selection slice).
5. **Data quality:** at least 80% finite IC observations in both slices. The
   random library satisfies this by construction; turnover and output-validity
   are enforced upstream by factor execution, so they add no rejections here
   and this is stated in the results.

**Metric.** False-discovery **proportion** per seed =
`admitted factors / 1000` (every admitted factor is false by construction).

**Pass rule.** Item 4 passes only if:

- the seed-mean proportion is `<= 0.05`, and
- at most 1 of the 30 seeds has a proportion `> 0.20`.

The mean interval is a percentile bootstrap resampling whole seeds
(4000 resamples, seed `20251209`).

## Item 5 — clustering and effective independent tests

- Same library and seeds as item 4 (null market, null factors).
- Factor correlation = Pearson correlation of the flattened signal panels over
  the selection slice.
- Clusters = transitive groups at `|rho| > 0.9` (union-find).
- Per seed report: number of clusters, largest cluster, mean `|rho|`, effective
  independent tests `k = 1 / mean(rho^2)`, number of clusters containing at
  least one selection-test rejection (`p < 0.05`), and rejections per cluster.
- The full per-cluster detail goes to JSON; the Markdown report shows the
  per-seed summary and the three clusters with the most rejections per seed.
- No pass/fail threshold; item 5 is diagnostic and does not gate `bench-v1`.

## Item 6 — validation-criteria v2

- v1 is the rule committed in `experiments/test_b_methods.py`: size in
  `[3.5%, 6.5%]` and KS `p > 0.01` at every `(w, h)` at both lengths.
- v1's recorded outcome (including its FAIL at the validated operating grid)
  is kept as history and its thresholds are **not edited**.
- v2 is added as a labelled amendment: single gating horizon `h = 1`,
  `w in {5, 10, 20}`, independent and autocorrelated nulls, same band and KS
  thresholds. The amendment records the reason (item 2 plus the item-3
  measured result).
- v2 supersedes v1 for `bench-v1` admission only; v1 remains visible.

## Item 7 — remove `decaying`

- Remove `decaying` from the planted-signal set, the oracle set and the
  benchmark tests.
- Reason: `_decaying_source` is the same momentum construction as the `strong`
  oracle, so its oracle correlation is `1` whenever the sampled windows
  coincide; the `< 0.3` alternative is unreachable without inventing a new
  planted family, which item 7 does not require.
- Existing manifests are left readable (`decaying_beta0` stays a recognised
  field) so old truth files do not break.

## Item 8 — tagging `bench-v1`

- `bench-v1` is tagged **only** if items 1, 3 and 4 pass under the rules above.
  Item 2 and item 7 are structural changes and must also be applied.
- If any of items 1/3/4 fails, no tag is created and
  `docs/benchmark_changes.md` states which rule blocked it.

## Operational clarifications (added before any simulation was run)

These settle implementation details the rules above leave open. They change no
threshold, size, metric or pass rule.

- **Factor-library warm-up = 60 days, not 40.** `experiments/naive_baseline.py`
  `_rand_source` kind 3 (volatility ratio) uses
  `lb2 = max(2 * lookback, lookback2 + 1)`, which reaches 58 rows before its
  first finite value; with 40 warm-up days `make_cell` could not produce the
  pre-registered number of scored dates. The scored window is still exactly the
  chosen number of dates at the end of the panel, so the size matches item 1.
- **Library factor failures.** A factor that raises, or whose signal panel has
  no finite value, is assigned selection `p = 1`, no validation, and is never
  admitted. The false-discovery proportion denominator stays at 1000 for every
  seed.
- **Slice indices.** Scored dates are the trailing `scored dates*` IC values.
  Selection is `[0, floor(0.70 * n))`; one date is embargoed; validation is
  `[floor(0.70 * n) + 1, n)`. Each slice is re-normalised before its own test.
- **1/assets check.** Per-date IC standard deviation at `scored dates = 1000`
  is `sd_over_draws(mean IC) * sqrt(1000)`, and the OLS slope and ratios use
  that value.
- **Item 5 effective tests.** `k = 1 / mean(rho_ij^2)` over `i < j`, with
  `|rho| > 0.9` clusters built by union-find on the same correlation matrix.
