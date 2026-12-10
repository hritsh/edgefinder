# V2 Model Validation and Live Backtest: Process and Results

This report documents the validation-only hyperparameter sweep, the follow-up
five-seed robustness check, and an honest backtest of frozen v2 live predictions.

## Objective and constraints

The goal was to compare a small, fixed-seed hyperparameter grid for the v2
residual LightGBM model and the logistic-regression baseline. Configurations
were ranked by Brier score on the existing validation split and compared with
the market-price baseline.

The test set was not scored. Historical input was rebuilt with an actual-close
cutoff of **2026-09-26 00:00 UTC**, and the sweep itself reads only rows with
`closed_time` earlier than the configured test-start cutoff. The existing
event/time split was preserved; events were not shuffled across splits. The
default configuration, `data/live/`, and the frozen live model files were left
unchanged.

## Steps taken

1. **Confirmed the search design.** The agreed exhaustive grid used seed 441:
   - LightGBM: `num_leaves={15,31,63}`, `learning_rate={0.01,0.03}`,
     `min_child_samples={100,200,400}` (18 combinations).
   - Logistic regression: `C={0.01,0.1,1,10,100}` (5 combinations).

   This covers the requested parameters with a manageable 23 configurations
   and makes the run reproducible.

2. **Prepared bounded historical data.** The local checkout lacked the
   historical processed dataset required by the sweep. An initial broad
   metadata request encountered an API failure, so metadata was retrieved in
   resumable calendar-month windows instead. Markets were filtered to actual
   close times before the test cutoff to avoid including post-cutoff outcomes.
   The resulting raw metadata contained **110,939 markets**. Price histories
   were downloaded in checkpointed batches so an interrupted download could
   resume.

3. **Built the processed dataset.** The standard dataset builder produced
   **298,950 rows from 108,282 markets**. A direct timestamp check confirmed
   the latest `closed_time` was **2026-09-25 23:36:46 UTC**, with **zero rows**
   at or after the 2026-09-26 test cutoff.

4. **Implemented and ran the sweep.** The new runner uses the repository's
   existing event/time split, model feature groups, scoring functions, and
   experiment logging style. LightGBM's latest 15% of training events are used
   for early stopping. Seeds are fixed for the model and event-bootstrap
   comparison. Every configuration is scored on validation and compared
   against market price; the current defaults are included as comparison rows.

5. **Fixed a reporting-only issue and reran.** The first full run completed all
   23 model fits and wrote results, but failed while selecting the current
   default rows for printing because that selection omitted a newly added
   improvement column. The row selection was corrected and the complete sweep
   rerun; it then printed both requested tables and regenerated all outputs.

6. **Validated the result.** The output CSV contains exactly 23 rows (18 GBM,
   5 logistic). The repository test suite reported **15 passed, 1 skipped**;
   Ruff and `git diff --check` passed. A final protected-file check showed no
   changes to the default config, `data/live/`, or frozen artifacts.

## Results

Market-price baseline validation Brier score: **0.189514**. Lower Brier is
better; “difference vs market” is model Brier minus market Brier, so a negative
difference favors the model.

| Model/configuration | Validation Brier | Difference vs market | Improvement vs its default |
|---|---:|---:|---:|
| GBM: leaves=31, lr=0.03, min_child=100 | 0.187057 | -0.002457 | +0.000043 |
| GBM default: leaves=15, lr=0.03, min_child=200 | 0.187100 | -0.002414 | 0.000000 |
| GBM: leaves=15, lr=0.03, min_child=100 | 0.187134 | -0.002380 | -0.000034 |
| GBM: leaves=15, lr=0.03, min_child=400 | 0.187226 | -0.002288 | -0.000126 |
| GBM: leaves=15, lr=0.01, min_child=100 | 0.187298 | -0.002216 | -0.000197 |

The best configuration overall was the GBM with **31 leaves, learning rate
0.03, and 100 minimum child samples**. Its validation Brier score was **0.187057**,
an improvement of **0.000043** over the current GBM default and **0.002457**
over the market-price baseline. The event-bootstrap comparison against market
reported `p=0.001` for this GBM result.

The best logistic configuration was **C=0.01**, with validation Brier
**0.189509**. This was about **0.000028** better than the logistic default
(`C=1`) and nearly equal to the market baseline; its bootstrap comparison
against market was not statistically distinguishable (`p=0.812`).

The GBM improvement over its default is small in absolute Brier terms. The
sweep selects a validation winner; it does not establish that the tuned
configuration will generalize better to unseen test data.

## Five-seed robustness check

### Steps taken

1. **Kept the current default model configuration.** The check used the v2
   feature groups and current defaults (`num_leaves=15`, `learning_rate=0.03`,
   `min_child_samples=200`) rather than the sweep winner. Only the LightGBM
   random seeds changed, so the results measure seed sensitivity instead of
   combining seed and hyperparameter changes.

2. **Used five fixed seeds: 1, 42, 123, 2025, and 441.** This includes the
   configured default seed 441 and four additional reproducible initializations.

3. **Preserved the same event/time training and validation split.** Each model
   was trained on the training events; the latest 15% of training events were
   held out for early stopping. Each fitted model was scored only on validation
   (64,698 rows from 7,489 events). No test split was read for scoring.

4. **Compared each model with market price.** Validation Brier and model-minus-
   market Brier difference were recorded for each seed. The project’s paired
   event-level bootstrap was used for 95% confidence intervals, resampling
   whole events to account for related markets. It used 1,000 resamples and
   fixed bootstrap seed 441 for consistent comparisons across model seeds.

5. **Summarized seed variation and checked robustness.** The CSV stores the
   per-seed metrics, confidence intervals, and the mean, sample standard
   deviation, minimum, and maximum of Brier and Brier difference across seeds.
   The all-seed and confidence-interval checks directly test whether the
   validation advantage depends on one favorable initialization.

### Results

| Seed | Validation Brier | Difference vs market | Event-bootstrap 95% CI |
|---:|---:|---:|---:|
| 1 | 0.187292 | -0.002222 | [-0.002650, -0.001802] |
| 42 | 0.187105 | -0.002409 | [-0.002863, -0.001964] |
| 123 | 0.187488 | -0.002027 | [-0.002439, -0.001621] |
| 2025 | 0.187188 | -0.002326 | [-0.002772, -0.001881] |
| 441 | 0.187100 | -0.002414 | [-0.002877, -0.001973] |

Across seeds, validation Brier had **mean 0.187235, sample standard deviation
0.000161, minimum 0.187100, and maximum 0.187488**. Difference vs market had
**mean -0.002279, sample standard deviation 0.000161, minimum -0.002414, and
maximum -0.002027**. All five seeds beat the market baseline, and all five
event-bootstrap 95% confidence intervals excluded zero (each reported
`p=0.001` at the resolution of 1,000 bootstrap resamples).

**Report conclusion:** The v2 model beat the market baseline for all five
tested seeds, and each seed’s event-bootstrap 95% confidence interval excluded
zero. The win is not one lucky run; it held across all five fixed seeds.

This is evidence of robustness on the existing validation set, not a result on
the untouched test set and not a guarantee of future performance.

## Frozen live-prediction backtest

### What the simulation means

The backtest asks whether the frozen v2 predictions would have made money when
they differed enough from the real YES price recorded in the corresponding
snapshot. If the model probability exceeded the snapshot price by more than
the edge threshold, the simulation bought one YES share at that price; if it
was lower by more than the threshold, it bought one NO share at `1 - price`.
Each winning share pays $1. The per-share transaction cost is added to the
purchase cost.

For each grid cell, **total ROI = total net profit / total stake** across all
qualifying trades. Thus, for example, an ROI of -15.58% means the simulated
trades lost about 15.58 cents per dollar staked in that sample. The trade count
is snapshot-level: the same market can contribute more than one prediction and
trade at different snapshots. Confidence intervals resample complete events,
not individual markets, to retain dependence among markets in an event.

### Cohort and safeguards

The frozen v2 prediction files contained 8,345 prediction/snapshot rows for
2,368 markets. There were 7,191 rows from 2,094 unique markets with a recorded
resolved outcome after the snapshot. However, the Nov 10–29 prediction files
were committed on Nov 30, so they were backfilled, not verifiably available at
the snapshot time. To avoid presenting these as genuine prospective forecasts,
the return grid includes only predictions whose file was frozen on the same
UTC day as its snapshot and before that market resolved.

The scored prospective cohort has **1,151 resolved prediction/snapshot rows
from 701 unique markets and 372 events**. Excluded were 6,039 backfilled rows,
one row saved after close, zero unverified rows, and zero rows whose outcome
had already resolved by snapshot time. Each prediction was joined to its
matching real snapshot using `(snapshot_ts, market_id)`; all matched prices
were verified equal to the prediction's recorded snapshot price. Only resolved
markets were used in returns.

The complete, unselected grid varies absolute edge thresholds
`{0.02, 0.05, 0.10, 0.15, 0.20}` and per-share costs
`{$0.00, $0.01, $0.02, $0.03}`. It also reports breakdowns by question-derived
market type and by time to scheduled close (1 day, 3 days, 7 days, and more
than 7 days). Each cell uses 1,000 event-bootstrap replicates. The high-edge
thresholds have very few or no qualifying trades, which is reflected in the
reported counts and undefined ROI/intervals for empty cells.

### Overall results

| Absolute edge threshold | Cost/share | Bets | Total ROI | Event-bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 0.02 | $0.00 | 341 | -15.58% | [-39.43%, 10.25%] |
| 0.02 | $0.01 | 341 | -18.82% | [-40.85%, 6.33%] |
| 0.02 | $0.02 | 341 | -21.83% | [-43.68%, 2.10%] |
| 0.02 | $0.03 | 341 | -24.62% | [-46.41%, -1.27%] |
| 0.05 | $0.00 | 146 | -26.89% | [-66.38%, 20.61%] |
| 0.05 | $0.01 | 146 | -30.27% | [-66.67%, 11.24%] |
| 0.05 | $0.02 | 146 | -33.36% | [-66.65%, 9.86%] |
| 0.05 | $0.03 | 146 | -36.18% | [-69.50%, 5.52%] |
| 0.10 | $0.00 | 5 | 2.28% | [-100.00%, 177.78%] |
| 0.10 | $0.01 | 5 | -0.27% | [-100.00%, 163.94%] |
| 0.10 | $0.02 | 5 | -2.70% | [-100.00%, 183.29%] |
| 0.10 | $0.03 | 5 | -5.01% | [-100.00%, 142.42%] |
| 0.15 | $0.00–$0.03 | 0 | N/A | N/A |
| 0.20 | $0.00–$0.03 | 0 | N/A | N/A |

### Interpretation and conclusion

Only one of the five no-cost threshold cells had positive aggregate ROI: the
0.10 threshold returned **2.28% on five bets**, with an extremely wide
confidence interval. Five trades are not persuasive evidence of a repeatable
edge. At every tested positive transaction cost ($0.01, $0.02, or $0.03), **no
threshold cell had positive aggregate ROI**. The broader 0.02 and 0.05
thresholds lost money even before costs in this sample; adding transaction
costs reduced returns further.

**Plain-language takeaway:** This backtest does not show positive returns
after costs. The lone positive cell is a no-cost result based on five bets and
is too sparse and uncertain to support a claim of profitability. This is a
small historical live cohort, not a forecast of future returns; no threshold
was selected by optimizing on outcomes, and the full grid is reported above.

## Generated files

- `results/val/hyperparam_sweep.csv` — metrics and paired market comparisons for
  all 23 configurations.
- `results/val/hyperparam_sweep_best.json` — best configuration and validation
  scores, saved separately without changing defaults.
- `results/val/hyperparam_sweep_summary.txt` — compact report-ready summary.
- `results/val/seed_robustness.csv` — five per-seed results and across-seed summary
  statistics.
- `results/live/live_backtest.csv` — full prospective live return grid plus
  market-type and horizon breakdowns.
- `results/live/live_backtest_summary.txt` — concise live-backtest cohort and
  profitability summary.
- `src/edgefinder/eval/hyperparam_sweep.py` — reproducible sweep runner.
- `src/edgefinder/eval/seed_robustness.py` — reproducible five-seed runner.
- `src/edgefinder/eval/live_backtest.py` — frozen-prediction betting simulation.
- `src/edgefinder/data/pull_history.py` — bounded, resumable history download
  support used to construct the pre-cutoff dataset.
