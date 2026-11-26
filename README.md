# Edge Finder: Spotting Mispriced Prediction Markets

CS 441 (Applied Machine Learning) final project, UIUC, Fall 2026.

Edge Finder estimates the real probability that a binary prediction market (Polymarket, and possibly
Kalshi) resolves YES at fixed horizons before close (7d / 3d / 24h). It compares that estimate to the
market price (the "edge") and ranks open markets by how mispriced they look.

## Current results (validation and live, as of 2026-11-26)

Test set 1 (events closing on or after 2026-09-26) has **not** been evaluated yet. It's held back
for the final report.

**Data:** 143,691 resolved binary Polymarket markets (2024-07 to 2026-11, lifetime volume >= $10k,
lifetime >= 7 days) -> 392,040 point-in-time rows. 63% of markets are sports.

**Validation** (64,021 rows, 7,427 events; trained on events closing before 2026-07-26):

| model | Brier | log loss | ECE | Brier diff vs market [95% CI] |
|---|---|---|---|---|
| market price | 0.1914 | 0.5551 | 0.034 | |
| logistic recalibration | 0.1915 | 0.5551 | 0.032 | +0.0000 [-0.0000, +0.0001] |
| residual GBM, price only | 0.1905 | 0.5525 | 0.023 | -0.0009 [-0.0012, -0.0007] |
| residual GBM, + price path | 0.1901 | 0.5515 | 0.021 | -0.0013 [-0.0015, -0.0010] |
| **residual GBM, + activity (chosen)** | **0.1901** | **0.5513** | **0.022** | **-0.0013 [-0.0016, -0.0011]** |
| residual GBM, + market info | 0.1905 | 0.5528 | 0.025 | -0.0009 [-0.0012, -0.0007] |
| GBM from scratch (all features) | 0.1903 | 0.5522 | 0.026 | -0.0012 [-0.0014, -0.0009] |

The improvement is small but significant, and it holds at every horizon (24h, 72h, 168h). Full
tables: `results/val/`.

**Live forward test** (2,751 rows, 968 markets, snapshots 2026-11-10 to 2026-11-25): the chosen
model is currently **slightly worse** than the market (Brier 0.0701 vs 0.0670, diff +0.0031
[+0.0022, +0.0040]). See `results/live/summary.md`.

**Caveats found so far:**
- The historical backtest ROI (+14% at |edge| > 0.05) is not trustworthy. Historical prices come
  from 3h/12h buckets that are not exactly tradable prices, and live, the same strategy loses money.
- The live set is a different population: half its rows are near-certain markets, and soccer
  "Exact Score: Any Other Score?" markets (priced ~15%, resolving YES ~1%) make up a third of it.
- `n_siblings` was the top validation feature but can't be computed the same way historically and
  live, so it's excluded (see `models/gbm.py`).
- The historical filter uses *final* lifetime volume, while live snapshots use volume so far.

## Approach

- **Task:** for a binary market at T = 7 days, 3 days and 24 hours before its scheduled close,
  predict P(YES). Edge = model probability - market price.
- **Baselines:** the market price itself, and a logistic recalibration of the price's log-odds and
  time to close.
- **Proposed:** LightGBM that starts from the market's log-odds (`init_score`) and learns only a
  correction, using price-path, trading-activity and market features.
- **No look-ahead:** features at T use only 3-hour price buckets that closed by T, never the
  settlement point. Rows exist only while the market was still open at T. Leakage is unit-tested
  in `tests/test_leakage.py`.
- **Splits:** by event (sibling markets never straddle splits) and by time: train < 2026-07-26 <=
  validation < 2026-09-26 <= test set 1 (historical holdout, pre-registered in
  `config/default.yaml`).
- **Test set 2 (live):** daily snapshots of open markets from 2026-11-10 on, scored against real
  outcomes as they resolve.
- **Evaluation:** Brier score and log loss vs the market, a 95% CI on the paired Brier difference
  from 1,000 event-level bootstrap resamples, calibration (ECE, reliability plot), and a threshold
  betting backtest with a conservative spread and fee haircut.

## Pipeline

```bash
uv venv -p 3.12 && uv pip install -e ".[dev,app]"   # macOS: LightGBM also needs `brew install libomp`

python -m edgefinder.data.pull_history markets   # resolved markets -> data/raw/markets.parquet
python -m edgefinder.data.pull_history prices    # price history (resumable, takes hours)
python -m edgefinder.data.build_dataset          # point-in-time rows -> data/processed/
python -m edgefinder.eval.run_experiments        # train on train, report on val -> results/val/
python -m edgefinder.models.train                # final model on train+val -> artifacts/
python -m edgefinder.live.predict                # predictions for live snapshots
python -m edgefinder.eval.live_eval              # live forward test -> results/live/
streamlit run app/streamlit_app.py               # dashboard

python -m edgefinder.eval.run_experiments --final   # test set 1. Run once, at the end.
```

`data/raw/` and `data/processed/` are gitignored (rebuild them with the commands above).
`data/live/` is committed and is the project's data link.

## Live data collection

`.github/workflows/snapshot.yml` runs three times a day (the first successful run each UTC day
writes the snapshot):

1. `python -m edgefinder.live.snapshot` saves open binary markets that pass the filters in
   `config/default.yaml` to `data/live/snapshots/YYYY-MM-DD.parquet`.
2. `python -m edgefinder.live.resolve` checks every snapshotted market and appends settled outcomes
   to `data/live/outcomes.parquet`.

## Development

```bash
ruff check . && pytest
```

## Team

- Hritish Mahajan (hritish2@illinois.edu)
- Jatin Hyanki (jhyanki2@illinois.edu)
- Kailash Kalaiselvan (kkala5@illinois.edu)
- Dheeraj Mallikarjun (dheeraj6@illinois.edu)
