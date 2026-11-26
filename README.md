# Edge Finder: Spotting Mispriced Prediction Markets

CS 441 (Applied Machine Learning) final project, UIUC, Fall 2026.

Edge Finder estimates the real probability that a binary prediction market (Polymarket, and possibly
Kalshi) resolves YES at fixed horizons before close (7d / 3d / 24h). It compares that estimate to the
market price (the "edge") and ranks open markets by how mispriced they look.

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
