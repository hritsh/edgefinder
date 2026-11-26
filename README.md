# Edge Finder: Spotting Mispriced Prediction Markets

CS 441 (Applied Machine Learning) final project, UIUC, Fall 2026.

Edge Finder estimates the real probability that a binary prediction market (Polymarket, and possibly
Kalshi) resolves YES at fixed horizons before close (7d / 3d / 24h). It compares that estimate to the
market price (the "edge") and ranks open markets by how mispriced they look.

## Status

- [x] Daily live snapshot of open Polymarket markets via GitHub Actions (`data/live/`)
- [ ] Historical pull + point-in-time dataset
- [ ] Baselines (market price, logistic recalibration)
- [ ] Gradient-boosted residual model, text-embedding MLP
- [ ] Evaluation (Brier / log loss, event-level bootstrap, calibration, backtest)
- [ ] Streamlit dashboard

## Live test set

`.github/workflows/snapshot.yml` runs three times a day (the first successful run each UTC day writes the snapshot):

1. `python -m edgefinder.live.snapshot` saves open binary markets that pass the filters in
   `config/default.yaml` to `data/live/snapshots/YYYY-MM-DD.parquet`.
2. `python -m edgefinder.live.resolve` checks every snapshotted market and appends settled outcomes
   to `data/live/outcomes.parquet`.

## Development

```bash
uv venv -p 3.12 && uv pip install -e ".[dev]"
ruff check . && pytest
```

## Team

- Hritish Mahajan (hritish2@illinois.edu)
- Jatin Hyanki (jhyanki2@illinois.edu)
- Kailash Kalaiselvan (kkala5@illinois.edu)
- Dheeraj Mallikarjun (dheeraj6@illinois.edu)
