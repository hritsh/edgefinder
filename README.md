# Edge Finder: Spotting Mispriced Prediction Markets

CS 441 (Applied Machine Learning) final project, UIUC, Fall 2026. Project page with results and
today's predictions: https://hritsh.github.io/edgefinder/

Edge Finder estimates the real probability that a binary prediction market (Polymarket, and possibly
Kalshi) resolves YES at fixed horizons before close (7d / 3d / 24h). It compares that estimate to the
market price (the "edge") and ranks open markets by how mispriced they look.

## Results (as of 2026-12-10)

**Test set 1** (historical holdout: 94,294 rows, 10,336 events closing on or after 2026-09-26; run
once with `run_experiments --final`, trained on train+val). The chosen model (v2) beats the market:

| model | Brier | log loss | ECE | Brier diff vs market [95% CI] |
|---|---|---|---|---|
| market price | 0.1904 | 0.5523 | 0.030 | |
| logistic recalibration | 0.1900 | 0.5509 | 0.025 | -0.0005 [-0.0005, -0.0004] |
| residual GBM, price only | 0.1891 | 0.5486 | 0.016 | -0.0013 [-0.0016, -0.0010] |
| residual GBM, + price path | 0.1884 | 0.5464 | 0.011 | -0.0020 [-0.0023, -0.0017] |
| residual GBM, + activity | 0.1885 | 0.5463 | 0.011 | -0.0019 [-0.0023, -0.0016] |
| **residual GBM, + market type (chosen, v2)** | **0.1878** | **0.5443** | **0.012** | **-0.0026 [-0.0032, -0.0021]** |
| residual GBM, chosen + question text (4 PCA dims) | 0.1881 | 0.5453 | 0.014 | -0.0023 [-0.0028, -0.0019] |
| residual MLP, chosen features | 0.1881 | 0.5452 | 0.010 | -0.0024 [-0.0029, -0.0018] |
| residual MLP, chosen features + question text | 0.1906 | 0.5523 | 0.023 | +0.0002 [-0.0006, +0.0009] |

All p-values for the GBM rows are 0.001 (event bootstrap, 1,000 resamples). The test set confirms
the validation findings: market type helps (paired -0.0007 [-0.0011, -0.0003]) and question text
hurts (GBM +0.0003 [+0.0001, +0.0005], MLP +0.0026). The simulated threshold strategy shows large
positive ROI on historical bucket prices, but the live backtest below does not, so treat
historical ROI as an upper bound (12h/3h bucket prices are not necessarily tradeable). Full tables:
`results/test/`.

**Robustness (validation only):** a 23-config grid (`eval/hyperparam_sweep.py`) found nothing
better than our defaults (best gain 0.00004 Brier), and five seeds give -0.0020 to -0.0024 Brier vs
market, all significant (`eval/seed_robustness.py`, `results/val/`).

**Data:** 143,691 resolved binary Polymarket markets (2024-07 to 2026-11, lifetime volume >= $10k,
lifetime >= 7 days) -> 392,040 point-in-time rows. 63% of markets are sports.

**Validation** (64,021 rows, 7,427 events; trained on events closing before 2026-07-26). Feature
groups are added cumulatively:

| model | Brier | log loss | ECE | Brier diff vs market [95% CI] |
|---|---|---|---|---|
| market price | 0.1914 | 0.5551 | 0.034 | |
| logistic recalibration | 0.1915 | 0.5551 | 0.032 | +0.0000 [-0.0000, +0.0001] |
| residual GBM, price only | 0.1905 | 0.5525 | 0.023 | -0.0009 [-0.0012, -0.0007] |
| residual GBM, + price path | 0.1901 | 0.5515 | 0.021 | -0.0013 [-0.0015, -0.0010] |
| residual GBM, + activity | 0.1901 | 0.5513 | 0.022 | -0.0013 [-0.0016, -0.0011] |
| **residual GBM, + market type (chosen, v2)** | **0.1891** | **0.5492** | **0.020** | **-0.0023 [-0.0027, -0.0019]** |
| residual GBM, + market info | 0.1896 | 0.5507 | 0.021 | -0.0018 [-0.0022, -0.0015] |
| GBM from scratch (all features) | 0.1894 | 0.5500 | 0.021 | -0.0020 [-0.0024, -0.0016] |
| residual GBM, chosen + question text (4 PCA dims) | 0.1894 | 0.5499 | 0.017 | -0.0021 [-0.0027, -0.0015] |
| residual MLP, chosen features | 0.1898 | 0.5510 | 0.022 | -0.0016 [-0.0020, -0.0013] |
| residual MLP, chosen features + question text | 0.1904 | 0.5537 | 0.029 | -0.0011 [-0.0017, -0.0005] |

The market-type feature (the question's template family: exact score, spread, over/under, price
level, ... in `features/question_type.py`) improves the model by a further -0.0010 Brier
[-0.0013, -0.0007] in a paired test. The biggest gains are on exact-score markets. Full tables,
including per-type and per-horizon breakdowns: `results/val/`.

**Does the question text help?** No. We embedded every question with a pretrained
sentence-transformer (`all-MiniLM-L6-v2`, `features/text_embed.py`) and tried two ways of using it
(`models/text_models.py`), both starting from the market's log-odds like the main model:
- Adding the top principal components of the embedding to the GBM made it worse for every size we
  tried (4, 8 or 16 components: +0.0002, +0.0007, +0.0010 Brier vs no text; 4 is in the table,
  and its gap is not significant, p = 0.24).
- A small PyTorch MLP on the same tabular features was itself weaker than the GBM, and adding the
  full 384-d embedding made it significantly worse (+0.0006 [+0.0001, +0.0010], p = 0.008), even
  with heavier dropout and weight decay.

So the useful part of the wording is its template (the market-type feature). Beyond that, the
embeddings mostly let the model memorize topics from older markets that don't carry over to newer
ones. The live model stays v2, which uses no text.

**Live forward test** (`results/live/summary.md`). Predictions are split by when they were
committed (`eval/live_eval.py`): *prospective* ones were frozen on the snapshot day, *backfilled*
ones later. For v2, prospective predictions (1,638 rows, 816 markets, snapshots 2026-11-30 to
2026-12-09) are **slightly worse** than the market: +0.0026 [+0.0007, +0.0043]; backfilled ones
are +0.0027. A betting backtest on the prospective rows (`eval/live_backtest.py`,
`results/live/live_backtest.csv`) is not consistently profitable after costs. About 75% of the gap comes from one template, soccer
"Exact Score: Any Other Score?" (a third of live rows, priced ~14%, resolved YES 0.3% of the time).
Before 2026-09-26 that template barely exists in our data (81 markets in train+val), so no model
trained before the test period can learn it. After the final test run we refit on all data
(`train --deploy`, model `v2-deploy`, training cutoff 2026-11-26). It is scored only on snapshots
taken after that cutoff; its predictions for 2026-11-27 to 2026-12-09 were made on 2026-12-10, so
they count as backfilled.

**Cross-platform test on Kalshi** (`results/kalshi/summary.md`): we scored the frozen v2 model,
trained only on Polymarket, on 1,254 point-in-time rows from 575 resolved Kalshi markets (383
events, 27 series) that closed 2026-09-28 to 2026-12-08, after the model's training cutoff. Rows
are built exactly like the Polymarket data (`data/pull_kalshi.py`) from Kalshi's public hourly
candles. Overall the model ties the Kalshi price: Brier 0.1486 vs 0.1492, diff -0.0006
[-0.0024, +0.0013], p = 0.53, while calibration improves (ECE 0.027 vs 0.045).
- **Sports** (842 rows, 336 events): the model beats Kalshi, -0.0024 [-0.0048, -0.0001], p = 0.046.
- **Entertainment** (241 rows, mostly Rotten Tomatoes scores): the model is worse, +0.0022
  [+0.0001, +0.0047], p = 0.042.

Kalshi words its questions differently, so the market-type feature mostly sees the wrong template:
sports questions ("Buffalo wins by over 1.5 points?") all fall into `other`, while Rotten Tomatoes
thresholds ("... score? Above 75") match `price_level` because of the word "above". The
correction learned from price paths carries over to sports; the template part does not carry
over without a Kalshi-specific mapping. We did not tune the templates on Kalshi, which would turn
this test into training data.

How the sample was drawn: Kalshi has about 17k series and far more short-lived markets than its
rate limit (~10 requests/s without an API key) lets us scan, so series were visited in a seeded
random order until 4,000 candidate markets were found (1,000 series). Then at most 100 markets
per series were kept, the same filters as Polymarket applied (binary, settled YES/NO, lifetime
>= 7 days, >= $10k traded from candles), and rows were kept only if the market was still open at
T. A few huge player-prop series were cut off after 20 pages of listings.

**Caveats found so far:**
- The historical backtest ROI (+14% at |edge| > 0.05) is not trustworthy. Historical prices come
  from 3h/12h buckets that are not exactly tradable prices, and live, the same strategy loses money.
- `n_siblings` was the top validation feature but can't be computed the same way historically and
  live, so it's excluded (see `models/gbm.py`).
- The historical filter uses *final* lifetime volume, while live snapshots use volume so far.
  Markets that only got traded after a surprise pass the historical filter, which may bias
  historical longshots toward YES.
- The market-type feature was motivated by live error analysis, so after 2026-11-30 the live set
  is a diagnostic rather than an untouched test. Test set 1 remains untouched by model choices.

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
uv venv -p 3.12 && uv pip install -e ".[dev,app,text]"   # macOS: LightGBM also needs `brew install libomp`

python -m edgefinder.data.pull_history markets   # resolved markets -> data/raw/markets.parquet
python -m edgefinder.data.pull_history prices    # price history (resumable, takes hours)
python -m edgefinder.data.build_dataset          # point-in-time rows -> data/processed/
python -m edgefinder.features.text_embed         # question embeddings -> data/cache/ (needs .[text])
python -m edgefinder.eval.run_experiments        # train on train, report on val -> results/val/
                                                 #   (--no-text skips the text-embedding models)
python -m edgefinder.models.train                # live model on train+val -> artifacts/
python -m edgefinder.live.predict                # predictions -> data/live/predictions/<version>/
python -m edgefinder.eval.live_eval              # live forward test -> results/live/
python -m edgefinder.data.pull_kalshi all        # Kalshi cross-platform rows -> data/kalshi/
python -m edgefinder.eval.kalshi_eval            # frozen model on Kalshi -> results/kalshi/
streamlit run app/streamlit_app.py               # dashboard

python -m edgefinder.eval.run_experiments --final   # test set 1. Run once, at the end.
python -m edgefinder.models.train --deploy          # then refit on all data for live use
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
3. `python -m edgefinder.live.predict` freezes the current model's predictions for the new
   snapshot in `data/live/predictions/<model version>/`. Each version keeps its own files, so old
   predictions are never overwritten.

## Development

```bash
ruff check . && pytest
```

## Team

- Hritish Mahajan (hritish2@illinois.edu)
- Jatin Hyanki (jhyanki2@illinois.edu)
- Kailash Kalaiselvan (kkala5@illinois.edu)
- Dheeraj Mallikarjun (dheeraj6@illinois.edu)
