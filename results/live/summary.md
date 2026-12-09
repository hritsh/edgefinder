# Live forward test (test set 2)

Prospective predictions were committed on the UTC snapshot day. Scoring requires a recorded close after the commit. Backfilled files were committed on a later UTC day. Coverage counts distinct predicted markets within each group. A market can appear in multiple groups.

## Model v1

### Backfilled

1,537 resolved, 50 pending, 6 void unique markets.

3936 (market, snapshot) rows, 1537 markets, 923 events, snapshots 2026-11-10 to 2026-11-25.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 3936 | 0.06415 |    0.22182 | 0.05945 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v1) | 3936 | 0.06719 |    0.23091 | 0.06599 |      0.00304 |   0.00228 |   0.00388 |     0.001 |        923 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 276 bets, ROI -0.605, hit rate 0.159
- |edge| > 0.1: 18 bets, ROI -0.155, hit rate 0.444

### Prospective

719 resolved, 58 pending, 1 void unique markets.

2101 (market, snapshot) rows, 719 markets, 363 events, snapshots 2026-11-26 to 2026-11-29.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 2101 | 0.05062 |    0.17222 | 0.03475 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v1) | 2101 | 0.05246 |    0.17786 | 0.04152 |      0.00184 |   0.00091 |   0.00295 |     0.001 |        363 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 208 bets, ROI -0.592, hit rate 0.139
- |edge| > 0.1: 8 bets, ROI -0.097, hit rate 0.500

## Model v2

### Backfilled

1,751 resolved, 59 pending, 7 void unique markets.

6039 (market, snapshot) rows, 1751 markets, 1048 events, snapshots 2026-11-10 to 2026-11-29.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 6039 | 0.05949 |    0.20467 | 0.04589 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v2) | 6039 | 0.0622  |    0.21306 | 0.0554  |      0.00271 |   0.00178 |   0.00369 |     0.001 |       1048 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 584 bets, ROI -0.504, hit rate 0.205
- |edge| > 0.1: 48 bets, ROI -0.154, hit rate 0.417

### Prospective

701 resolved, 213 pending, 4 void unique markets.

1151 (market, snapshot) rows, 701 markets, 372 events, snapshots 2026-11-30 to 2026-12-08.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |   ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|---------:|----------:|----------:|-----------:|
| market            | 1151 | 0.07424 |    0.23428 | 0.03816 |    nan       |  nan     | nan       |   nan     |        nan |
| gbm_residual (v2) | 1151 | 0.07638 |    0.2433  | 0.04697 |      0.00214 |   -3e-05 |   0.00417 |     0.054 |        372 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 146 bets, ROI -0.535, hit rate 0.151
- |edge| > 0.1: 5 bets, ROI 0.289, hit rate 0.400

### Saved after close

1 resolved, 0 pending, 0 void unique markets.
