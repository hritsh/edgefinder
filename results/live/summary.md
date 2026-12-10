# Live forward test (test set 2)

Prospective predictions were committed on the UTC snapshot day. Scoring requires a recorded close after the commit. Backfilled files were committed on a later UTC day. Coverage counts distinct predicted markets within each group. A market can appear in multiple groups.

## Model v1

### Backfilled

1,538 resolved, 49 pending, 6 void unique markets.

3938 (market, snapshot) rows, 1538 markets, 924 events, snapshots 2026-11-10 to 2026-11-25.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 3938 | 0.06412 |    0.22171 | 0.05942 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v1) | 3938 | 0.06715 |    0.2308  | 0.06596 |      0.00304 |   0.00222 |   0.00389 |     0.001 |        924 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 276 bets, ROI -0.605, hit rate 0.159
- |edge| > 0.1: 18 bets, ROI -0.155, hit rate 0.444

### Prospective

721 resolved, 56 pending, 1 void unique markets.

2106 (market, snapshot) rows, 721 markets, 365 events, snapshots 2026-11-26 to 2026-11-29.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 2106 | 0.0505  |    0.17183 | 0.03469 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v1) | 2106 | 0.05234 |    0.17745 | 0.04143 |      0.00184 |   0.00086 |   0.00293 |     0.001 |        365 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 208 bets, ROI -0.592, hit rate 0.139
- |edge| > 0.1: 8 bets, ROI -0.097, hit rate 0.500

## Model v2

### Backfilled

1,753 resolved, 57 pending, 7 void unique markets.

6046 (market, snapshot) rows, 1753 markets, 1050 events, snapshots 2026-11-10 to 2026-11-29.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |   ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|---------:|----------:|----------:|-----------:|
| market            | 6046 | 0.05942 |    0.20444 | 0.04585 |     nan      | nan      | nan       |   nan     |        nan |
| gbm_residual (v2) | 6046 | 0.06212 |    0.21282 | 0.05535 |       0.0027 |   0.0017 |   0.00367 |     0.001 |       1050 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 584 bets, ROI -0.504, hit rate 0.205
- |edge| > 0.1: 48 bets, ROI -0.154, hit rate 0.417

### Prospective

816 resolved, 231 pending, 4 void unique markets.

1638 (market, snapshot) rows, 816 markets, 437 events, snapshots 2026-11-30 to 2026-12-09.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 1638 | 0.07615 |    0.24582 | 0.04176 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v2) | 1638 | 0.07871 |    0.2552  | 0.0552  |      0.00255 |   0.00071 |   0.00426 |     0.002 |        437 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 205 bets, ROI -0.546, hit rate 0.146
- |edge| > 0.1: 12 bets, ROI 0.027, hit rate 0.417

### Saved after close

1 resolved, 0 pending, 0 void unique markets.


## Model v2-deploy

### Backfilled

1,161 resolved, 205 pending, 4 void unique markets.

3201 (market, snapshot) rows, 1161 markets, 639 events, snapshots 2026-11-27 to 2026-12-09.

| model                    |    n |   brier |   log_loss |     ece |   brier_diff |   ci_low |   ci_high |   p_value |   n_events |
|:-------------------------|-----:|--------:|-----------:|--------:|-------------:|---------:|----------:|----------:|-----------:|
| market                   | 3201 | 0.06264 |    0.2062  | 0.03574 |    nan       | nan      | nan       |   nan     |        nan |
| gbm_residual (v2-deploy) | 3201 | 0.06349 |    0.20999 | 0.03862 |      0.00085 |  -0.0001 |   0.00179 |     0.098 |        639 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 231 bets, ROI -0.128, hit rate 0.381
- |edge| > 0.1: 33 bets, ROI -0.015, hit rate 0.545

### Prospective

0 resolved, 197 pending, 0 void unique markets.
