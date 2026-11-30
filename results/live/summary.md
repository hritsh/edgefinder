# Live forward test (test set 2)

## Model v1

3579 (market, snapshot) rows, 1208 markets, 819 events, snapshots 2026-11-10 to 2026-11-29.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 3579 | 0.07552 |    0.25426 | 0.06081 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v1) | 3579 | 0.07877 |    0.2644  | 0.06973 |      0.00325 |   0.00237 |   0.00417 |     0.001 |        819 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 313 bets, ROI -0.618, hit rate 0.141
- |edge| > 0.1: 10 bets, ROI -0.276, hit rate 0.400

## Model v2

3581 (market, snapshot) rows, 1210 markets, 821 events, snapshots 2026-11-10 to 2026-11-29.

| model             |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market            | 3581 | 0.07559 |    0.25442 | 0.0606  |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual (v2) | 3581 | 0.07883 |    0.26512 | 0.07224 |      0.00323 |   0.00184 |   0.00451 |     0.001 |        821 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 369 bets, ROI -0.470, hit rate 0.225
- |edge| > 0.1: 26 bets, ROI -0.033, hit rate 0.462
