# Live forward test (test set 2)

2751 (market, snapshot) rows, 968 markets, 653 events, snapshots 2026-11-10 to 2026-11-25.

| model        |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:-------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| market       | 2751 | 0.06703 |    0.23077 | 0.06666 |    nan       | nan       | nan       |   nan     |        nan |
| gbm_residual | 2751 | 0.07009 |    0.24048 | 0.07477 |      0.00306 |   0.00218 |   0.00399 |     0.001 |        653 |

Backtest (model vs snapshot price):

- |edge| > 0.05: 164 bets, ROI -0.633, hit rate 0.165
- |edge| > 0.1: 6 bets, ROI -0.167, hit rate 0.500
