# Cross-platform test: frozen Polymarket model on Kalshi

1254 (market, horizon) rows, 575 markets, 383 events, 27 series; markets closed 2026-09-28 to 2026-12-08 (model trained on Polymarket events closing before 2026-09-26).

brier_diff = model - Kalshi price (negative is better); 95% CI and p-value from 1000 event-level bootstrap resamples.

| model                     |    n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |
|:--------------------------|-----:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|
| Kalshi price              | 1254 | 0.14923 |    0.43357 | 0.04529 |     nan      | nan       | nan       |   nan     |        nan |
| gbm_residual (v2, frozen) | 1254 | 0.14863 |    0.43032 | 0.02741 |      -0.0006 |  -0.00243 |   0.00129 |     0.528 |        383 |

## By category

| kalshi_category        |   n |   n_events |   yes_rate |   brier_market |   brier_model |   brier_diff |    ci_low |   ci_high |   p_value |
|:-----------------------|----:|-----------:|-----------:|---------------:|--------------:|-------------:|----------:|----------:|----------:|
| Sports                 | 842 |        336 |    0.50238 |        0.19903 |       0.19666 |     -0.00237 |  -0.00484 |  -6e-05   |     0.046 |
| Entertainment          | 241 |         30 |    0.58506 |        0.06607 |       0.06828 |      0.00222 |   0.0001  |   0.00466 |     0.042 |
| Economics              | 119 |          4 |    0.67227 |        0.02358 |       0.02554 |      0.00196 | nan       | nan       |   nan     |
| Science and Technology |  24 |          5 |    0.5     |        0.00109 |       0.00128 |      0.00019 | nan       | nan       |   nan     |
| Mentions               |   9 |          1 |    1       |        0.08681 |       0.13957 |      0.05276 | nan       | nan       |   nan     |
| Elections              |   7 |          3 |    0.57143 |        0.00083 |       0.00058 |     -0.00025 | nan       | nan       |   nan     |
| Crypto                 |   6 |          2 |    0       |        0.00258 |       0.00236 |     -0.00022 | nan       | nan       |   nan     |
| Politics               |   6 |          2 |    0       |        0.00025 |       0.00016 |     -9e-05   | nan       | nan       |   nan     |

## By horizon

|   horizon_h |   n |   n_events |   yes_rate |   brier_market |   brier_model |   brier_diff |   ci_low |   ci_high |   p_value |
|------------:|----:|-----------:|-----------:|---------------:|--------------:|-------------:|---------:|----------:|----------:|
|          24 | 562 |        373 |    0.52847 |        0.16185 |       0.16082 |     -0.00103 | -0.00316 |   0.00092 |     0.32  |
|          72 | 441 |        272 |    0.52381 |        0.14868 |       0.14898 |      0.00029 | -0.00244 |   0.00267 |     0.822 |
|         168 | 251 |        127 |    0.56175 |        0.12195 |       0.12075 |     -0.0012  | -0.0051  |   0.00256 |     0.564 |

## By market type

| market_type   |   n |   n_events |   yes_rate |   brier_market |   brier_model |   brier_diff |    ci_low |   ci_high |   p_value |
|:--------------|----:|-----------:|-----------:|---------------:|--------------:|-------------:|----------:|----------:|----------:|
| other         | 850 |        336 |    0.49176 |        0.19971 |       0.19737 |     -0.00234 |  -0.00488 |   7e-05   |     0.064 |
| price_level   | 353 |         33 |    0.61756 |        0.04263 |       0.04475 |      0.00212 |   0.00041 |   0.00409 |     0.01  |
| win           |  36 |         11 |    0.58333 |        0.04306 |       0.0435  |      0.00045 | nan       | nan       |   nan     |
| mention       |   9 |          1 |    1       |        0.08681 |       0.13957 |      0.05276 | nan       | nan       |   nan     |
| election      |   6 |          2 |    0.5     |        0.00015 |       0.00017 |      2e-05   | nan       | nan       |   nan     |
