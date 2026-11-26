# Results on val split

Train rows: 233725, eval rows: 64021, eval events: 7427

brier_diff = model - market (negative is better); 95% CI and p-value from 1000 event-level bootstrap resamples. ROI assumes a 0.02/share spread+fee haircut.

| model                                       |     n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |   bets@0.05 |   roi@0.05 |   bets@0.1 |   roi@0.1 |
|:--------------------------------------------|------:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|------------:|-----------:|-----------:|----------:|
| market                                      | 64021 | 0.19144 |    0.55515 | 0.03415 |    nan       | nan       | nan       |   nan     |        nan |         nan |  nan       |        nan | nan       |
| logreg                                      | 64021 | 0.19146 |    0.55507 | 0.032   |      2e-05   |  -1e-05   |   5e-05   |     0.146 |       7427 |           0 |  nan       |          0 | nan       |
| gbm_residual+price_now                      | 64021 | 0.19053 |    0.55247 | 0.02295 |     -0.00091 |  -0.00117 |  -0.00065 |     0.001 |       7427 |        1496 |    0.13514 |         16 |   0.8315  |
| gbm_residual+price_now+path                 | 64021 | 0.19014 |    0.55147 | 0.02116 |     -0.0013  |  -0.00155 |  -0.00105 |     0.001 |       7427 |        4171 |    0.18631 |        104 |   0.2212  |
| gbm_residual+price_now+path+activity        | 64021 | 0.19012 |    0.55135 | 0.02158 |     -0.00132 |  -0.00157 |  -0.00106 |     0.001 |       7427 |        4582 |    0.14163 |         96 |   0.25039 |
| gbm_residual+price_now+path+activity+market | 64021 | 0.19053 |    0.55285 | 0.02488 |     -0.00091 |  -0.00116 |  -0.00068 |     0.001 |       7427 |        4302 |    0.1162  |        317 |  -0.07906 |
| gbm_scratch+all                             | 64021 | 0.19027 |    0.55218 | 0.02614 |     -0.00117 |  -0.00144 |  -0.00091 |     0.001 |       7427 |        4441 |    0.1019  |        360 |   0.01145 |
