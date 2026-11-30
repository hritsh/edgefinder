# Results on val split

Train rows: 233725, eval rows: 64021, eval events: 7427

brier_diff = model - market (negative is better); 95% CI and p-value from 1000 event-level bootstrap resamples. ROI assumes a 0.02/share spread+fee haircut.

| model                                            |     n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |   bets@0.05 |   roi@0.05 |   bets@0.1 |   roi@0.1 |
|:-------------------------------------------------|------:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|------------:|-----------:|-----------:|----------:|
| market                                           | 64021 | 0.19144 |    0.55515 | 0.03415 |    nan       | nan       | nan       |   nan     |        nan |         nan |  nan       |        nan | nan       |
| logreg                                           | 64021 | 0.19146 |    0.55507 | 0.032   |      2e-05   |  -1e-05   |   5e-05   |     0.146 |       7427 |           0 |  nan       |          0 | nan       |
| gbm_residual+price_now                           | 64021 | 0.19053 |    0.55247 | 0.02295 |     -0.00091 |  -0.00117 |  -0.00065 |     0.001 |       7427 |        1496 |    0.13514 |         16 |   0.8315  |
| gbm_residual+price_now+path                      | 64021 | 0.19014 |    0.55147 | 0.02116 |     -0.0013  |  -0.00155 |  -0.00105 |     0.001 |       7427 |        4171 |    0.18631 |        104 |   0.2212  |
| gbm_residual+price_now+path+activity             | 64021 | 0.19012 |    0.55135 | 0.02158 |     -0.00132 |  -0.00157 |  -0.00106 |     0.001 |       7427 |        4582 |    0.14163 |         96 |   0.25039 |
| gbm_residual+price_now+path+activity+type        | 64021 | 0.18915 |    0.54923 | 0.01978 |     -0.00229 |  -0.00273 |  -0.00189 |     0.001 |       7427 |        9306 |    0.28676 |       1062 |   0.4189  |
| gbm_residual+price_now+path+activity+type+market | 64021 | 0.18962 |    0.55069 | 0.02128 |     -0.00182 |  -0.00223 |  -0.00146 |     0.001 |       7427 |        6978 |    0.24143 |        945 |   0.43812 |
| gbm_scratch+all                                  | 64021 | 0.18943 |    0.55004 | 0.02046 |     -0.00201 |  -0.00244 |  -0.00162 |     0.001 |       7427 |        7688 |    0.26477 |       1079 |   0.34674 |
| gbm_residual+price_now+path+activity+type+text4  | 64021 | 0.18936 |    0.54986 | 0.01712 |     -0.00208 |  -0.00266 |  -0.0015  |     0.001 |       7427 |       12765 |    0.22056 |       2559 |   0.35524 |
| mlp_residual+price_now+path+activity+type        | 64021 | 0.18983 |    0.551   | 0.02196 |     -0.00161 |  -0.00199 |  -0.00125 |     0.001 |       7427 |        8031 |    0.26165 |         41 |   0.37033 |
| mlp_residual+price_now+path+activity+type+text   | 64021 | 0.19038 |    0.55367 | 0.0294  |     -0.00106 |  -0.00168 |  -0.00046 |     0.001 |       7427 |       14563 |    0.13722 |       1057 |   0.40035 |

Paired tests (brier_diff = first - second, event bootstrap):

- gbm_residual+price_now+path+activity+type vs gbm_residual+price_now+path+activity: -0.00097 [-0.00130, -0.00067], p = 0.001
- gbm_residual+price_now+path+activity+type+text4 vs gbm_residual+price_now+path+activity+type: +0.00021 [-0.00014, +0.00061], p = 0.238
- mlp_residual+price_now+path+activity+type+text vs mlp_residual+price_now+path+activity+type: +0.00055 [+0.00013, +0.00098], p = 0.008
