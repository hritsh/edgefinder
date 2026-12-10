# Results on test split

Train rows: 297746, eval rows: 94294, eval events: 10336

brier_diff = model - market (negative is better); 95% CI and p-value from 1000 event-level bootstrap resamples. ROI assumes a 0.02/share spread+fee haircut.

| model                                            |     n |   brier |   log_loss |     ece |   brier_diff |    ci_low |   ci_high |   p_value |   n_events |   bets@0.05 |   roi@0.05 |   bets@0.1 |   roi@0.1 |
|:-------------------------------------------------|------:|--------:|-----------:|--------:|-------------:|----------:|----------:|----------:|-----------:|------------:|-----------:|-----------:|----------:|
| market                                           | 94294 | 0.19041 |    0.55229 | 0.02982 |    nan       | nan       | nan       |   nan     |        nan |         nan |  nan       |        nan | nan       |
| logreg                                           | 94294 | 0.18996 |    0.55093 | 0.02494 |     -0.00045 |  -0.00052 |  -0.00037 |     0.001 |      10336 |           0 |  nan       |          0 | nan       |
| gbm_residual+price_now                           | 94294 | 0.18914 |    0.54855 | 0.01557 |     -0.00127 |  -0.00156 |  -0.00097 |     0.001 |      10336 |        3349 |    0.33303 |        168 |   0.42596 |
| gbm_residual+price_now+path                      | 94294 | 0.18841 |    0.54642 | 0.01103 |     -0.002   |  -0.00231 |  -0.00166 |     0.001 |      10336 |       12373 |    0.35621 |        773 |   0.49985 |
| gbm_residual+price_now+path+activity             | 94294 | 0.18846 |    0.54633 | 0.01134 |     -0.00194 |  -0.00227 |  -0.0016  |     0.001 |      10336 |       12932 |    0.38744 |        980 |   0.5139  |
| gbm_residual+price_now+path+activity+type        | 94294 | 0.18777 |    0.54429 | 0.01224 |     -0.00264 |  -0.00316 |  -0.00213 |     0.001 |      10336 |       18871 |    0.33368 |       3907 |   0.50617 |
| gbm_residual+price_now+path+activity+type+market | 94294 | 0.18778 |    0.54424 | 0.01391 |     -0.00263 |  -0.00313 |  -0.00212 |     0.001 |      10336 |       16934 |    0.34354 |       2774 |   0.51531 |
| gbm_scratch+all                                  | 94294 | 0.18776 |    0.54433 | 0.01473 |     -0.00264 |  -0.00317 |  -0.00213 |     0.001 |      10336 |       17450 |    0.29905 |       2217 |   0.4873  |
| gbm_residual+price_now+path+activity+type+text4  | 94294 | 0.18807 |    0.54528 | 0.01387 |     -0.00234 |  -0.00281 |  -0.00188 |     0.001 |      10336 |       15761 |    0.33403 |       2122 |   0.37708 |
| mlp_residual+price_now+path+activity+type        | 94294 | 0.18806 |    0.54522 | 0.01014 |     -0.00235 |  -0.00293 |  -0.00177 |     0.001 |      10336 |       21413 |    0.29314 |       6639 |   0.43942 |
| mlp_residual+price_now+path+activity+type+text   | 94294 | 0.1906  |    0.55225 | 0.02346 |      0.00019 |  -0.00059 |   0.00092 |     0.644 |      10336 |       28364 |    0.11608 |       7884 |   0.21986 |

Paired tests (brier_diff = first - second, event bootstrap):

- gbm_residual+price_now+path+activity+type vs gbm_residual+price_now+path+activity: -0.00069 [-0.00107, -0.00031], p = 0.001
- gbm_residual+price_now+path+activity+type+text4 vs gbm_residual+price_now+path+activity+type: +0.00030 [+0.00007, +0.00052], p = 0.004
- mlp_residual+price_now+path+activity+type+text vs mlp_residual+price_now+path+activity+type: +0.00255 [+0.00199, +0.00309], p = 0.001
