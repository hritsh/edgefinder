"""Per-market explanations of the residual GBM: why the model disagrees with the price.

LightGBM's pred_contrib splits each prediction's raw score (log-odds) into one additive term per
feature plus a constant (SHAP values for trees). For the residual model the market's own logit is
the starting point (init_score), so

    model logit = logit(price) + bias + sum(feature contributions)

and every contribution reads as "how far this feature pushed the model away from the market",
in log-odds. Positive pushes towards YES.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edgefinder.features.question_type import market_type
from edgefinder.models.gbm import ResidualGBM

BIAS = "bias"
# Plain-English names for the dashboard.
FEATURE_LABELS: dict[str, str] = {
    "price": "current price",
    "logit_price": "current price (log-odds)",
    "hours_to_close": "hours to close",
    "chg_1d": "price change, 1 day",
    "chg_3d": "price change, 3 days",
    "chg_7d": "price change, 7 days",
    "vol_7d": "volatility, 7 days",
    "min_7d": "7-day low",
    "max_7d": "7-day high",
    "range_7d": "7-day range",
    "frac_extreme": "time spent near 0 or 1",
    "frac_moved_7d": "how often the price moved",
    "market_type": "market type",
    "market_age_days": "market age",
    "log_duration_days": "market lifetime",
    "neg_risk": "neg-risk event",
    "category": "category",
    BIAS: "baseline correction",
}


def contributions(model: ResidualGBM, df: pd.DataFrame) -> pd.DataFrame:
    """One row per input row: each feature's log-odds contribution, plus `bias`.

    The columns sum to the model's raw correction to the market logit.
    """
    assert model.booster is not None, "fit or load the model first"
    contrib = model.booster.predict(
        model._matrix(df),
        pred_contrib=True,
        num_iteration=model.booster.best_iteration or None,
    )
    return pd.DataFrame(contrib, columns=[*model.features, BIAS], index=df.index)


def top_reasons(contrib_row: pd.Series, row: pd.Series, k: int = 5) -> pd.DataFrame:
    """The k largest contributions for one market, with readable names and feature values."""
    feats = contrib_row.drop(BIAS)
    top = feats.reindex(feats.abs().sort_values(ascending=False).index[:k])
    # market_type isn't stored in prediction files; the model derives it from the question.
    values = [
        market_type(row.get("question")) if f == "market_type" else row.get(f, np.nan)
        for f in top.index
    ]
    return pd.DataFrame({
        "feature": [FEATURE_LABELS.get(f, f) for f in top.index],
        "value": [v if isinstance(v, str) else f"{v:.3g}" for v in values],
        "push (log-odds)": top.to_numpy(),
    })
