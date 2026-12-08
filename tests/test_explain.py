import numpy as np
import pandas as pd

from edgefinder.features.price_path import logit
from edgefinder.live.explain import BIAS, contributions, top_reasons
from edgefinder.models.gbm import ResidualGBM, sigmoid

FEATURES = ["price", "logit_price", "hours_to_close", "chg_1d", "market_type"]


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    price = rng.uniform(0.05, 0.95, n)
    questions = rng.choice(["Exact Score: Any Other Score?", "Spread: Arsenal (-1.5)", "Rain?"], n)
    chg = rng.normal(0, 0.1, n)
    # The label depends on recent momentum, so the trees have something to learn.
    label = (rng.uniform(size=n) < np.clip(price + chg, 0.01, 0.99)).astype(int)
    return pd.DataFrame({
        "price": price,
        "logit_price": logit(price),
        "hours_to_close": rng.uniform(12, 192, n),
        "chg_1d": chg,
        "question": questions,
        "label": label,
    })


def _model() -> ResidualGBM:
    params = {"min_child_samples": 20, "num_leaves": 7}
    return ResidualGBM(FEATURES, params=params, num_boost_round=50).fit(_frame(2000, 0))


def test_contributions_reconstruct_prediction():
    model, df = _model(), _frame(200, 1)
    contrib = contributions(model, df)
    assert list(contrib.columns) == [*FEATURES, BIAS]
    rebuilt = sigmoid(logit(df["price"].to_numpy()) + contrib.sum(axis=1).to_numpy())
    np.testing.assert_allclose(rebuilt, model.predict(df), atol=1e-9)


def test_top_reasons_sorted_and_labelled():
    model, df = _model(), _frame(50, 2)
    contrib = contributions(model, df)
    reasons = top_reasons(contrib.iloc[0], df.iloc[0], k=3)
    assert len(reasons) == 3
    pushes = reasons["push (log-odds)"].abs().to_numpy()
    assert (np.diff(pushes) <= 0).all()
    assert BIAS not in reasons["feature"].to_list()
    if "market type" in reasons["feature"].to_list():
        value = reasons.loc[reasons["feature"] == "market type", "value"].item()
        assert value in {"exact_score_other", "spread", "other"}
