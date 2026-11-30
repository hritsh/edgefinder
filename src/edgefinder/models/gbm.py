"""Gradient-boosted trees that learn a correction to the market's log-odds.

With residual=True the market logit is passed as LightGBM's init_score, so the trees start from
the market's own forecast and only model where it is wrong. residual=False is the ablation that
learns from scratch (with the price still available as a feature).
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from edgefinder.features.market_info import CATEGORIES
from edgefinder.features.price_path import logit
from edgefinder.features.question_type import market_types

# Cumulative ablation order: each group is added on top of the previous ones.
FEATURE_GROUPS: dict[str, list[str]] = {
    "price_now": ["price", "logit_price", "hours_to_close"],
    "path": ["chg_1d", "chg_3d", "chg_7d", "vol_7d", "min_7d", "max_7d", "range_7d",
             "frac_extreme"],
    # Trading-activity proxy from the price series (no point-in-time volume source yet).
    "activity": ["frac_moved_7d"],
    # Template family of the question (exact score, spread, price level, ...), fixed at creation.
    "type": ["market_type"],
    # n_siblings is deliberately left out: historical counts come from markets whose *final*
    # volume passed the filter, while live counts only see siblings that pass it so far (median
    # 4 vs 1), and that mismatch made the model badly miscalibrated on the live set.
    "market": ["market_age_days", "log_duration_days", "neg_risk", "category"],
}
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "verbose": -1,
    "seed": 441,
}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class ResidualGBM:
    early_stopping = True  # fit(train, val) uses val for early stopping

    def __init__(
        self,
        features: list[str] | None = None,
        residual: bool = True,
        params: dict[str, Any] | None = None,
        num_boost_round: int = 2000,
        early_stopping_rounds: int = 100,
        name: str | None = None,
    ) -> None:
        self.features = features or ALL_FEATURES
        self.residual = residual
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.name = name or ("gbm_residual" if residual else "gbm_scratch")
        self.booster: lgb.Booster | None = None
        self.version: str | None = None
        self.train_cutoff: pd.Timestamp | None = None

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[[f for f in self.features if f != "market_type"]].copy()
        if "market_type" in self.features:
            X["market_type"] = market_types(df["question"])
            X = X[self.features]
        if "category" in X:
            X["category"] = pd.Categorical(X["category"], categories=CATEGORIES)
        return X

    def _init(self, df: pd.DataFrame) -> np.ndarray | None:
        return logit(df["price"].to_numpy(dtype=float)) if self.residual else None

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> ResidualGBM:
        dtrain = lgb.Dataset(self._matrix(train), train["label"], init_score=self._init(train))
        valid_sets, callbacks = [], []
        if val is not None and self.early_stopping_rounds:
            dval = lgb.Dataset(
                self._matrix(val), val["label"], init_score=self._init(val), reference=dtrain
            )
            valid_sets = [dval]
            callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
        self.booster = lgb.train(
            self.params, dtrain, self.num_boost_round, valid_sets=valid_sets, callbacks=callbacks
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.booster is not None, "fit first"
        raw = self.booster.predict(
            self._matrix(df), raw_score=True, num_iteration=self.booster.best_iteration or None
        )
        init = self._init(df)
        return sigmoid(raw + init if init is not None else raw)

    def feature_importance(self) -> pd.Series:
        assert self.booster is not None
        gain = self.booster.feature_importance("gain")
        return pd.Series(gain, index=self.booster.feature_name()).sort_values(ascending=False)
