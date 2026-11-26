"""Baseline 0 (market price) and baseline 1 (logistic recalibration of the price)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from edgefinder.features.price_path import logit


class MarketPrice:
    """p = market price. The bar every other model has to beat."""

    name = "market"

    def fit(self, df: pd.DataFrame) -> MarketPrice:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(df["price"].to_numpy(dtype=float), 0.0, 1.0)


class LogisticRecalibration:
    """Logistic regression on logit(price), log hours-to-close and their interaction.

    Learns a smooth reshaping of the price curve (e.g. longshot bias) that can depend on horizon.
    """

    name = "logreg"

    def __init__(self, C: float = 1.0) -> None:
        self.model = LogisticRegression(C=C, max_iter=1000)

    @staticmethod
    def _design(df: pd.DataFrame) -> np.ndarray:
        lp = logit(df["price"].to_numpy(dtype=float))
        lh = np.log(df["hours_to_close"].to_numpy(dtype=float))
        return np.column_stack([lp, lh, lp * lh])

    def fit(self, df: pd.DataFrame) -> LogisticRecalibration:
        self.model.fit(self._design(df), df["label"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._design(df))[:, 1]
