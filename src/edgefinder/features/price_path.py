"""Point-in-time price-path features.

Every feature for prediction time T uses only price points whose bucket has fully closed by T
(timestamp + resolution_seconds <= T). Settlement points (resolution_seconds == 0) are always
dropped: they are the label, not an observation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400
EXTREME = 0.05  # "near 0 or 1" band

PRICE_FEATURES = [
    "price", "logit_price", "chg_1d", "chg_3d", "chg_7d", "vol_7d", "min_7d", "max_7d",
    "range_7d", "frac_extreme", "frac_moved_7d", "n_points_7d", "hours_since_last_point",
]


def observable(series: pd.DataFrame, t: int) -> pd.DataFrame:
    """Rows of one market's series visible at epoch-seconds `t`, oldest first."""
    s = series[series["resolution_seconds"] > 0]
    return s[s["timestamp"] + s["resolution_seconds"] <= t]


def logit(p: np.ndarray | float, eps: float = 0.01) -> np.ndarray | float:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def price_features(series: pd.DataFrame, t: int) -> dict[str, float] | None:
    """Features at time `t` from one market's price series. None if nothing is observable yet."""
    s = observable(series, t)
    if s.empty:
        return None
    ts = s["timestamp"].to_numpy()
    px = s["price"].to_numpy(dtype=float)
    price = px[-1]

    def price_at(lag_s: int) -> float:
        idx = np.searchsorted(ts, t - lag_s, side="right") - 1
        return px[idx] if idx >= 0 else px[0]

    window = px[ts >= t - 7 * DAY]
    if window.size == 0:
        window = px[-1:]
    moves = np.diff(window)
    return {
        "price": price,
        "logit_price": float(logit(price)),
        "chg_1d": price - price_at(DAY),
        "chg_3d": price - price_at(3 * DAY),
        "chg_7d": price - price_at(7 * DAY),
        "vol_7d": float(moves.std()) if moves.size > 1 else 0.0,
        "min_7d": float(window.min()),
        "max_7d": float(window.max()),
        "range_7d": float(window.max() - window.min()),
        "frac_extreme": float(np.mean((px < EXTREME) | (px > 1 - EXTREME))),
        "frac_moved_7d": float(np.mean(moves != 0)) if moves.size else 0.0,
        "n_points_7d": float(window.size),
        "hours_since_last_point": (t - ts[-1]) / 3600,
    }
