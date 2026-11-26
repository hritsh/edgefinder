"""Scoring rules, calibration, event-level bootstrap and a simple betting backtest."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-6


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "p": p, "y": y})
    out = df.groupby("bin").agg(mean_pred=("p", "mean"), frac_yes=("y", "mean"), n=("y", "size"))
    return out.reset_index()


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    t = calibration_table(p, y, n_bins)
    return float(np.sum(t["n"] * (t["mean_pred"] - t["frac_yes"]).abs()) / len(p))


def bootstrap_diff(
    df: pd.DataFrame,
    p_model: np.ndarray,
    p_base: np.ndarray,
    n_boot: int = 1000,
    seed: int = 441,
) -> dict[str, float]:
    """Paired Brier difference (model - base) with a bootstrap CI resampled by event.

    Negative = model better. Resampling whole events respects the correlation between sibling
    markets (and between horizons of one market). p_value is the two-sided bootstrap p-value.
    """
    y = df["label"].to_numpy(dtype=float)
    d = (p_model - y) ** 2 - (p_base - y) ** 2
    codes, _ = pd.factorize(df["event_id"])
    sums = np.bincount(codes, weights=d)
    counts = np.bincount(codes)
    rng = np.random.default_rng(seed)
    n_events = len(sums)
    idx = rng.integers(0, n_events, size=(n_boot, n_events))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    mean = float(d.mean())
    p_value = min(1.0, 2 * min((boot >= 0).mean(), (boot <= 0).mean()))
    return {
        "brier_diff": mean,
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_value": float(max(p_value, 1 / n_boot)),  # resolution is limited by n_boot
        "n_events": n_events,
    }


def backtest(
    price: np.ndarray, p_model: np.ndarray, y: np.ndarray, threshold: float, cost: float
) -> dict[str, Any]:
    """Bet $1 of cost basis on the side the model favors whenever |edge| > threshold.

    Buying YES costs price + cost per share and pays y; buying NO costs (1 - price) + cost and
    pays 1 - y. `cost` is a flat per-share haircut for spread and fees.
    """
    edge = p_model - price
    yes, no = edge > threshold, edge < -threshold
    buy_price = np.where(yes, price + cost, 1 - price + cost)
    payout = np.where(yes, y, 1 - y)
    bet = (yes | no) & (buy_price < 1)
    if not bet.any():
        return {"n_bets": 0, "roi": float("nan"), "hit_rate": float("nan")}
    shares = 1 / buy_price[bet]
    profit = shares * payout[bet] - 1
    return {
        "n_bets": int(bet.sum()),
        "roi": float(profit.mean()),
        "hit_rate": float(payout[bet].mean()),
    }


def score(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {"n": len(y), "brier": brier(p, y), "log_loss": log_loss(p, y), "ece": ece(p, y)}
