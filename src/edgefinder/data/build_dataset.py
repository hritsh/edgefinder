"""Build the point-in-time modeling table from the raw historical pull.

One row per (market, horizon). The nominal prediction time is scheduled end_date - horizon; T is
then moved back to when the latest price bucket before it closed, so the price at T is fresh
rather than up to 12 hours stale. A row exists only if the market was still open at T
(closed_time > T), had started, and had at least one fully observed price point by T.
Early-resolving markets therefore drop out at long horizons, exactly as they would for a live
user.

    python -m edgefinder.data.build_dataset   # -> data/processed/dataset.parquet
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.features.market_info import category_from_tags
from edgefinder.features.price_path import last_close_time, price_features

log = logging.getLogger(__name__)

META_FEATURES = ["hours_to_close", "market_age_days", "log_duration_days", "n_siblings", "neg_risk"]


def load_prices(raw_dir) -> pd.DataFrame:
    files = sorted((raw_dir / "prices").glob("part-*.parquet"))
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].astype("int64")
    df["resolution_seconds"] = df["resolution_seconds"].astype("int64")
    return df.sort_values(["market_id", "timestamp"], kind="stable")


def event_start_dates(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Sorted market start times (epoch ns) per event, for point-in-time sibling counts."""
    starts = meta.dropna(subset=["event_id"]).groupby("event_id")["start_date"]
    return {e: np.sort(s.to_numpy(dtype="datetime64[ns]").astype("int64")) for e, s in starts}


def sibling_count(starts: dict[str, np.ndarray], event_id: str | None, t: pd.Timestamp) -> int:
    """Markets in the same event that already existed at T (including this one)."""
    if event_id is None or event_id not in starts:
        return 1
    return max(int(np.searchsorted(starts[event_id], t.value, side="right")), 1)


def rows_for_market(
    m: Any, series: pd.DataFrame, horizons_h: list[int], starts: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    rows = []
    for h in horizons_h:
        nominal = int((m.end_date - pd.Timedelta(hours=h)).timestamp())
        t_s = last_close_time(series, nominal)
        if t_s is None:
            continue
        t = pd.Timestamp(t_s, unit="s", tz="UTC")
        if not (m.start_date < t < m.closed_time):
            continue
        feats = price_features(series, t_s)
        duration_days = (m.end_date - m.start_date).total_seconds() / 86400
        rows.append({
            "market_id": m.market_id,
            "event_id": m.event_id if m.event_id is not None else f"m{m.market_id}",
            "question": m.question,
            "category": category_from_tags(m.tags),
            "horizon_h": h,
            "pred_time": t,
            "end_date": m.end_date,
            "closed_time": m.closed_time,
            **feats,
            "hours_to_close": (m.end_date - t).total_seconds() / 3600,
            "market_age_days": (t - m.start_date).total_seconds() / 86400,
            "log_duration_days": float(np.log1p(duration_days)),
            "n_siblings": sibling_count(starts, m.event_id, t),
            "neg_risk": float(m.neg_risk),
            "volume": m.volume,
            "label": int(m.outcome),
        })
    return rows


def build(cfg: dict[str, Any]) -> pd.DataFrame:
    raw_dir = repo_path(cfg["history"]["raw_dir"])
    meta = pd.read_parquet(raw_dir / "markets.parquet")
    prices = load_prices(raw_dir)
    groups = dict(tuple(prices.groupby("market_id", sort=False)))
    log.info("%d markets, %d with price history", len(meta), len(groups))

    starts = event_start_dates(meta)
    rows: list[dict[str, Any]] = []
    for i, m in enumerate(meta.itertuples(index=False)):
        series = groups.get(m.market_id)
        if series is not None:
            rows.extend(rows_for_market(m, series, cfg["horizons_hours"], starts))
        if (i + 1) % 10000 == 0:
            log.info("built %d / %d markets", i + 1, len(meta))
    df = pd.DataFrame(rows)
    log.info("dataset: %d rows from %d markets", len(df), df["market_id"].nunique())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    df = build(cfg)
    out = repo_path(cfg["dataset"]["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
