"""Model predictions for every live snapshot -> data/live/predictions/<version>/YYYY-MM-DD.parquet.

Features for a snapshot taken at T use only price buckets closed by T (the price series is
re-fetched, then cut at T), and the model was trained only on events that closed before
splits.test_start, so these predictions are out-of-sample even when produced after the snapshot
date. Each model version keeps its own folder. Only markets within live.eval_hours_to_close of
their scheduled end are predicted (the horizon range the model was trained on). Existing
prediction files are never overwritten.

    python -m edgefinder.live.predict
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.data.build_dataset import event_start_dates, sibling_count
from edgefinder.features.market_info import category_from_tags
from edgefinder.features.price_path import price_features
from edgefinder.models import train
from edgefinder.sources.polymarket import PolymarketClient

log = logging.getLogger(__name__)


def fetch_series(cfg: dict[str, Any], token_ids: list[str]) -> dict[str, pd.DataFrame]:
    client = PolymarketClient.from_config(cfg)
    bucket = cfg["history"]["bucket_seconds"]

    def one(tok: str) -> pd.DataFrame:
        pts = client.get_price_history(tok, bucket)
        return pd.DataFrame(pts, columns=["timestamp", "price", "resolution_seconds"])

    with ThreadPoolExecutor(max_workers=cfg["history"]["workers"]) as pool:
        return dict(zip(token_ids, pool.map(one, token_ids), strict=True))


def snapshot_features(
    snap: pd.DataFrame, series: dict[str, pd.DataFrame], starts: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for m in snap.itertuples(index=False):
        t = m.snapshot_ts
        feats = price_features(series[m.token_id_yes], int(t.timestamp()), m.price_yes)
        if feats is None:
            continue
        hours = (m.end_date - t).total_seconds() / 3600
        rows.append({
            "snapshot_ts": t,
            "market_id": m.market_id,
            "event_id": m.event_id or f"m{m.market_id}",
            "question": m.question,
            "category": category_from_tags(m.tags),
            "end_date": m.end_date,
            "snapshot_price": m.price_yes,
            "volume": m.volume,
            **feats,
            "hours_to_close": hours,
            "market_age_days": (t - m.start_date).total_seconds() / 86400,
            "log_duration_days": float(
                np.log1p((m.end_date - m.start_date).total_seconds() / 86400)
            ),
            "n_siblings": sibling_count(starts, m.event_id, t),
            "neg_risk": float(m.neg_risk),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    live = cfg["live"]
    snap_dir = repo_path(live["snapshot_dir"])
    model = train.load()
    pred_dir = repo_path(live["predictions_dir"]) / str(model.version)
    pred_dir.mkdir(parents=True, exist_ok=True)
    # A snapshot taken before the training cutoff could share outcomes with the training data.
    cutoff = model.train_cutoff.strftime("%Y-%m-%d")
    todo = [
        f
        for f in sorted(snap_dir.glob("*.parquet"))
        if not (pred_dir / f.name).exists() and f.stem > cutoff
    ]
    log.info("model %s: %d snapshot files need predictions", model.version, len(todo))
    if not todo:
        return

    lo, hi = live["eval_hours_to_close"]

    def in_range(snap: pd.DataFrame) -> pd.DataFrame:
        hours = (snap["end_date"] - snap["snapshot_ts"]).dt.total_seconds() / 3600
        return snap[(hours >= lo) & (hours <= hi)]

    full = {f.name: pd.read_parquet(f) for f in todo}
    # Sibling counts come from every snapshotted market, not just the ones we predict.
    starts = event_start_dates(pd.concat(full.values()).drop_duplicates("market_id"))
    snaps = {name: in_range(snap) for name, snap in full.items()}
    tokens = sorted(pd.concat(snaps.values())["token_id_yes"].unique())
    log.info("fetching price history for %d tokens", len(tokens))
    series = fetch_series(cfg, tokens)

    for name, snap in snaps.items():
        feats = snapshot_features(snap, series, starts)
        feats["model_prob"] = model.predict(feats)
        feats["edge"] = feats["model_prob"] - feats["snapshot_price"]
        feats.to_parquet(pred_dir / name, index=False, compression="zstd")
        log.info("%s: %d predictions", name, len(feats))


if __name__ == "__main__":
    main()
