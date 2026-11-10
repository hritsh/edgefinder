"""Daily snapshot of open binary markets -> data/live/snapshots/YYYY-MM-DD.parquet.

Snapshots are the frozen inputs for the live forward test set, so an existing day's file is
never overwritten unless --overwrite is passed.

    python -m edgefinder.live.snapshot [--overwrite] [--limit N]
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.sources.polymarket import PolymarketClient, parse_json_list

log = logging.getLogger(__name__)


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_ts(value: Any) -> pd.Timestamp | None:
    if not value:
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def market_to_row(m: dict[str, Any], snapshot_ts: pd.Timestamp) -> dict[str, Any] | None:
    """Flatten one Gamma market into a snapshot row. Returns None for non-binary markets.

    Outcome 0 is treated as "YES" (for sports-style markets it's the first listed team).
    """
    outcomes = parse_json_list(m.get("outcomes"))
    prices = parse_json_list(m.get("outcomePrices"))
    tokens = parse_json_list(m.get("clobTokenIds"))
    if len(outcomes) != 2 or len(prices) != 2 or len(tokens) != 2:
        return None

    events = m.get("events") or [{}]
    tags = m.get("tags") or []
    return {
        "snapshot_ts": snapshot_ts,
        "platform": "polymarket",
        "market_id": str(m["id"]),
        "condition_id": m.get("conditionId"),
        "event_id": str(events[0].get("id")) if events[0].get("id") is not None else None,
        "event_title": events[0].get("title"),
        "slug": m.get("slug"),
        "question": m.get("question"),
        "outcome_yes": outcomes[0],
        "outcome_no": outcomes[1],
        "token_id_yes": str(tokens[0]),
        "token_id_no": str(tokens[1]),
        "tags": "|".join(t["slug"] for t in tags if t.get("slug")),
        "neg_risk": bool(m.get("negRisk")),
        "start_date": _to_ts(m.get("startDate") or m.get("createdAt")),
        "end_date": _to_ts(m.get("endDate")),
        "price_yes": _to_float(prices[0]),
        "best_bid": _to_float(m.get("bestBid")),
        "best_ask": _to_float(m.get("bestAsk")),
        "last_trade_price": _to_float(m.get("lastTradePrice")),
        "volume": _to_float(m.get("volumeNum") or m.get("volume")),
        "volume_24h": _to_float(m.get("volume24hr")),
        "liquidity": _to_float(m.get("liquidityNum") or m.get("liquidity")),
    }


def apply_filters(df: pd.DataFrame, filters: dict[str, Any], now: pd.Timestamp) -> pd.DataFrame:
    lifetime_days = (df["end_date"] - df["start_date"]).dt.total_seconds() / 86400
    keep = (
        (df["volume"] >= filters["min_volume_usd"])
        & (df["liquidity"] >= filters["min_liquidity_usd"])
        & (lifetime_days >= filters["min_lifetime_days"])
        & (df["end_date"] > now)
        & (df["end_date"] <= now + pd.Timedelta(days=filters["max_days_to_close"]))
        & df["price_yes"].notna()
    )
    return df[keep].reset_index(drop=True)


def fetch_snapshot(
    client: PolymarketClient, filters: dict[str, Any], now: datetime, limit: int | None = None
) -> pd.DataFrame:
    snapshot_ts = pd.Timestamp(now)
    # Push the cheap filters to the API; the rest are applied locally in apply_filters.
    api_filters = {
        "closed": "false",
        "include_tag": "true",
        "volume_num_min": filters["min_volume_usd"],
        "liquidity_num_min": filters["min_liquidity_usd"],
        "end_date_min": now.isoformat(),
        "end_date_max": (now + timedelta(days=filters["max_days_to_close"])).isoformat(),
    }
    rows, seen = [], 0
    for m in client.iter_markets(**api_filters):
        seen += 1
        if m.get("closed") or not m.get("enableOrderBook") or not m.get("acceptingOrders"):
            continue
        row = market_to_row(m, snapshot_ts)
        if row is not None:
            rows.append(row)
        if limit and seen >= limit:
            break
    log.info("fetched %d markets from Gamma, %d binary", seen, len(rows))
    if not rows:
        raise RuntimeError("no markets returned; refusing to write an empty snapshot")
    df = apply_filters(pd.DataFrame(rows), filters, snapshot_ts)
    log.info("%d markets pass filters", len(df))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="stop after N markets (debug)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    now = datetime.now(UTC).replace(microsecond=0)
    out_dir = repo_path(cfg["live"]["snapshot_dir"])
    out_path = out_dir / f"{now:%Y-%m-%d}.parquet"
    if out_path.exists() and not args.overwrite:
        log.info("%s already exists; skipping (use --overwrite to replace)", out_path.name)
        return

    df = fetch_snapshot(PolymarketClient.from_config(cfg), cfg["live"]["filters"], now, args.limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, compression="zstd")
    log.info("wrote %d rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
