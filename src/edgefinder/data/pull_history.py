"""One-time historical pull of resolved binary markets and their price histories.

    python -m edgefinder.data.pull_history markets   # -> data/raw/markets.parquet
    python -m edgefinder.data.pull_history prices    # -> data/raw/prices/part-*.parquet

The prices step is resumable: market ids already present in a part file are skipped, so it can
be interrupted and re-run. Only the YES token is pulled (NO = 1 - YES).
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.live.resolve import parse_resolution
from edgefinder.live.snapshot import market_to_row
from edgefinder.sources.polymarket import PolymarketClient

log = logging.getLogger(__name__)


def closed_market_row(m: dict[str, Any], threshold: float) -> dict[str, Any] | None:
    """Metadata + label for a closed market; None if not binary or not cleanly resolved."""
    now = pd.Timestamp(datetime.now(UTC))
    row = market_to_row(m, now)
    res = parse_resolution(m, threshold, now)
    if row is None or res is None or res["status"] != "resolved":
        return None
    row.pop("snapshot_ts")
    # Gamma's current prices/volume are post-resolution values; keep volume only as a filter.
    for col in ("price_yes", "best_bid", "best_ask", "last_trade_price", "volume_24h"):
        row.pop(col)
    row["closed_time"] = res["resolved_at"]
    row["outcome"] = res["outcome"]
    return row


def pull_markets(cfg: dict[str, Any], closed_before: str | None = None) -> pd.DataFrame:
    hist = cfg["history"]
    client = PolymarketClient.from_config(cfg)
    threshold = cfg["live"]["resolved_payout_threshold"]

    def fetch_window(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        filters = {
            "closed": "true",
            "include_tag": "true",
            "volume_num_min": hist["min_volume_usd"],
            "end_date_min": start.isoformat(),
            "end_date_max": end.isoformat(),
        }
        rows, seen = [], 0
        for market in client.iter_markets(**filters):
            seen += 1
            row = closed_market_row(market, threshold)
            if row is not None:
                rows.append(row)
            if seen % 5000 == 0:
                log.info("listed %d markets in window %s to %s", seen, start.date(), end.date())
        df = pd.DataFrame(rows)
        if df.empty:
            log.info(
                "%s to %s: %d listed, 0 resolved binary markets",
                start.date(),
                end.date(),
                seen,
            )
            return df

        df = df[(df["end_date"] >= start) & (df["end_date"] < end)]
        if closed_before is not None:
            df = df[df["closed_time"] < pd.Timestamp(closed_before)]
        lifetime = (df["closed_time"] - df["start_date"]).dt.total_seconds() / 86400
        df = df[lifetime >= hist["min_lifetime_days"]].drop_duplicates("market_id")
        log.info(
            "%s to %s: %d listed, %d resolved binary markets pass filters",
            start.date(),
            end.date(),
            seen,
            len(df),
        )
        return df.reset_index(drop=True)

    if closed_before is None:
        return fetch_window(
            pd.Timestamp(hist["end_date_min"]),
            pd.Timestamp(datetime.now(UTC)),
        )

    cutoff = pd.Timestamp(closed_before)
    window_start = pd.Timestamp(hist["end_date_min"])
    parts_dir = repo_path(hist["raw_dir"]) / f"markets_parts_before_{cutoff:%Y-%m-%d}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    while window_start < cutoff:
        window_end = min(window_start + pd.DateOffset(months=1), cutoff)
        part = parts_dir / f"{window_start:%Y-%m}.parquet"
        if part.exists():
            log.info("using existing market metadata part %s", part.name)
        else:
            frame = fetch_window(window_start, window_end)
            frame.to_parquet(part, index=False)
        window_start = window_end

    parts = sorted(parts_dir.glob("*.parquet"))
    if not parts:
        raise RuntimeError(f"No historical market metadata parts were written to {parts_dir}")
    df = pd.concat((pd.read_parquet(part) for part in parts), ignore_index=True)
    return df.drop_duplicates("market_id").reset_index(drop=True)


def _done_ids(prices_dir: Path) -> set[str]:
    done: set[str] = set()
    for f in prices_dir.glob("part-*.parquet"):
        done.update(pd.read_parquet(f, columns=["market_id"])["market_id"].unique())
    return done


def pull_prices(cfg: dict[str, Any], markets: pd.DataFrame) -> None:
    hist = cfg["history"]
    prices_dir = repo_path(hist["raw_dir"]) / "prices"
    prices_dir.mkdir(parents=True, exist_ok=True)
    done = _done_ids(prices_dir)
    todo = markets[~markets["market_id"].isin(done)]
    log.info("%d markets already pulled, %d to go", len(done), len(todo))
    client = PolymarketClient.from_config(cfg)

    def fetch(row: tuple[str, str]) -> pd.DataFrame:
        market_id, token_id = row
        pts = client.get_price_history(token_id, hist["bucket_seconds"])
        df = pd.DataFrame(pts, columns=["timestamp", "price", "resolution_seconds"])
        df.insert(0, "market_id", market_id)
        # Keep an explicit marker row for markets with no history so they count as done.
        return df if len(df) else pd.DataFrame({"market_id": [market_id]})

    part = len(list(prices_dir.glob("part-*.parquet")))
    step = hist["checkpoint_every"]
    pairs = list(todo[["market_id", "token_id_yes"]].itertuples(index=False, name=None))
    with ThreadPoolExecutor(max_workers=hist["workers"]) as pool:
        for i in range(0, len(pairs), step):
            frames = list(pool.map(fetch, pairs[i : i + step]))
            out = pd.concat(frames, ignore_index=True)
            out.to_parquet(prices_dir / f"part-{part:05d}.parquet", index=False)
            part += 1
            log.info("prices: %d / %d markets", min(i + step, len(pairs)), len(pairs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["markets", "prices"])
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--closed-before",
        default=None,
        help="for markets, include only markets with scheduled and actual close before this time",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    raw_dir = repo_path(cfg["history"]["raw_dir"])
    markets_path = raw_dir / "markets.parquet"

    if args.step == "markets":
        df = pull_markets(cfg, args.closed_before)
        raw_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(markets_path, index=False)
        log.info("wrote %d markets to %s", len(df), markets_path)
    else:
        pull_prices(cfg, pd.read_parquet(markets_path))


if __name__ == "__main__":
    main()
