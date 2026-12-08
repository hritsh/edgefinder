"""Pull resolved Kalshi markets and build point-in-time rows for the cross-platform test.

    python -m edgefinder.data.pull_kalshi markets   # -> data/kalshi/raw/markets/part-*.parquet
    python -m edgefinder.data.pull_kalshi candles   # -> data/kalshi/raw/candles/part-*.parquet
    python -m edgefinder.data.pull_kalshi build     # -> data/kalshi/dataset.parquet
    python -m edgefinder.data.pull_kalshi all

Kalshi lists far too many markets to scan (thousands of same-day props and parlays every
hour), so markets are pulled series by series, skipping series that repeat too often to reach
the 7-day minimum lifetime. Filters mirror the Polymarket history: binary, settled YES/NO,
lifetime >= 7 days, >= $10k traded. Only markets closing after kalshi.min_close are kept, so
the frozen model (trained on Polymarket events closing before 2026-09-26) never saw them.

Rows are built with the same function as the Polymarket dataset (build_dataset.rows_for_market),
so horizons, the "still open at T" rule and the price features are identical. The markets and
candles steps are resumable: finished chunks are skipped on re-run.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.data.build_dataset import event_start_dates, rows_for_market
from edgefinder.sources.kalshi import (
    HOURLY_COLUMNS,
    MARKET_COLUMNS,
    KalshiClient,
    dollar_volume,
    flatten_candles,
    hourly_to_series,
    market_row,
)

log = logging.getLogger(__name__)
SERIES_PER_PART = 500
MARKETS_PER_PART = 250


def _read_parts(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("part-*.parquet"))
    if not files:
        raise SystemExit(f"no part files in {folder}; run the previous step first")
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def candidate_series(
    series: list[dict[str, Any]], skip: list[str], seed: int | None = None
) -> pd.DataFrame:
    """Series whose markets can live >= 7 days, in a stable order (for resumable chunks).

    With a seed the order is a seeded shuffle, so stopping early gives a random sample of
    series (unrelated to prices or outcomes) rather than an alphabetical slice.
    """
    df = pd.DataFrame(
        [{"ticker": s["ticker"], "category": s.get("category"), "frequency": s.get("frequency")}
         for s in series if s.get("ticker")]
    )
    df = df[~df["frequency"].isin(skip)]
    df = df.drop_duplicates("ticker").sort_values("ticker")
    if seed is not None:
        df = df.sample(frac=1, random_state=seed)
    return df.reset_index(drop=True)


def keep_market(row: dict[str, Any] | None, k: dict[str, Any]) -> bool:
    """Cheap filters on market metadata, before any candles are fetched."""
    if row is None:
        return False
    lifetime_days = (row["end_date"] - row["start_date"]).total_seconds() / 86400
    # Dollars traded <= contracts traded (each pays $1), so this can't drop a market that
    # would pass the dollar filter later.
    volume = row["volume_contracts"] or 0
    return (
        row["closed_time"] >= pd.Timestamp(k["min_close"])
        and lifetime_days >= k["min_lifetime_days"]
        and volume >= k["min_volume_usd"]
    )


def series_markets(client: KalshiClient, s: dict[str, Any], k: dict[str, Any]) -> list[dict]:
    min_ts = int(pd.Timestamp(k["min_close"]).timestamp())
    # The API rejects mve_filter together with series_ticker; market_row drops parlays anyway.
    common = {"series_ticker": s["ticker"], "min_close_ts": min_ts}
    pages = k["max_pages_per_series"]
    raw = list(client.iter_markets(status="settled", max_pages=pages, **common))
    raw += list(client.iter_markets(historical=True, max_pages=pages, **common))
    rows = [market_row(m, s) for m in raw]
    return [r for r in rows if keep_market(r, k)]


def pull_markets(cfg: dict[str, Any]) -> None:
    k = cfg["kalshi"]
    client = KalshiClient.from_config(cfg)
    out = repo_path(k["raw_dir"]) / "markets"
    out.mkdir(parents=True, exist_ok=True)
    series = candidate_series(client.get_series(), k["skip_frequencies"], seed=k["seed"])
    log.info("%d candidate series", len(series))
    records = series.to_dict("records")
    kept = 0
    for start in range(0, len(records), SERIES_PER_PART):
        # Scanning all ~17k series takes hours at Kalshi's rate limit, so stop once the random
        # sample of series has produced enough candidate markets.
        if kept >= k["target_candidates"]:
            log.info("reached %d candidate markets after %d series; stopping", kept, start)
            return
        path = out / f"part-{start // SERIES_PER_PART:04d}.parquet"
        if path.exists():
            kept += len(pd.read_parquet(path))
            continue
        chunk = records[start : start + SERIES_PER_PART]
        with ThreadPoolExecutor(max_workers=k["workers"]) as pool:
            found = [r for rows in pool.map(lambda s: series_markets(client, s, k), chunk)
                     for r in rows]
        # An empty part still marks the chunk as done.
        df = pd.DataFrame(found, columns=MARKET_COLUMNS)
        df.to_parquet(path, index=False)
        kept += len(df)
        log.info("series %d-%d: %d markets kept (%.1f req/s)", start, start + len(chunk),
                 len(df), client.requests_per_s)


def select_markets(markets: pd.DataFrame, k: dict[str, Any]) -> pd.DataFrame:
    """Random sample: at most max_per_series per series, then max_markets overall.

    Sampling is random (seeded), never by outcome or price, so it can't bias the evaluation.
    """
    markets = markets.drop_duplicates("market_id").sort_values("market_id")
    shuffled = markets.sample(frac=1, random_state=k["seed"])
    picked = shuffled.groupby("series_ticker", sort=False).head(k["max_per_series"])
    return picked.head(k["max_markets"]).sort_values("market_id").reset_index(drop=True)


def pull_candles(cfg: dict[str, Any]) -> None:
    k = cfg["kalshi"]
    raw = repo_path(k["raw_dir"])
    markets = select_markets(_read_parts(raw / "markets"), k)
    markets.to_parquet(raw / "selected.parquet", index=False)
    log.info("selected %d markets from %d series", len(markets), markets["series_ticker"].nunique())
    client = KalshiClient.from_config(cfg)
    out = raw / "candles"
    out.mkdir(parents=True, exist_ok=True)

    def one(m: Any) -> pd.DataFrame:
        start = int(m.start_date.timestamp())
        end = int(m.closed_time.timestamp()) + 3600
        candles = client.get_candles(m.series_ticker, m.market_id, start, end)
        return flatten_candles(m.market_id, candles)

    records = list(markets.itertuples(index=False))
    for start in range(0, len(records), MARKETS_PER_PART):
        path = out / f"part-{start // MARKETS_PER_PART:04d}.parquet"
        if path.exists():
            continue
        chunk = records[start : start + MARKETS_PER_PART]
        with ThreadPoolExecutor(max_workers=k["workers"]) as pool:
            frames = [f for f in pool.map(one, chunk) if not f.empty]
        empty = pd.DataFrame(columns=HOURLY_COLUMNS)
        df = pd.concat(frames, ignore_index=True) if frames else empty
        df.to_parquet(path, index=False, compression="zstd")
        log.info("candles for markets %d-%d: %d hourly rows", start, start + len(chunk), len(df))


def build(cfg: dict[str, Any]) -> pd.DataFrame:
    k = cfg["kalshi"]
    raw = repo_path(k["raw_dir"])
    markets = pd.read_parquet(raw / "selected.parquet")
    hourly = _read_parts(raw / "candles")
    groups = dict(tuple(hourly.groupby("market_id", sort=False)))
    markets["volume"] = markets["market_id"].map(
        {mid: dollar_volume(h) for mid, h in groups.items()}
    ).fillna(0.0)
    n_before = len(markets)
    markets = markets[markets["volume"] >= k["min_volume_usd"]].reset_index(drop=True)
    log.info("%d of %d markets traded >= $%d", len(markets), n_before, k["min_volume_usd"])

    markets["tags"] = ""  # rows_for_market derives a category from tags; overwritten below
    starts = event_start_dates(markets)
    bucket = cfg["history"]["bucket_seconds"]
    rows: list[dict[str, Any]] = []
    for m in markets.itertuples(index=False):
        until = int(m.closed_time.timestamp())
        series = hourly_to_series(groups[m.market_id], bucket, until_ts=until)
        if not series.empty:
            rows.extend(rows_for_market(m, series, cfg["horizons_hours"], starts))
    df = pd.DataFrame(rows)
    extra = markets.set_index("market_id")[["series_ticker", "kalshi_category", "category"]]
    df = df.drop(columns="category").join(extra, on="market_id")
    df.insert(0, "platform", "kalshi")
    log.info("dataset: %d rows from %d markets, %d events", len(df), df["market_id"].nunique(),
             df["event_id"].nunique())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["markets", "candles", "build", "all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.step in ("markets", "all"):
        pull_markets(cfg)
    if args.step in ("candles", "all"):
        pull_candles(cfg)
    if args.step in ("build", "all"):
        df = build(cfg)
        out = repo_path(cfg["kalshi"]["dataset_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        log.info("wrote %s", out)


if __name__ == "__main__":
    main()
