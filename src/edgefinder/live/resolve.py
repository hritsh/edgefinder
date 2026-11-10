"""Record outcomes for snapshotted markets that have resolved -> data/live/outcomes.parquet.

A market is recorded once, when it is closed and either one side pays out >= the configured
threshold (label 1/0) or UMA marks it resolved without a clear winner (status "void", no label).
Markets still awaiting resolution are re-checked on the next run.

    python -m edgefinder.live.resolve
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.sources.polymarket import PolymarketClient, parse_json_list

log = logging.getLogger(__name__)

OUTCOME_COLUMNS = [
    "platform", "market_id", "outcome", "yes_payout", "status", "resolved_at", "checked_at",
]


def snapshotted_market_ids(snapshot_dir: Path) -> list[str]:
    files = sorted(snapshot_dir.glob("*.parquet"))
    if not files:
        return []
    ids = pd.concat(pd.read_parquet(f, columns=["market_id"]) for f in files)["market_id"]
    return sorted(ids.astype(str).unique())


def parse_resolution(
    m: dict[str, Any], threshold: float, checked_at: pd.Timestamp
) -> dict[str, Any] | None:
    """Return an outcome row if the market has settled, else None."""
    if not m.get("closed"):
        return None
    prices = parse_json_list(m.get("outcomePrices"))
    if len(prices) != 2:
        return None
    try:
        yes, no = float(prices[0]), float(prices[1])
    except (TypeError, ValueError):
        return None

    if yes >= threshold or no >= threshold:
        outcome, status = (1 if yes >= threshold else 0), "resolved"
    elif m.get("umaResolutionStatus") == "resolved":
        outcome, status = None, "void"
    else:
        return None

    resolved_at = pd.to_datetime(m.get("closedTime"), utc=True, errors="coerce")
    return {
        "platform": "polymarket",
        "market_id": str(m["id"]),
        "outcome": outcome,
        "yes_payout": yes,
        "status": status,
        "resolved_at": None if pd.isna(resolved_at) else resolved_at,
        "checked_at": checked_at,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    live = cfg["live"]
    outcomes_path = repo_path(live["outcomes_path"])
    existing = (
        pd.read_parquet(outcomes_path)
        if outcomes_path.exists()
        else pd.DataFrame(columns=OUTCOME_COLUMNS)
    )
    done = set(existing["market_id"].astype(str))
    pending = [i for i in snapshotted_market_ids(repo_path(live["snapshot_dir"])) if i not in done]
    log.info("%d markets already resolved, %d pending", len(done), len(pending))
    if not pending:
        return

    checked_at = pd.Timestamp(datetime.now(UTC).replace(microsecond=0))
    markets = PolymarketClient.from_config(cfg).get_markets_by_ids(pending)
    missing = len(pending) - len({str(m["id"]) for m in markets})
    if missing:
        log.warning("%d pending markets were not returned by the API", missing)

    threshold = live["resolved_payout_threshold"]
    rows = [r for m in markets if (r := parse_resolution(m, threshold, checked_at))]
    log.info(
        "newly resolved: %d (%d void)", len(rows), sum(r["status"] == "void" for r in rows)
    )
    if not rows:
        return

    new = pd.DataFrame(rows, columns=OUTCOME_COLUMNS)
    new["outcome"] = new["outcome"].astype("Int8")
    out = new if existing.empty else pd.concat([existing, new], ignore_index=True)
    outcomes_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(outcomes_path, index=False, compression="zstd")
    log.info("outcomes.parquet now has %d rows", len(out))


if __name__ == "__main__":
    main()
