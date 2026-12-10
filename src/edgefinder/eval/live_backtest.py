"""Backtest frozen, prospective v2 live predictions against real snapshot prices."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.features.question_type import market_type

log = logging.getLogger(__name__)
EDGE_THRESHOLDS = (0.02, 0.05, 0.10, 0.15, 0.20)
TRANSACTION_COSTS = (0.00, 0.01, 0.02, 0.03)
HORIZON_BANDS = ("1d", "3d", "7d", "7d_plus")
BOOTSTRAP_SEED = 441


def _classify_cohort(frame: pd.DataFrame) -> pd.Series:
    snapshot = frame["snapshot_ts"]
    frozen = frame["frozen_at"]
    cohort = pd.Series("Unverified", index=frame.index)
    cohort.loc[frozen.dt.normalize() > snapshot.dt.normalize()] = "Backfilled"
    same_day = (frozen >= snapshot) & (frozen.dt.normalize() == snapshot.dt.normalize())
    cohort.loc[same_day] = "Prospective"
    cohort.loc[same_day & (frozen >= frame["resolved_at"])] = "Saved after close"
    return cohort


def _frozen_at(path: Path) -> pd.Timestamp:
    """Return the committed freeze time, or NaT if the file is not verifiably frozen."""
    relative = path.relative_to(repo_path(".")).as_posix()
    try:
        shallow = subprocess.run(
            ["git", "rev-parse", "--is-shallow-repository"],
            cwd=repo_path("."),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if shallow != "false":
            return pd.NaT
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", relative],
            cwd=repo_path("."),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if dirty:
            return pd.NaT
        stamp = subprocess.run(
            ["git", "log", "-1", "--no-renames", "--format=%cI", "--", relative],
            cwd=repo_path("."),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not verify frozen prediction file {relative}") from exc
    return pd.to_datetime(stamp, utc=True, errors="coerce") if stamp else pd.NaT


def _load_predictions(cfg: dict[str, Any]) -> pd.DataFrame:
    live = cfg["live"]
    prediction_dir = repo_path(live["predictions_dir"]) / "v2"
    files = sorted(prediction_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No v2 prediction files found in {prediction_dir}")

    predictions = pd.concat(
        [
            pd.read_parquet(path).assign(frozen_at=_frozen_at(path))
            for path in files
        ],
        ignore_index=True,
    )
    snapshots = []
    snapshot_dir = repo_path(live["snapshot_dir"])
    for prediction_file in files:
        snapshot_path = snapshot_dir / prediction_file.name
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"Snapshot for frozen predictions is missing: {snapshot_path}")
        snapshots.append(
            pd.read_parquet(
                snapshot_path,
                columns=[
                    "snapshot_ts",
                    "market_id",
                    "event_id",
                    "question",
                    "end_date",
                    "price_yes",
                ],
            )
        )
    snapshot_data = pd.concat(snapshots, ignore_index=True)
    if snapshot_data.duplicated(["snapshot_ts", "market_id"]).any():
        raise ValueError("Snapshot files contain duplicate (snapshot_ts, market_id) rows")

    predictions = predictions.merge(
        snapshot_data,
        on=["snapshot_ts", "market_id"],
        how="left",
        validate="one_to_one",
        suffixes=("_prediction", "_snapshot"),
        indicator=True,
    )
    if not predictions["_merge"].eq("both").all():
        missing = int(predictions["_merge"].ne("both").sum())
        raise ValueError(f"{missing} frozen prediction rows have no matching real snapshot")
    predictions = predictions.drop(columns="_merge")
    if predictions["price_yes"].isna().any():
        raise ValueError("Matching snapshots contain missing YES prices")
    if not np.allclose(
        predictions["snapshot_price"].to_numpy(dtype=float),
        predictions["price_yes"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Frozen prediction prices differ from their matching snapshot prices")

    predictions["snapshot_price"] = predictions["price_yes"].astype(float)
    predictions["event_id"] = predictions["event_id_snapshot"].where(
        predictions["event_id_snapshot"].notna(), predictions["event_id_prediction"]
    )
    missing_events = predictions["event_id"].isna()
    predictions.loc[missing_events, "event_id"] = (
        "market:" + predictions.loc[missing_events, "market_id"].astype(str)
    )
    predictions["question"] = predictions["question_snapshot"]
    predictions["end_date"] = predictions["end_date_snapshot"]
    return predictions.drop(
        columns=[
            "price_yes",
            "event_id_prediction",
            "event_id_snapshot",
            "question_prediction",
            "question_snapshot",
            "end_date_prediction",
            "end_date_snapshot",
        ]
    )


def _load_prospective_resolved(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    predictions = _load_predictions(cfg)
    outcomes_path = repo_path(cfg["live"]["outcomes_path"])
    outcomes = pd.read_parquet(outcomes_path)
    if outcomes.loc[outcomes["status"].eq("resolved"), "market_id"].duplicated().any():
        raise ValueError("Resolved outcomes contain duplicate market IDs")
    resolved_outcomes = outcomes.loc[
        outcomes["status"].eq("resolved"),
        ["market_id", "outcome", "resolved_at"],
    ]
    joined = predictions.merge(
        resolved_outcomes,
        on="market_id",
        how="inner",
        validate="many_to_one",
    )
    joined["snapshot_ts"] = pd.to_datetime(joined["snapshot_ts"], utc=True)
    joined["frozen_at"] = pd.to_datetime(joined["frozen_at"], utc=True)
    joined["resolved_at"] = pd.to_datetime(joined["resolved_at"], utc=True)
    before_snapshot = joined["resolved_at"] <= joined["snapshot_ts"]
    counts = {
        "resolved_outcome_prediction_rows": len(joined),
        "resolved_outcome_prediction_markets": joined["market_id"].nunique(),
        "resolved_before_snapshot_rows_excluded": int(before_snapshot.sum()),
        "resolved_before_snapshot_markets_excluded": int(
            joined.loc[before_snapshot, "market_id"].nunique()
        ),
    }
    joined = joined.loc[~before_snapshot].copy()
    joined["cohort"] = _classify_cohort(joined)
    counts.update({
        "all_prediction_rows": len(predictions),
        "all_prediction_markets": predictions["market_id"].nunique(),
        "resolved_prediction_rows": len(joined),
        "resolved_prediction_markets": joined["market_id"].nunique(),
        "prospective_resolved_rows": int(joined["cohort"].eq("Prospective").sum()),
        "prospective_resolved_markets": int(
            joined.loc[joined["cohort"].eq("Prospective"), "market_id"].nunique()
        ),
        "prospective_events": int(
            joined.loc[joined["cohort"].eq("Prospective"), "event_id"].nunique()
        ),
        "backfilled_resolved_rows": int(joined["cohort"].eq("Backfilled").sum()),
        "backfilled_resolved_markets": int(
            joined.loc[joined["cohort"].eq("Backfilled"), "market_id"].nunique()
        ),
        "saved_after_close_rows": int(joined["cohort"].eq("Saved after close").sum()),
        "saved_after_close_markets": int(
            joined.loc[joined["cohort"].eq("Saved after close"), "market_id"].nunique()
        ),
        "unverified_resolved_rows": int(joined["cohort"].eq("Unverified").sum()),
        "unverified_resolved_markets": int(
            joined.loc[joined["cohort"].eq("Unverified"), "market_id"].nunique()
        ),
    })
    joined = joined.loc[joined["cohort"].eq("Prospective")].copy()
    if joined.empty:
        raise ValueError("No verifiably prospective, resolved v2 prediction rows are available")

    joined["label"] = joined["outcome"].astype(int)
    joined["market_type"] = joined["question"].map(market_type)
    hours = (joined["end_date"] - joined["snapshot_ts"]).dt.total_seconds() / 3600
    joined["horizon_band"] = pd.cut(
        hours,
        bins=[-np.inf, 24, 72, 168, np.inf],
        labels=HORIZON_BANDS,
        right=True,
    ).astype(str)
    if joined["horizon_band"].eq("nan").any():
        raise ValueError("Could not assign a horizon band to all prospective prediction rows")
    return joined.reset_index(drop=True), counts


def _trades(population: pd.DataFrame, edge_threshold: float, cost: float) -> pd.DataFrame:
    edge = population["model_prob"].to_numpy(dtype=float) - population[
        "snapshot_price"
    ].to_numpy(dtype=float)
    yes = edge > edge_threshold
    no = edge < -edge_threshold
    bet = yes | no
    trades = population.loc[bet, ["event_id", "market_id", "label"]].copy()
    yes_bets = yes[bet]
    entry_price = np.where(
        yes_bets,
        population.loc[bet, "snapshot_price"].to_numpy(dtype=float),
        1 - population.loc[bet, "snapshot_price"].to_numpy(dtype=float),
    )
    trades["side"] = np.where(yes_bets, "YES", "NO")
    trades["stake"] = entry_price + cost
    trades["profit"] = np.where(yes_bets, trades["label"], 1 - trades["label"]) - trades[
        "stake"
    ]
    return trades


def _cell(
    population: pd.DataFrame,
    trades: pd.DataFrame,
    edge_threshold: float,
    cost: float,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    total_stake = float(trades["stake"].sum())
    total_profit = float(trades["profit"].sum())
    total_roi = total_profit / total_stake if total_stake > 0 else np.nan
    event_ids = pd.Index(population["event_id"].drop_duplicates())
    event_totals = (
        trades.groupby("event_id")[["profit", "stake"]].sum().reindex(event_ids, fill_value=0)
    )
    profit_by_event = event_totals["profit"].to_numpy(dtype=float)
    stake_by_event = event_totals["stake"].to_numpy(dtype=float)
    event_count = len(event_ids)
    if len(trades) and event_count:
        samples = rng.integers(0, event_count, size=(n_boot, event_count))
        boot_profit = profit_by_event[samples].sum(axis=1)
        boot_stake = stake_by_event[samples].sum(axis=1)
        valid = boot_stake > 0
        ci_low, ci_high = (
            np.quantile(boot_profit[valid] / boot_stake[valid], [0.025, 0.975])
            if valid.any()
            else (np.nan, np.nan)
        )
    else:
        ci_low, ci_high = np.nan, np.nan

    return {
        "transaction_cost": cost,
        "edge_threshold": edge_threshold,
        "resolved_prediction_rows_in_scope": len(population),
        "resolved_markets_in_scope": population["market_id"].nunique(),
        "resolved_events_in_scope": event_count,
        "n_bets": len(trades),
        "n_markets_bet": trades["market_id"].nunique(),
        "n_events_bet": trades["event_id"].nunique(),
        "total_stake": total_stake,
        "total_profit": total_profit,
        "total_roi": total_roi,
        "roi_ci_low": float(ci_low),
        "roi_ci_high": float(ci_high),
    }


def _evaluate_scope(
    population: pd.DataFrame,
    scope: str,
    group: str,
    n_boot: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    rows = []
    for threshold in EDGE_THRESHOLDS:
        for cost in TRANSACTION_COSTS:
            trades = _trades(population, threshold, cost)
            rows.append(
                {
                    "scope": scope,
                    "group": group,
                    **_cell(population, trades, threshold, cost, rng, n_boot),
                }
            )
    return rows


def run(cfg: dict[str, Any]) -> pd.DataFrame:
    population, counts = _load_prospective_resolved(cfg)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_boot = int(cfg["eval"]["n_boot"])
    rows = _evaluate_scope(population, "overall", "all", n_boot, rng)
    for market_type_name, group in population.groupby("market_type", sort=True):
        rows.extend(
            _evaluate_scope(group, "market_type", str(market_type_name), n_boot, rng)
        )
    for horizon, group in population.groupby("horizon_band", sort=False, observed=True):
        rows.extend(_evaluate_scope(group, "horizon", str(horizon), n_boot, rng))

    results = pd.DataFrame(rows)
    results.insert(0, "bootstrap_seed", BOOTSTRAP_SEED)
    results.insert(1, "n_boot", n_boot)
    results["resolved_prediction_rows_total"] = counts["prospective_resolved_rows"]
    results["resolved_markets_total"] = counts["prospective_resolved_markets"]
    results["resolved_events_total"] = counts["prospective_events"]
    results["backfilled_resolved_rows_excluded"] = counts["backfilled_resolved_rows"]
    results["saved_after_close_rows_excluded"] = counts["saved_after_close_rows"]
    results["unverified_resolved_rows_excluded"] = counts["unverified_resolved_rows"]
    results["resolved_before_snapshot_rows_excluded"] = counts[
        "resolved_before_snapshot_rows_excluded"
    ]
    output_path = repo_path("results/live_backtest.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    overall = results.loc[results["scope"].eq("overall")]
    print(
        "Prospective live v2 backtest — all overall grid cells "
        "(ROI = total net profit / total stake):"
    )
    print(
        overall[
            [
                "edge_threshold",
                "transaction_cost",
                "n_bets",
                "total_roi",
                "roi_ci_low",
                "roi_ci_high",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    type_counts = (
        population.groupby("market_type", sort=True)
        .agg(rows=("market_id", "size"), markets=("market_id", "nunique"))
        .reset_index()
    )
    horizon_counts = (
        population.groupby("horizon_band", sort=False, observed=True)
        .agg(rows=("market_id", "size"), markets=("market_id", "nunique"))
        .reset_index()
    )
    print("\nResolved prospective coverage by market type:")
    print(type_counts.to_string(index=False))
    print("\nResolved prospective coverage by horizon:")
    print(horizon_counts.to_string(index=False))

    positive_counts = (
        overall.assign(positive=overall["total_roi"] > 0)
        .groupby("transaction_cost")["positive"]
        .sum()
        .astype(int)
    )
    positive_costs_text = "; ".join(
        f"${cost:.2f}: {int(positive_counts.get(cost, 0))}/{len(EDGE_THRESHOLDS)}"
        for cost in TRANSACTION_COSTS
    )
    any_positive_after_cost = any(
        positive_counts.get(cost, 0) > 0 for cost in TRANSACTION_COSTS if cost > 0
    )
    saved_after_close_text = (
        f"{counts['saved_after_close_rows']:,} row"
        f"{'s' if counts['saved_after_close_rows'] != 1 else ''} saved after close"
    )
    summary = (
        f"The v2 live backtest used {counts['prospective_resolved_markets']:,} "
        f"prospective resolved markets across {counts['prospective_resolved_rows']:,} "
        f"resolved prediction/snapshot rows and {counts['prospective_events']:,} events; "
        f"{counts['backfilled_resolved_rows']:,} backfilled rows, "
        f"{saved_after_close_text}, "
        f"{counts['unverified_resolved_rows']:,} unverified rows, and "
        f"{counts['resolved_before_snapshot_rows_excluded']:,} rows already resolved "
        "at snapshot time were excluded. "
        f"The complete grid covers absolute edge thresholds "
        f"{', '.join(f'{x:.2f}' for x in EDGE_THRESHOLDS)} "
        "and per-share costs $0.00, $0.01, $0.02, and $0.03; each bet buys one share "
        "at the observed YES price or its NO complement, and total ROI is net profit "
        f"divided by total stake; event-bootstrap 95% CIs use {n_boot:,} resamples, "
        "and the CSV contains market-type and horizon breakdowns. "
        f"Positive-ROI threshold cells by per-share cost are {positive_costs_text}. "
        + (
            "Some after-cost cells are positive, but the result is not consistently "
            "positive across the full grid."
            if any_positive_after_cost
            else (
                "No after-cost cell has positive aggregate ROI, so returns are not "
                "positive after costs."
            )
        )
    )
    summary_path = repo_path("results/live_backtest_summary.txt")
    summary_path.write_text(summary + "\n")
    print(f"\n{summary}")
    log.info("wrote %s", output_path)
    log.info("wrote %s", summary_path)
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config())


if __name__ == "__main__":
    main()
