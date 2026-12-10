"""Validation-only seed robustness check for the configured v2 residual GBM."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.data.splits import split_frames
from edgefinder.eval.metrics import bootstrap_diff, score
from edgefinder.eval.run_experiments import early_stopping_split
from edgefinder.models.baselines import MarketPrice
from edgefinder.models.gbm import FEATURE_GROUPS, ResidualGBM

log = logging.getLogger(__name__)
SEEDS = (1, 42, 123, 2025, 441)
BOOTSTRAP_SEED = 441


def _load_train_val(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = repo_path(cfg["dataset"]["path"])
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}; build data/processed/dataset.parquet first."
        )
    test_start = pd.Timestamp(cfg["splits"]["test_start"])
    df = pd.read_parquet(path, filters=[[("closed_time", "<", test_start)]])
    df = df[df["volume"] >= cfg["history"]["min_volume_usd"]].reset_index(drop=True)
    splits = split_frames(df, cfg)
    return splits["train"], splits["val"]


def run(cfg: dict[str, Any]) -> pd.DataFrame:
    train, val = _load_train_val(cfg)
    features = [
        feature
        for group in cfg["model"]["feature_groups"]
        for feature in FEATURE_GROUPS[group]
    ]
    market_pred = MarketPrice().predict(val)
    y = val["label"].to_numpy(dtype=float)
    market_brier = score(market_pred, y)["brier"]
    rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        log.info("training v2 GBM with seed=%d", seed)
        model = ResidualGBM(
            features,
            residual=True,
            params={
                "seed": seed,
                "feature_fraction_seed": seed,
                "bagging_seed": seed,
                "data_random_seed": seed,
            },
            name=f"gbm_residual_v2_seed_{seed}",
        )
        fit_part, early_stop_part = early_stopping_split(train)
        model.fit(fit_part, early_stop_part)
        predictions = model.predict(val)
        result = score(predictions, y)
        comparison = bootstrap_diff(
            val,
            predictions,
            market_pred,
            n_boot=cfg["eval"]["n_boot"],
            seed=BOOTSTRAP_SEED,
        )
        rows.append(
            {
                "row_type": "seed",
                "seed": seed,
                "statistic": "",
                "brier": result["brier"],
                "brier_vs_market": result["brier"] - market_brier,
                "ci_low": comparison["ci_low"],
                "ci_high": comparison["ci_high"],
                "ci_excludes_zero": (
                    comparison["ci_low"] > 0 or comparison["ci_high"] < 0
                ),
                "p_value": comparison["p_value"],
                "n": result["n"],
                "n_events": comparison["n_events"],
            }
        )

    results = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    for statistic in ("mean", "std", "min", "max"):
        aggregate: dict[str, Any] = {
            "row_type": "summary",
            "seed": "",
            "statistic": statistic,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "ci_excludes_zero": pd.NA,
            "p_value": np.nan,
            "n": int(results["n"].iloc[0]),
            "n_events": int(results["n_events"].iloc[0]),
        }
        for column in ("brier", "brier_vs_market"):
            values = results[column]
            aggregate[column] = {
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "min": values.min(),
                "max": values.max(),
            }[statistic]
        summary_rows.append(aggregate)

    output = pd.concat([results, pd.DataFrame(summary_rows)], ignore_index=True)
    output_path = repo_path("results/val/seed_robustness.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    display = results[
        ["seed", "brier", "brier_vs_market", "ci_low", "ci_high", "ci_excludes_zero"]
    ].copy()
    print("Validation seed robustness (Brier difference = model - market):")
    print(display.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nMarket baseline Brier: {market_brier:.6f}")
    print("\nAcross-seed statistics (sample standard deviation):")
    print(
        output.loc[output["row_type"] == "summary", ["statistic", "brier", "brier_vs_market"]]
        .to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )

    all_beat_market = bool((results["brier_vs_market"] < 0).all())
    all_ci_exclude_zero = bool(results["ci_excludes_zero"].all())
    conclusion = (
        f"All {len(results)} seeds beat the market baseline: {all_beat_market}; "
        f"all event-bootstrap 95% CIs exclude zero: {all_ci_exclude_zero}. "
        + (
            "The win is not one lucky run: it holds across all five fixed seeds."
            if all_beat_market and all_ci_exclude_zero
            else (
                "The validation advantage is not robust across every seed and/or "
                "its uncertainty intervals."
            )
        )
    )
    print(f"\n{conclusion}")
    log.info("wrote %s", output_path)
    return output


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config())


if __name__ == "__main__":
    main()
