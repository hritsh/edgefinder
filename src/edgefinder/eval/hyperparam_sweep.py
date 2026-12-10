"""Validation-only hyperparameter sweep for the production v2 GBM and logreg baseline.

This reads only rows that close before the pre-registered test_start cutoff.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.data.splits import split_frames
from edgefinder.eval.metrics import bootstrap_diff, score
from edgefinder.eval.run_experiments import early_stopping_split
from edgefinder.models.baselines import LogisticRecalibration, MarketPrice
from edgefinder.models.gbm import FEATURE_GROUPS, ResidualGBM

log = logging.getLogger(__name__)
SEED = 441

NUM_LEAVES = (15, 31, 63)
LEARNING_RATES = (0.01, 0.03)
MIN_CHILD_SAMPLES = (100, 200, 400)
LOGREG_C = (0.01, 0.1, 1.0, 10.0, 100.0)


def _gbm_features(cfg: dict[str, Any]) -> list[str]:
    return [f for group in cfg["model"]["feature_groups"] for f in FEATURE_GROUPS[group]]


def _load_validation_only(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = repo_path(cfg["dataset"]["path"])
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}; build data/processed/dataset.parquet first."
        )
    test_start = pd.Timestamp(cfg["splits"]["test_start"])
    df = pd.read_parquet(
        path,
        filters=[[("closed_time", "<", test_start)]],
    )
    df = df[df["volume"] >= cfg["history"]["min_volume_usd"]].reset_index(drop=True)
    splits = split_frames(df, cfg)
    return splits["train"], splits["val"]


def _gbm_row(
    cfg: dict[str, Any],
    val: pd.DataFrame,
    market: np.ndarray,
    train: pd.DataFrame,
    num_leaves: int,
    learning_rate: float,
    min_child_samples: int,
) -> dict[str, Any]:
    features = _gbm_features(cfg)
    model = ResidualGBM(
        features,
        residual=True,
        params={
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "min_child_samples": min_child_samples,
            "seed": SEED,
            "feature_fraction_seed": SEED,
            "bagging_seed": SEED,
            "data_random_seed": SEED,
            "deterministic": True,
            "force_col_wise": True,
        },
        name="gbm_residual",
    )
    fit_part, es_part = early_stopping_split(train)
    model.fit(fit_part, es_part)
    pred = model.predict(val)
    y = val["label"].to_numpy(dtype=float)
    return {
        "model": "gbm_residual",
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "min_child_samples": min_child_samples,
        "C": pd.NA,
        **score(pred, y),
        **bootstrap_diff(val, pred, market, n_boot=cfg["eval"]["n_boot"], seed=SEED),
    }


def _logreg_row(
    cfg: dict[str, Any],
    train: pd.DataFrame,
    val: pd.DataFrame,
    market: np.ndarray,
    C: float,
) -> dict[str, Any]:
    model = LogisticRecalibration(C=C)
    model.model.random_state = SEED
    model.fit(train)
    pred = model.predict(val)
    y = val["label"].to_numpy(dtype=float)
    return {
        "model": "logreg",
        "num_leaves": pd.NA,
        "learning_rate": pd.NA,
        "min_child_samples": pd.NA,
        "C": C,
        **score(pred, y),
        **bootstrap_diff(val, pred, market, n_boot=cfg["eval"]["n_boot"], seed=SEED),
    }


def run(cfg: dict[str, Any]) -> None:
    train, val = _load_validation_only(cfg)
    market = MarketPrice()
    market_pred = market.predict(val)
    y = val["label"].to_numpy(dtype=float)
    market_score = score(market_pred, y)

    rows: list[dict[str, Any]] = []
    for num_leaves, learning_rate, min_child_samples in itertools.product(
        NUM_LEAVES, LEARNING_RATES, MIN_CHILD_SAMPLES
    ):
        log.info(
            "GBM num_leaves=%s learning_rate=%s min_child_samples=%s",
            num_leaves,
            learning_rate,
            min_child_samples,
        )
        rows.append(
            _gbm_row(
                cfg,
                val,
                market_pred,
                train,
                num_leaves,
                learning_rate,
                min_child_samples,
            )
        )

    for C in LOGREG_C:
        log.info("Logistic C=%s", C)
        rows.append(_logreg_row(cfg, train, val, market_pred, C))

    table = pd.DataFrame(rows)
    table["brier_vs_market"] = table["brier"] - market_score["brier"]

    current_gbm = table[
        (table["model"] == "gbm_residual")
        & (table["num_leaves"] == 15)
        & (table["learning_rate"] == 0.03)
        & (table["min_child_samples"] == 200)
    ]
    current_logreg = table[(table["model"] == "logreg") & (table["C"] == 1.0)]
    default_brier = {
        "gbm_residual": float(current_gbm.iloc[0]["brier"]),
        "logreg": float(current_logreg.iloc[0]["brier"]),
    }
    table["brier_improvement_vs_default"] = table.apply(
        lambda row: default_brier[row["model"]] - row["brier"], axis=1
    )
    current_gbm = table.loc[current_gbm.index]
    current_logreg = table.loc[current_logreg.index]
    top = table.sort_values(["brier", "model"], ascending=[True, True]).head(5)

    out_dir = repo_path("results") / "val"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hyperparam_sweep.csv"
    table.to_csv(csv_path, index=False)

    best = table.loc[table["brier"].idxmin()]
    if best["model"] == "gbm_residual":
        best_config: dict[str, Any] = {
            "model": "gbm_residual",
            "num_leaves": int(best["num_leaves"]),
            "learning_rate": float(best["learning_rate"]),
            "min_child_samples": int(best["min_child_samples"]),
            "seed": SEED,
            "validation_brier": float(best["brier"]),
            "validation_brier_vs_market": float(best["brier_vs_market"]),
        }
    else:
        best_config = {
            "model": "logreg",
            "C": float(best["C"]),
            "random_state": SEED,
            "validation_brier": float(best["brier"]),
            "validation_brier_vs_market": float(best["brier_vs_market"]),
        }
    improvement = default_brier[best["model"]] - float(best["brier"])

    config_path = out_dir / "hyperparam_sweep_best.json"
    with open(config_path, "w") as f:
        json.dump(best_config, f, indent=2)

    report = (
        "Hyperparameter sweep (validation only)\n"
        "Method: exhaustive fixed-seed grid on the pre-registered validation split. "
        "GBM early stopping used the latest 15% of training events; "
        "no event or row shuffling was used.\n"
        "Search space: GBM num_leaves={15,31,63} x learning_rate={0.01,0.03} x "
        "min_child_samples={100,200,400}; logistic C={0.01,0.1,1,10,100}. "
        f"Fixed seed: {SEED}. Market Brier: {market_score['brier']:.6f}.\n"
        f"Best: {best_config['model']} "
        + (
            f"num_leaves={best_config['num_leaves']}, "
            f"learning_rate={best_config['learning_rate']}, "
            f"min_child_samples={best_config['min_child_samples']}"
            if best_config["model"] == "gbm_residual"
            else f"C={best_config['C']}"
        )
        + f"\nValidation Brier: {best['brier']:.6f}; Brier vs market: "
        f"{best['brier_vs_market']:+.6f} (negative is better). "
        f"Improvement vs that model's current default: {improvement:+.6f} Brier.\n"
    )
    (out_dir / "hyperparam_sweep_summary.txt").write_text(report)

    print("\nTop 5 validation configurations:")
    print(top[
        ["model", "num_leaves", "learning_rate", "min_child_samples", "C",
         "brier", "brier_vs_market", "brier_improvement_vs_default",
         "ci_low", "ci_high", "p_value"]
    ].to_string(index=False))
    print("\nCurrent defaults:")
    default_columns = [
        "model", "num_leaves", "learning_rate", "min_child_samples", "C",
        "brier", "brier_vs_market", "brier_improvement_vs_default",
        "ci_low", "ci_high", "p_value",
    ]
    print(pd.concat([current_gbm, current_logreg])[default_columns].to_string(index=False))
    print(f"\n{report}")
    log.info("wrote %s", csv_path)
    log.info("wrote %s", config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(args.config))


if __name__ == "__main__":
    main()
