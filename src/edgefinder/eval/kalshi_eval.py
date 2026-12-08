"""Cross-platform test: score the frozen live model (trained on Polymarket only) on Kalshi.

    python -m edgefinder.eval.kalshi_eval   # -> results/kalshi/

Rows come from data/pull_kalshi.py and are built exactly like the Polymarket dataset. The model
is the saved artifact (artifacts/gbm_residual.*), unchanged: no Kalshi data is used for fitting
or for choosing anything, so this measures how well the Polymarket-learned correction transfers.
The baseline is the Kalshi price at T. Brier differences use the event-level bootstrap.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.eval.metrics import bootstrap_diff, score
from edgefinder.eval.run_experiments import calibration_plot
from edgefinder.features.question_type import market_types
from edgefinder.models import train

log = logging.getLogger(__name__)
# Groups with fewer events than this get scores but no bootstrap CI.
MIN_EVENTS_FOR_CI = 30


def by_group(df: pd.DataFrame, model: np.ndarray, by: str, n_boot: int) -> pd.DataFrame:
    rows = []
    market = df["price"].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=float)
    for key, idx in df.groupby(by, observed=True).indices.items():
        sub = df.iloc[idx]
        row: dict[str, Any] = {
            by: key,
            "n": len(idx),
            "n_events": sub["event_id"].nunique(),
            "yes_rate": float(y[idx].mean()),
            "brier_market": score(market[idx], y[idx])["brier"],
            "brier_model": score(model[idx], y[idx])["brier"],
        }
        row["brier_diff"] = row["brier_model"] - row["brier_market"]
        if row["n_events"] >= MIN_EVENTS_FOR_CI:
            boot = bootstrap_diff(sub, model[idx], market[idx], n_boot=n_boot)
            row.update(ci_low=boot["ci_low"], ci_high=boot["ci_high"], p_value=boot["p_value"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def run(cfg: dict[str, Any]) -> None:
    df = pd.read_parquet(repo_path(cfg["kalshi"]["dataset_path"]))
    model = train.load()
    # Out-of-sample guard: every Kalshi market closed after the model's training cutoff.
    assert (df["closed_time"] > model.train_cutoff).all(), "Kalshi rows overlap training period"
    df["market_type"] = market_types(df["question"])
    p_model = model.predict(df)
    market = df["price"].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=float)
    n_boot = cfg["eval"]["n_boot"]

    boot = bootstrap_diff(df, p_model, market, n_boot=n_boot)
    table = pd.DataFrame([
        {"model": "Kalshi price", **score(market, y)},
        {"model": f"gbm_residual ({model.version}, frozen)", **score(p_model, y), **boot},
    ])
    out = repo_path("results") / "kalshi"
    out.mkdir(parents=True, exist_ok=True)
    groups = {
        "category": "kalshi_category",
        "horizon": "horizon_h",
        "market_type": "market_type",
    }
    tables = {name: by_group(df, p_model, col, n_boot) for name, col in groups.items()}
    for name, t in tables.items():
        t.to_csv(out / f"by_{name}.csv", index=False)
    calibration_plot(
        df, {"Kalshi price": market, f"model {model.version}": p_model}, out / "calibration.png"
    )

    with open(out / "summary.md", "w") as f:
        f.write("# Cross-platform test: frozen Polymarket model on Kalshi\n\n")
        f.write(
            f"{len(df)} (market, horizon) rows, {df['market_id'].nunique()} markets, "
            f"{df['event_id'].nunique()} events, {df['series_ticker'].nunique()} series; "
            f"markets closed {df['closed_time'].min():%Y-%m-%d} to "
            f"{df['closed_time'].max():%Y-%m-%d} (model trained on Polymarket events closing "
            f"before {model.train_cutoff:%Y-%m-%d}).\n\n"
        )
        f.write(
            "brier_diff = model - Kalshi price (negative is better); 95% CI and p-value from "
            f"{n_boot} event-level bootstrap resamples.\n\n"
        )
        f.write(table.round(5).to_markdown(index=False))
        cols = ["n", "n_events", "yes_rate", "brier_market", "brier_model", "brier_diff",
                "ci_low", "ci_high", "p_value"]
        for name, t in tables.items():
            f.write(f"\n\n## By {name.replace('_', ' ')}\n\n")
            first = groups[name]
            show = [first] + [c for c in cols if c in t.columns]
            f.write(t[show].round(5).to_markdown(index=False))
        f.write("\n")
    log.info("wrote %s", out / "summary.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(args.config))


if __name__ == "__main__":
    main()
