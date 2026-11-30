"""Train every model and write comparison tables and plots.

    python -m edgefinder.eval.run_experiments           # train -> evaluate on val
    python -m edgefinder.eval.run_experiments --final   # train+val -> evaluate on test (once!)

GBM early stopping always uses the most recent 15% of training events, never the split being
reported. Outputs go to results/<split>/.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.data.splits import split_frames
from edgefinder.eval.metrics import (
    backtest,
    bootstrap_diff,
    calibration_table,
    score,
)
from edgefinder.features.question_type import market_type
from edgefinder.models.baselines import LogisticRecalibration, MarketPrice
from edgefinder.models.gbm import FEATURE_GROUPS, ResidualGBM

matplotlib.use("Agg")
log = logging.getLogger(__name__)


def early_stopping_split(train: pd.DataFrame, frac: float = 0.15):
    """Hold out the most recent `frac` of training events for early stopping."""
    event_close = train.groupby("event_id")["closed_time"].max().sort_values()
    late = set(event_close.index[int(len(event_close) * (1 - frac)) :])
    is_late = train["event_id"].isin(late)
    return train[~is_late], train[is_late]


def build_models() -> list[Any]:
    models: list[Any] = [MarketPrice(), LogisticRecalibration()]
    groups = list(FEATURE_GROUPS)
    for i in range(len(groups)):
        feats = [f for g in groups[: i + 1] for f in FEATURE_GROUPS[g]]
        models.append(ResidualGBM(feats, name="gbm_residual+" + "+".join(groups[: i + 1])))
    models.append(ResidualGBM(residual=False, name="gbm_scratch+all"))
    return models


def fit(model: Any, train: pd.DataFrame) -> Any:
    if isinstance(model, ResidualGBM):
        fit_part, es_part = early_stopping_split(train)
        return model.fit(fit_part, es_part)
    return model.fit(train)


def breakdown(df: pd.DataFrame, preds: dict[str, np.ndarray], by: str) -> pd.DataFrame:
    rows = []
    y = df["label"].to_numpy(dtype=float)
    for key, idx in df.groupby(by).indices.items():
        for name, p in preds.items():
            rows.append({by: key, "model": name, **score(p[idx], y[idx])})
    return pd.DataFrame(rows)


def calibration_plot(df: pd.DataFrame, preds: dict[str, np.ndarray], path: Path) -> None:
    y = df["label"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect")
    for name, p in preds.items():
        t = calibration_table(p, y)
        ax.plot(t["mean_pred"], t["frac_yes"], marker="o", ms=3, label=name)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency of YES")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg: dict[str, Any], final: bool) -> None:
    df = pd.read_parquet(repo_path(cfg["dataset"]["path"]))
    min_vol = cfg["history"]["min_volume_usd"]
    df = df[df["volume"] >= min_vol]
    s = split_frames(df, cfg)
    train = pd.concat([s["train"], s["val"]], ignore_index=True) if final else s["train"]
    evald = s["test"] if final else s["val"]
    name = "test" if final else "val"
    out = repo_path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    log.info("train %d rows / eval (%s) %d rows", len(train), name, len(evald))

    preds: dict[str, np.ndarray] = {}
    fitted: dict[str, Any] = {}
    for model in build_models():
        fitted[model.name] = fit(model, train)
        preds[model.name] = model.predict(evald)
        log.info("%s done", model.name)

    y = evald["label"].to_numpy(dtype=float)
    market = preds["market"]
    price = evald["price"].to_numpy(dtype=float)
    bt = cfg["backtest"]
    rows = []
    for m, p in preds.items():
        row: dict[str, Any] = {"model": m, **score(p, y)}
        if m != "market":
            row.update(bootstrap_diff(evald, p, market, n_boot=cfg["eval"]["n_boot"]))
            for thr in bt["thresholds"]:
                r = backtest(price, p, y, thr, bt["cost_per_share"])
                row[f"bets@{thr}"] = r["n_bets"]
                row[f"roi@{thr}"] = r["roi"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    main_models = ["market", "logreg", "gbm_residual+" + "+".join(cfg["model"]["feature_groups"])]
    main_preds = {k: preds[k] for k in main_models}
    evald = evald.assign(market_type=evald["question"].map(market_type))
    for by in ("horizon_h", "category", "market_type"):
        breakdown(evald, main_preds, by).to_csv(out / f"by_{by}.csv", index=False)
    vol_rows = []
    for v in cfg["eval"]["volume_thresholds"]:
        mask = (evald["volume"] >= v).to_numpy()
        for k, p in main_preds.items():
            vol_rows.append({"min_volume": v, "model": k, **score(p[mask], y[mask])})
    pd.DataFrame(vol_rows).to_csv(out / "by_min_volume.csv", index=False)
    calibration_plot(evald, main_preds, out / "calibration.png")
    # Paired test of the type feature: production model vs the same model without it.
    no_type = "gbm_residual+price_now+path+activity"
    type_test = None
    if main_models[-1] != no_type and no_type in preds:
        type_test = bootstrap_diff(evald, preds[main_models[-1]], preds[no_type],
                                   n_boot=cfg["eval"]["n_boot"])
    fitted[main_models[-1]].feature_importance().to_csv(out / "feature_importance.csv")

    with open(out / "summary.md", "w") as f:
        f.write(f"# Results on {name} split\n\n")
        f.write(f"Train rows: {len(train)}, eval rows: {len(evald)}, ")
        f.write(f"eval events: {evald['event_id'].nunique()}\n\n")
        f.write("brier_diff = model - market (negative is better); 95% CI and p-value from ")
        f.write(f"{cfg['eval']['n_boot']} event-level bootstrap resamples. ROI assumes a ")
        f.write(f"{bt['cost_per_share']}/share spread+fee haircut.\n\n")
        f.write(summary.round(5).to_markdown(index=False))
        f.write("\n")
        if type_test is not None:
            f.write(f"\n{main_models[-1]} vs {no_type}: brier_diff ")
            f.write(f"{type_test['brier_diff']:.5f} [{type_test['ci_low']:.5f}, ")
            f.write(f"{type_test['ci_high']:.5f}], p = {type_test['p_value']:.3f}\n")
    log.info("wrote %s", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--final", action="store_true", help="evaluate on the test split")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(args.config), args.final)


if __name__ == "__main__":
    main()
