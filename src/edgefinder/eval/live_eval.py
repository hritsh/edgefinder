"""Score frozen live predictions against recorded outcomes (test set 2).

    python -m edgefinder.eval.live_eval   # -> results/live/summary.md

Each model version's predictions (live.predictions_dir/<version>/) are scored separately.
Predictions only exist inside live.eval_hours_to_close. The market baseline is the actual
snapshot price. Each (market, snapshot) pair is one row; the bootstrap resamples whole events.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.eval.metrics import backtest, bootstrap_diff, score

log = logging.getLogger(__name__)


def versions(cfg) -> list[str]:
    root = repo_path(cfg["live"]["predictions_dir"])
    return sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.parquet")))


def load_scored(cfg, version: str) -> pd.DataFrame:
    live = cfg["live"]
    files = sorted((repo_path(live["predictions_dir"]) / version).glob("*.parquet"))
    preds = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    outcomes = pd.read_parquet(repo_path(live["outcomes_path"]))
    outcomes = outcomes[outcomes["status"] == "resolved"][["market_id", "outcome", "resolved_at"]]
    df = preds.merge(outcomes, on="market_id")
    df = df[df["resolved_at"] > df["snapshot_ts"]]  # snapshot must predate resolution
    df["label"] = df["outcome"].astype(int)
    return df.reset_index(drop=True)


def write_version(f, cfg, version: str, df: pd.DataFrame) -> None:
    y = df["label"].to_numpy(dtype=float)
    market = df["snapshot_price"].to_numpy(dtype=float)
    model = df["model_prob"].to_numpy(dtype=float)
    boot = bootstrap_diff(df, model, market, n_boot=cfg["eval"]["n_boot"])
    table = pd.DataFrame([
        {"model": "market", **score(market, y)},
        {"model": f"gbm_residual ({version})", **score(model, y), **boot},
    ])
    f.write(f"\n## Model {version}\n\n")
    f.write(f"{len(df)} (market, snapshot) rows, {df['market_id'].nunique()} markets, ")
    f.write(f"{df['event_id'].nunique()} events, snapshots {df['snapshot_ts'].min():%Y-%m-%d}")
    f.write(f" to {df['snapshot_ts'].max():%Y-%m-%d}.\n\n")
    f.write(table.round(5).to_markdown(index=False))
    f.write("\n\nBacktest (model vs snapshot price):\n\n")
    bt = cfg["backtest"]
    for thr in bt["thresholds"]:
        r = backtest(market, model, y, thr, bt["cost_per_share"])
        f.write(f"- |edge| > {thr}: {r['n_bets']} bets, ROI {r['roi']:.3f}, ")
        f.write(f"hit rate {r['hit_rate']:.3f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    out = repo_path("results") / "live"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.md", "w") as f:
        f.write("# Live forward test (test set 2)\n")
        for version in versions(cfg):
            write_version(f, cfg, version, load_scored(cfg, version))
    log.info("wrote %s", out / "summary.md")


if __name__ == "__main__":
    main()
