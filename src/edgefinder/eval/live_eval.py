"""Score frozen live predictions against recorded outcomes (test set 2).

    python -m edgefinder.eval.live_eval   # -> results/live/summary.md

Only rows inside live.eval_hours_to_close are scored. The market baseline is the actual
snapshot price. Each (market, snapshot) pair is one row; the bootstrap resamples whole events.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.eval.metrics import backtest, bootstrap_diff, score

log = logging.getLogger(__name__)


def load_scored(cfg) -> pd.DataFrame:
    live = cfg["live"]
    files = sorted(repo_path(live["predictions_dir"]).glob("*.parquet"))
    preds = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    outcomes = pd.read_parquet(repo_path(live["outcomes_path"]))
    outcomes = outcomes[outcomes["status"] == "resolved"][["market_id", "outcome", "resolved_at"]]
    df = preds[preds["in_eval_range"]].merge(outcomes, on="market_id")
    df = df[df["resolved_at"] > df["snapshot_ts"]]  # snapshot must predate resolution
    df["label"] = df["outcome"].astype(int)
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    df = load_scored(cfg)
    y = df["label"].to_numpy(dtype=float)
    market = df["snapshot_price"].to_numpy(dtype=float)
    model = df["model_prob"].to_numpy(dtype=float)
    boot = bootstrap_diff(df, model, market, n_boot=cfg["eval"]["n_boot"])
    bt = cfg["backtest"]
    table = pd.DataFrame([
        {"model": "market", **score(market, y)},
        {"model": "gbm_residual", **score(model, y), **boot},
    ])
    out = repo_path("results") / "live"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.md", "w") as f:
        f.write("# Live forward test (test set 2)\n\n")
        f.write(f"{len(df)} (market, snapshot) rows, {df['market_id'].nunique()} markets, ")
        f.write(f"{df['event_id'].nunique()} events, snapshots {df['snapshot_ts'].min():%Y-%m-%d}")
        f.write(f" to {df['snapshot_ts'].max():%Y-%m-%d}.\n\n")
        f.write(table.round(5).to_markdown(index=False))
        f.write("\n\nBacktest (model vs snapshot price):\n\n")
        for thr in bt["thresholds"]:
            r = backtest(market, model, y, thr, bt["cost_per_share"])
            f.write(f"- |edge| > {thr}: {r['n_bets']} bets, ROI {r['roi']:.3f}, ")
            f.write(f"hit rate {r['hit_rate']:.3f}\n")
    log.info("wrote %s", out / "summary.md")


if __name__ == "__main__":
    main()
