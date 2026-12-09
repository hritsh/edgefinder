"""Score frozen live predictions against recorded outcomes (test set 2).

    python -m edgefinder.eval.live_eval   # -> results/live/summary.md

Each model version's predictions (live.predictions_dir/<version>/) are scored separately.
Predictions only exist inside live.eval_hours_to_close. The market baseline is the actual
snapshot price. Each (market, snapshot) pair is one row; the bootstrap resamples whole events.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from io import StringIO

import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.eval.metrics import backtest, bootstrap_diff, score

log = logging.getLogger(__name__)


def versions(cfg) -> list[str]:
    root = repo_path(cfg["live"]["predictions_dir"])
    return sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.parquet")))


def freeze_time(path):
    """Use the commit that last changed these bytes, following the legacy v1 rename."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=path.parent, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        if git("rev-parse", "--is-shallow-repository") != "false":
            return pd.NaT
        if git("status", "--porcelain", "--", path.name):
            return pd.NaT
        stamp = git("log", "-1", "--no-renames", "--format=%cI", "--", path.name)
        if path.parent.name == "v1":
            # Before versioning, the deployed v1 files lived directly under predictions/.
            # Only inherit an older timestamp when the archived bytes match exactly.
            legacy = "../" + path.name
            prior = git(
                "log", "-1", "--no-renames", "--diff-filter=AM", "--format=%H", "--", legacy
            )
            if prior and git("rev-parse", f"{prior}:./{legacy}") == git("hash-object", path.name):
                stamp = git("show", "-s", "--format=%cI", prior)
        return pd.to_datetime(stamp, utc=True, errors="coerce")
    except (OSError, subprocess.CalledProcessError):
        return pd.NaT


def classify(frame):
    snap = frame["snapshot_ts"]
    frozen = frame["frozen_at"]
    cohort = pd.Series("Unverified", index=frame.index)
    cohort.loc[frozen.dt.normalize() > snap.dt.normalize()] = "Backfilled"
    same_day = (frozen >= snap) & (frozen.dt.normalize() == snap.dt.normalize())
    cohort.loc[same_day] = "Prospective"
    cohort.loc[same_day & (frozen >= frame["resolved_at"])] = "Saved after close"
    return cohort


def load_predictions(cfg, version):
    live = cfg["live"]
    files = sorted((repo_path(live["predictions_dir"]) / version).glob("*.parquet"))
    preds = pd.concat(
        [pd.read_parquet(f).assign(frozen_at=freeze_time(f)) for f in files], ignore_index=True
    )
    preds["frozen_at"] = pd.to_datetime(preds["frozen_at"], utc=True)
    path = repo_path(live["outcomes_path"])
    cols = ["market_id", "outcome", "resolved_at", "status"]
    outcomes = pd.read_parquet(path, columns=cols) if path.exists() else pd.DataFrame(columns=cols)
    df = preds.merge(outcomes, on="market_id", how="left", validate="many_to_one")
    df["status"] = df["status"].fillna("pending")
    df["resolved_at"] = pd.to_datetime(df["resolved_at"], utc=True)
    df["cohort"] = classify(df)
    return df


def write_version(f, cfg, version, predictions):
    f.write(f"\n## Model {version}\n")
    for cohort, group in predictions.groupby("cohort", sort=False):
        counts = group.drop_duplicates("market_id")["status"].value_counts()
        f.write(f"\n### {cohort}\n\n")
        f.write(", ".join(f"{counts.get(k, 0):,} {k}" for k in ("resolved", "pending", "void")))
        f.write(" unique markets.\n\n")
        eligible = (group["status"] == "resolved") & (group["resolved_at"] > group["snapshot_ts"])
        if cohort in ("Prospective", "Backfilled") and eligible.any():
            scored = group.loc[eligible].assign(label=group.loc[eligible, "outcome"].astype(int))
            write_scores(f, cfg, version, scored)


def write_scores(f, cfg, version, df):
    y = df["label"].to_numpy(dtype=float)
    market = df["snapshot_price"].to_numpy(dtype=float)
    model = df["model_prob"].to_numpy(dtype=float)
    boot = bootstrap_diff(df, model, market, n_boot=cfg["eval"]["n_boot"])
    table = pd.DataFrame(
        [
            {"model": "market", **score(market, y)},
            {"model": f"gbm_residual ({version})", **score(model, y), **boot},
        ]
    )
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
    report = StringIO()
    report.write("# Live forward test (test set 2)\n\n")
    report.write(
        "Prospective predictions were committed on the UTC snapshot day. "
        "Scoring requires a recorded close after the commit. Backfilled files were "
        "committed on a later UTC day. Coverage counts distinct predicted markets "
        "within each group. A market can appear in multiple groups.\n"
    )
    for version in versions(cfg):
        write_version(report, cfg, version, load_predictions(cfg, version))
    (out / "summary.md").write_text(report.getvalue().rstrip() + "\n")
    log.info("wrote %s", out / "summary.md")


if __name__ == "__main__":
    main()
