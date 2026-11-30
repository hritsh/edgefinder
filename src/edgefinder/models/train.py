"""Train the production residual GBM and save it for live use.

    python -m edgefinder.models.train            # train+val -> artifacts/gbm_residual.txt (+ .json)
    python -m edgefinder.models.train --deploy   # all data, only after the final test run

By default every training event closed before splits.test_start, which is before the first live
snapshot, so the model has never seen any live-test outcome. --deploy refits on every split
(standard once the test set has been scored) so the live model sees the newest market types;
its train_cutoff is the latest close time in the data, and live.predict only scores snapshots
taken after that cutoff.
"""

from __future__ import annotations

import argparse
import json
import logging

import lightgbm as lgb
import pandas as pd

from edgefinder.config import load_config, repo_path
from edgefinder.data.splits import split_frames
from edgefinder.eval.run_experiments import early_stopping_split
from edgefinder.models.gbm import FEATURE_GROUPS, ResidualGBM

log = logging.getLogger(__name__)
ARTIFACT = "artifacts/gbm_residual"


def save(model: ResidualGBM, cutoff: str, version: str) -> None:
    path = repo_path(ARTIFACT)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert model.booster is not None
    model.booster.save_model(f"{path}.txt", num_iteration=model.booster.best_iteration or None)
    meta = {
        "version": version,
        "features": model.features,
        "residual": model.residual,
        "train_cutoff": cutoff,
    }
    with open(f"{path}.json", "w") as f:
        json.dump(meta, f, indent=2)


def load() -> ResidualGBM:
    path = repo_path(ARTIFACT)
    with open(f"{path}.json") as f:
        meta = json.load(f)
    model = ResidualGBM(meta["features"], residual=meta["residual"], name="gbm_residual")
    model.version = meta.get("version", "v1")
    model.train_cutoff = pd.Timestamp(meta["train_cutoff"])
    model.booster = lgb.Booster(model_file=f"{path}.txt")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--deploy", action="store_true", help="train on every split")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    df = pd.read_parquet(repo_path(cfg["dataset"]["path"]))
    df = df[df["volume"] >= cfg["history"]["min_volume_usd"]]
    s = split_frames(df, cfg)
    version = cfg["model"]["version"]
    if args.deploy:
        if not repo_path("results/test/summary.md").exists():
            raise SystemExit("run `run_experiments --final` before training a deploy model")
        train = pd.concat(s.values(), ignore_index=True)
        cutoff = train["closed_time"].max().isoformat()
        version = f"{version}-deploy"
    else:
        train = pd.concat([s["train"], s["val"]], ignore_index=True)
        cutoff = cfg["splits"]["test_start"]
    features = [f for g in cfg["model"]["feature_groups"] for f in FEATURE_GROUPS[g]]
    model = ResidualGBM(features).fit(*early_stopping_split(train))
    save(model, cutoff, version)
    log.info("trained on %d rows; saved %s", len(train), ARTIFACT)


if __name__ == "__main__":
    main()
