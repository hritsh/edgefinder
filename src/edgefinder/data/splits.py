"""Event-level time splits.

Every event is assigned to exactly one split by the close time of its last market, so sibling
markets never straddle train/val/test, and every training event closed before any validation or
test event.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

SPLITS = ("train", "val", "test")


def assign_splits(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    val_start = pd.Timestamp(cfg["splits"]["val_start"])
    test_start = pd.Timestamp(cfg["splits"]["test_start"])
    event_close = df.groupby("event_id")["closed_time"].transform("max")
    split = pd.Series("train", index=df.index)
    split[event_close >= val_start] = "val"
    split[event_close >= test_start] = "test"
    return split


def split_frames(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    split = assign_splits(df, cfg)
    return {name: df[split == name].reset_index(drop=True) for name in SPLITS}
