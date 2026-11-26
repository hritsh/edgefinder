"""Leakage guards: features never see data after T, and splits never share an event."""

import numpy as np
import pandas as pd

from edgefinder.data.build_dataset import rows_for_market
from edgefinder.data.splits import assign_splits
from edgefinder.features.price_path import observable, price_features

H3 = 10800
T0 = 1_700_000_000


def _series(prices, settle=None):
    df = pd.DataFrame({
        "timestamp": [T0 + i * H3 for i in range(len(prices))],
        "price": prices,
        "resolution_seconds": H3,
    })
    if settle is not None:
        last = {"timestamp": T0 + len(prices) * H3, "price": settle, "resolution_seconds": 0}
        df = pd.concat([df, pd.DataFrame([last])], ignore_index=True)
    return df


def test_observable_excludes_open_buckets_and_settlement():
    s = _series([0.4, 0.5, 0.6], settle=1.0)
    t = T0 + 2 * H3  # third bucket [T0+2*H3, T0+3*H3) has not closed yet
    vis = observable(s, t)
    assert list(vis["price"]) == [0.4, 0.5]
    assert (vis["resolution_seconds"] > 0).all()
    assert 1.0 not in observable(s, T0 + 100 * H3)["price"].tolist()


def test_features_invariant_to_future_data():
    """Changing anything after T must not change any feature at T."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.1, 0.9, size=200)
    t = T0 + 120 * H3
    future_changed = base.copy()
    future_changed[120:] = rng.uniform(0, 1, size=80)
    f1 = price_features(_series(base, settle=1.0), t)
    f2 = price_features(_series(future_changed, settle=0.0), t)
    assert f1 == f2


def test_current_price_overrides_stale_bucket():
    s = _series([0.4, 0.5, 0.6])
    t = T0 + 3 * H3
    assert price_features(s, t)["price"] == 0.6
    live = price_features(s, t, current_price=0.9)
    assert live["price"] == 0.9 and np.isclose(live["chg_1d"], 0.5)


def test_rows_require_market_open_at_t():
    end = pd.Timestamp(T0 + 100 * H3, unit="s", tz="UTC")
    m = pd.Series({
        "market_id": "1", "event_id": "e", "question": "q", "tags": "sports",
        "start_date": pd.Timestamp(T0, unit="s", tz="UTC"),  # 300h before end
        "end_date": end,
        "closed_time": end - pd.Timedelta(hours=48),  # resolved early
        "neg_risk": False, "volume": 1e5, "outcome": 1,
    })
    rows = rows_for_market(m, _series([0.5] * 100, settle=1.0), [168, 72, 24], {})
    assert [r["horizon_h"] for r in rows] == [168, 72]  # 24h before end is after the close
    for r in rows:  # T snaps back to a bucket close, so the price is never stale
        assert (r["pred_time"].value // 10**9 - T0) % H3 == 0
        assert r["hours_to_close"] >= r["horizon_h"]


def test_splits_never_share_events():
    cfg = {"splits": {"val_start": "2026-07-01T00:00:00Z", "test_start": "2026-09-01T00:00:00Z"}}
    df = pd.DataFrame({
        "event_id": ["a", "a", "b", "c", "c"],
        "closed_time": pd.to_datetime([
            "2026-05-01", "2026-09-15",  # event a straddles the boundary -> all test
            "2026-07-15",
            "2026-01-01", "2026-02-01",
        ], utc=True),
    })
    split = assign_splits(df, cfg)
    assert split.groupby(df["event_id"]).nunique().max() == 1
    assert list(split) == ["test", "test", "val", "train", "train"]
