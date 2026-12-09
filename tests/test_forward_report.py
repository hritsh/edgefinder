import pandas as pd

from edgefinder.eval.live_eval import classify


def test_prediction_freeze_boundaries():
    frame = pd.DataFrame(
        {
            "snapshot_ts": pd.to_datetime(["2026-12-01T10:00Z"] * 5, utc=True),
            "frozen_at": pd.to_datetime(
                [
                    "2026-12-01T10:02Z",
                    "2026-12-02T09:00Z",
                    "2026-12-01T12:00Z",
                    None,
                    "2026-12-01T09:00Z",
                ],
                utc=True,
            ),
            "resolved_at": pd.to_datetime(["2026-12-01T12:00Z"] * 5, utc=True),
        }
    )
    assert classify(frame).tolist() == [
        "Prospective",
        "Backfilled",
        "Saved after close",
        "Unverified",
        "Unverified",
    ]
