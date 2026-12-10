import numpy as np
import pandas as pd

from edgefinder.eval.live_backtest import _cell, _trades


def test_share_trades_and_event_bootstrap_roi():
    population = pd.DataFrame(
        {
            "event_id": ["yes-event", "no-event"],
            "market_id": ["yes-market", "no-market"],
            "snapshot_price": [0.4, 0.6],
            "model_prob": [0.7, 0.3],
            "label": [1, 1],
        }
    )

    trades = _trades(population, edge_threshold=0.1, cost=0.02)

    assert trades["side"].tolist() == ["YES", "NO"]
    assert np.allclose(trades["stake"], [0.42, 0.42])
    assert np.allclose(trades["profit"], [0.58, -0.42])

    result = _cell(
        population,
        trades,
        edge_threshold=0.1,
        cost=0.02,
        rng=np.random.default_rng(441),
        n_boot=1000,
    )

    assert result["n_bets"] == 2
    assert result["n_events_bet"] == 2
    assert np.isclose(result["total_roi"], 0.16 / 0.84)
    assert result["roi_ci_low"] < 0 < result["roi_ci_high"]


def test_no_bets_have_undefined_roi_and_interval():
    population = pd.DataFrame(
        {
            "event_id": ["event"],
            "market_id": ["market"],
            "snapshot_price": [0.5],
            "model_prob": [0.55],
            "label": [1],
        }
    )
    trades = _trades(population, edge_threshold=0.1, cost=0.02)

    result = _cell(
        population,
        trades,
        edge_threshold=0.1,
        cost=0.02,
        rng=np.random.default_rng(441),
        n_boot=100,
    )

    assert result["n_bets"] == 0
    assert np.isnan(result["total_roi"])
    assert np.isnan(result["roi_ci_low"])
    assert np.isnan(result["roi_ci_high"])
