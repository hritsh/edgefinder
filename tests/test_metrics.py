import numpy as np
import pandas as pd

from edgefinder.eval.metrics import backtest, bootstrap_diff, brier, ece


def test_brier_and_ece():
    y = np.array([1, 0, 1, 0])
    assert brier(y.astype(float), y) == 0
    assert brier(np.full(4, 0.5), y) == 0.25
    assert ece(np.full(4, 0.5), y) == 0


def test_bootstrap_detects_clear_improvement():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000).astype(float)
    df = pd.DataFrame({"label": y, "event_id": np.arange(2000) // 2})
    res = bootstrap_diff(df, 0.8 * y + 0.1, np.full(2000, 0.5), n_boot=200)
    assert res["ci_high"] < 0 and res["p_value"] <= 0.01


def test_backtest_costs():
    # Model says 0.9 on a 0.5 market that resolves YES: buy at 0.5 + 0.02, payout 1.
    res = backtest(np.array([0.5]), np.array([0.9]), np.array([1.0]), 0.05, 0.02)
    assert res["n_bets"] == 1 and np.isclose(res["roi"], 1 / 0.52 - 1)
