import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from edgefinder.models.text_models import ResidualMLP  # noqa: E402


def test_untrained_mlp_predicts_market_price():
    df = pd.DataFrame(
        {
            "price": [0.1, 0.5, 0.9],
            "hours_to_close": [24.0, 72.0, 168.0],
            "question": ["a", "b", "c"],
            "label": [0, 1, 1],
        }
    )
    m = ResidualMLP(["price", "hours_to_close"], use_text=False)
    m.fill = np.zeros(2, dtype=np.float32)
    m.mean, m.std = np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32)
    m.net = m._build(2)
    np.testing.assert_allclose(m.predict(df), df["price"], rtol=1e-5)
