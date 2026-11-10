import pandas as pd

from edgefinder.live.resolve import parse_resolution
from edgefinder.live.snapshot import apply_filters, market_to_row
from edgefinder.sources.polymarket import parse_json_list

NOW = pd.Timestamp("2026-11-10T00:00:00Z")


def _market(**overrides):
    m = {
        "id": "1",
        "question": "Will it rain?",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["0.3", "0.7"]',
        "clobTokenIds": '["111", "222"]',
        "startDate": "2026-10-01T00:00:00Z",
        "endDate": "2026-11-20T00:00:00Z",
        "volumeNum": 50000,
        "liquidityNum": 5000,
        "events": [{"id": 9, "title": "Rain"}],
        "tags": [{"slug": "weather"}],
    }
    m.update(overrides)
    return m


def test_parse_json_list():
    assert parse_json_list('["a", "b"]') == ["a", "b"]
    assert parse_json_list(["a"]) == ["a"]
    assert parse_json_list(None) == []
    assert parse_json_list("not json") == []


def test_market_to_row_binary():
    row = market_to_row(_market(), NOW)
    assert row["price_yes"] == 0.3
    assert row["event_id"] == "9"
    assert row["token_id_yes"] == "111"
    assert row["tags"] == "weather"


def test_market_to_row_rejects_non_binary():
    m = _market(outcomes='["A", "B", "C"]', outcomePrices='["0.2", "0.3", "0.5"]')
    assert market_to_row(m, NOW) is None


def test_filters():
    filters = {
        "min_volume_usd": 10000,
        "min_liquidity_usd": 1000,
        "min_lifetime_days": 7,
        "max_days_to_close": 120,
    }
    rows = [
        market_to_row(_market(id="ok"), NOW),
        market_to_row(_market(id="low_vol", volumeNum=10), NOW),
        market_to_row(_market(id="short", startDate="2026-11-18T00:00:00Z"), NOW),
        market_to_row(_market(id="past", endDate="2026-11-01T00:00:00Z"), NOW),
        market_to_row(_market(id="far", endDate="2027-12-01T00:00:00Z"), NOW),
    ]
    kept = apply_filters(pd.DataFrame(rows), filters, NOW)
    assert list(kept["market_id"]) == ["ok"]


def test_parse_resolution():
    yes = parse_resolution(_market(closed=True, outcomePrices='["1", "0"]'), 0.99, NOW)
    assert yes["outcome"] == 1 and yes["status"] == "resolved"
    no = parse_resolution(_market(closed=True, outcomePrices='["0", "1"]'), 0.99, NOW)
    assert no["outcome"] == 0
    void = parse_resolution(
        _market(closed=True, outcomePrices='["0.5", "0.5"]', umaResolutionStatus="resolved"),
        0.99,
        NOW,
    )
    assert void["status"] == "void" and void["outcome"] is None
    # closed but not settled yet, or still open -> keep checking
    assert parse_resolution(_market(closed=True), 0.99, NOW) is None
    assert parse_resolution(_market(closed=False, outcomePrices='["1", "0"]'), 0.99, NOW) is None
