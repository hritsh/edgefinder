import pandas as pd
import pytest

from edgefinder.data.build_dataset import event_start_dates, rows_for_market
from edgefinder.data.pull_kalshi import candidate_series, keep_market, select_markets
from edgefinder.features.price_path import observable, price_features
from edgefinder.sources.kalshi import (
    MARKET_COLUMNS,
    KalshiClient,
    candle_price,
    dollar_volume,
    flatten_candles,
    hourly_to_series,
    market_row,
    question_text,
)

B = 10800  # 3h buckets
SERIES = {"ticker": "KXRT", "category": "Entertainment", "frequency": "custom"}
K = {"min_close": "2026-09-28T00:00:00Z", "min_lifetime_days": 7, "min_volume_usd": 10000,
     "max_per_series": 2, "max_markets": 3, "seed": 441}


def _market(**overrides):
    m = {
        "ticker": "KXRT-VIO-90",
        "event_ticker": "KXRT-VIO",
        "market_type": "binary",
        "title": "Violent Night 2 Rotten Tomatoes score?",
        "yes_sub_title": "Above 90",
        "result": "yes",
        "open_time": "2026-10-19T19:39:00Z",
        "expected_expiration_time": "2026-12-07T15:00:00Z",
        "close_time": "2026-12-07T15:00:00Z",
        "volume_fp": "104350.65",
    }
    m.update(overrides)
    return m


def _candle(end_ts, close=None, previous=None, mean=None, volume=0.0, bid=None, ask=None,
            historical=False):
    suffix = "" if historical else "_dollars"
    price = {}
    if close is not None:
        price[f"close{suffix}"] = str(close)
    if previous is not None:
        price[f"previous{suffix}"] = str(previous)
    if mean is not None:
        price[f"mean{suffix}"] = str(mean)
    vol_key = "volume" if historical else "volume_fp"
    return {"end_period_ts": end_ts, "price": price, vol_key: str(volume),
            "yes_bid": {f"close{suffix}": str(bid)} if bid is not None else {},
            "yes_ask": {f"close{suffix}": str(ask)} if ask is not None else {}}


def test_market_row_maps_fields():
    row = market_row(_market(), SERIES)
    assert list(row) == MARKET_COLUMNS
    assert row["market_id"] == "KXRT-VIO-90" and row["event_id"] == "KXRT-VIO"
    assert row["outcome"] == 1 and row["category"] == "culture"
    assert row["question"] == "Violent Night 2 Rotten Tomatoes score? Above 90"
    # Horizons come from the scheduled end, not when trading stopped.
    early = market_row(
        _market(expected_expiration_time="2026-12-06T19:30:00Z",
                close_time="2026-12-06T18:22:19Z"),
        SERIES,
    )
    assert early["end_date"] == pd.Timestamp("2026-12-06T19:30:00Z")
    assert early["closed_time"] == pd.Timestamp("2026-12-06T18:22:19Z")


def test_market_row_drops_unusable():
    assert market_row(_market(result=""), SERIES) is None  # unsettled
    assert market_row(_market(result="void"), SERIES) is None
    assert market_row(_market(market_type="scalar"), SERIES) is None
    assert market_row(_market(mve_collection_ticker="KXMVE-R"), SERIES) is None  # parlay
    assert market_row(_market(expected_expiration_time=None), SERIES) is None


def test_question_text_does_not_repeat_label():
    assert question_text({"title": "Seattle wins", "yes_sub_title": "Seattle"}) == "Seattle wins"


def test_keep_market_filters():
    ok = market_row(_market(), SERIES)
    assert keep_market(ok, K)
    assert not keep_market(None, K)
    assert not keep_market(market_row(_market(close_time="2026-09-20T00:00:00Z"), SERIES), K)
    assert not keep_market(market_row(_market(open_time="2026-12-03T00:00:00Z"), SERIES), K)
    assert not keep_market(market_row(_market(volume_fp="900"), SERIES), K)


def test_candidate_series_skips_frequent():
    series = [{"ticker": "B", "frequency": "weekly"}, {"ticker": "A", "frequency": "hourly"},
              {"ticker": "C", "frequency": "one_off"}, {"ticker": "B", "frequency": "weekly"}]
    out = candidate_series(series, ["hourly", "daily", "fifteen_min"])
    assert out["ticker"].to_list() == ["B", "C"]


def test_select_markets_caps_and_is_deterministic():
    markets = pd.DataFrame({"market_id": list("abcdef"), "series_ticker": list("xxxxyz")})
    first = select_markets(markets, K)
    assert len(first) == 3
    assert (first["series_ticker"] == "x").sum() <= 2
    assert first["market_id"].to_list() == select_markets(markets, K)["market_id"].to_list()


def test_candle_price_falls_back_to_previous_trade():
    assert candle_price(_candle(3600, close=0.4, previous=0.3)) == 0.4
    assert candle_price(_candle(3600, previous=0.3)) == 0.3
    assert candle_price(_candle(3600)) is None
    assert candle_price(_candle(3600, close=0.55, historical=True)) == 0.55


def test_flatten_and_dollar_volume():
    candles = [_candle(3600, close=0.5, mean=0.5, volume=100, bid=0.49, ask=0.51),
               _candle(7200, previous=0.5, volume=0, historical=True)]
    hourly = flatten_candles("m", candles)
    assert hourly["traded"].to_list() == [True, False]
    assert hourly["yes_ask"].iloc[0] == 0.51
    assert dollar_volume(hourly) == pytest.approx(50.0)


def test_hourly_to_series_buckets_and_fills_gaps():
    # Trades in the hours ending at 1h and 2h (bucket 0) and 8h (bucket 2); none in bucket 1.
    hourly = flatten_candles("m", [_candle(3600, close=0.2), _candle(7200, close=0.3),
                                   _candle(8 * 3600, close=0.6)])
    s = hourly_to_series(hourly, B, until_ts=4 * B)
    assert s["timestamp"].to_list() == [0, B, 2 * B, 3 * B]
    assert s["price"].to_list() == [0.3, 0.3, 0.6, 0.6]  # latest hour wins, gaps carry forward
    assert (s["resolution_seconds"] == B).all()
    # The fill stops at the last bucket that ends by the market's close.
    assert hourly_to_series(hourly, B, until_ts=3 * B + 100)["timestamp"].max() == 2 * B


def test_no_lookahead_from_later_candles():
    """Features at T must not change when candles after T are added."""
    early = [_candle(h * 3600, close=0.3 + 0.001 * h) for h in range(1, 60)]
    late = [_candle(h * 3600, close=0.99) for h in range(60, 80)]
    t = 15 * B  # 45h: inside the early candles
    s_early = hourly_to_series(flatten_candles("m", early), B)
    s_all = hourly_to_series(flatten_candles("m", early + late), B)
    assert price_features(s_early, t) == price_features(s_all, t)
    # And nothing observable at T ends after T.
    obs = observable(s_all, t)
    assert (obs["timestamp"] + obs["resolution_seconds"] <= t).all()


def test_rows_use_scheduled_end_and_require_open_market():
    row = market_row(
        _market(open_time="2026-11-20T00:00:00Z", expected_expiration_time="2026-12-06T19:30:00Z",
                close_time="2026-12-05T00:00:00Z"),  # trading stopped 1.8 days early
        SERIES,
    )
    m = pd.DataFrame([row]).assign(tags="", volume=50000.0)
    start = int(row["start_date"].timestamp())
    candles = [_candle(start + h * 3600, close=0.4) for h in range(1, 24 * 15)]
    series = hourly_to_series(flatten_candles(row["market_id"], candles), B,
                              until_ts=int(row["closed_time"].timestamp()))
    rows = rows_for_market(next(m.itertuples(index=False)), series, [168, 72, 24],
                           event_start_dates(m))
    # 24h before the scheduled end the market had already closed, so that row is dropped.
    assert sorted(r["horizon_h"] for r in rows) == [72, 168]
    for r in rows:
        assert r["pred_time"] < row["closed_time"]
        assert r["hours_to_close"] >= 72


def test_rate_limiter_backs_off_and_recovers():
    client = KalshiClient(max_requests_per_s=10)
    client._adapt(throttled=True)
    assert client.requests_per_s == pytest.approx(10 / 1.5)
    for _ in range(1000):
        client._adapt(throttled=False)
    assert client.requests_per_s == pytest.approx(10)  # never faster than the configured cap


def _http_error(status):
    import requests

    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(response=resp)


def test_get_candles_falls_back_to_historical(monkeypatch):
    client = KalshiClient()
    calls = []

    def fake_get(path, params=None):
        calls.append(path)
        if path.startswith("/series/"):
            raise _http_error(404)
        return {"candlesticks": [_candle(3600, close=0.5, historical=True)]}

    monkeypatch.setattr(client, "_get", fake_get)
    assert len(client.get_candles("S", "T", 0, 7200)) == 1
    assert calls == ["/series/S/markets/T/candlesticks", "/historical/markets/T/candlesticks"]


def test_get_candles_missing_everywhere_returns_empty(monkeypatch):
    client = KalshiClient()

    def fake_get(path, params=None):
        raise _http_error(404)

    monkeypatch.setattr(client, "_get", fake_get)
    assert client.get_candles("S", "T", 0, 7200) == []
