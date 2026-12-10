"""Kalshi public market-data client (no API key needed) and parsers into our schemas.

Endpoints used (trade-api v2):
- `/series`: every series (a recurring market family) with its category and frequency.
- `/markets` and `/historical/markets`: market metadata with cursor pagination. Markets settled
  before the exchange's historical cutoff (`/historical/cutoff`, ~2 months back) are served only
  by the historical endpoint, so both are queried.
- `/series/{series}/markets/{ticker}/candlesticks`: hourly candles for live and historical
  markets. Hours without any activity are omitted. A candle's `price.close` is the last trade in
  that hour, and is missing when nothing traded; `price.previous` is the last trade before it.

Field semantics that matter for leakage: `close_time` is when trading actually stopped, and
moves earlier when a market closes on its result (e.g. a game ending), so it is NOT used for
horizons. The scheduled end is `expected_expiration_time` (the Polymarket `end_date` analogue).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}
HOUR = 3600
# Long candle requests are split into windows of this many days.
CANDLE_WINDOW_DAYS = 150

# Kalshi series category -> our coarse categories (features/market_info.CATEGORIES).
CATEGORY_MAP: dict[str, str] = {
    "Sports": "sports",
    "Crypto": "crypto",
    "Economics": "economy",
    "Financials": "economy",
    "Commodities": "economy",
    "Companies": "economy",
    "Science and Technology": "tech",
    "World": "geopolitics",
    "Politics": "politics",
    "Elections": "politics",
    "Entertainment": "culture",
    "Mentions": "culture",
    "Culture": "culture",
    "Social": "culture",
}


class KalshiClient:
    def __init__(
        self,
        base: str = "https://api.elections.kalshi.com/trade-api/v2",
        page_size: int = 1000,
        max_requests_per_s: float = 9,
        max_retries: int = 5,
        timeout_s: float = 30,
    ) -> None:
        self.base = base.rstrip("/")
        self.page_size = page_size
        # One rate shared by every thread using this client. It starts at max_requests_per_s,
        # backs off on each 429 and recovers slowly, since Kalshi's unauthenticated limit
        # isn't documented and bursts above ~10/s get rejected.
        self._min_interval = 1 / max_requests_per_s
        self._interval = self._min_interval
        self._next_slot = 0.0
        self._lock = threading.Lock()
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "edgefinder (UIUC CS 441 course project)"

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> KalshiClient:
        k = cfg["kalshi"]
        return cls(
            base=k["base"],
            page_size=k["page_size"],
            max_requests_per_s=k["max_requests_per_s"],
            max_retries=k["max_retries"],
            timeout_s=k["timeout_s"],
        )

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET with exponential backoff. Raises after max_retries so callers fail loudly."""
        url = f"{self.base}{path}"
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_s)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                log.warning("request error %s (attempt %d): %s", url, attempt + 1, exc)
            else:
                if resp.status_code not in RETRY_STATUS:
                    resp.raise_for_status()
                    self._adapt(throttled=False)
                    return resp.json()
                if resp.status_code == 429:
                    self._adapt(throttled=True)
                if attempt == self.max_retries:
                    resp.raise_for_status()
                log.debug("HTTP %d from %s (attempt %d)", resp.status_code, url, attempt + 1)
            time.sleep(min(2**attempt, 60))
        raise RuntimeError("unreachable")

    def _wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._interval
        if wait > 0:
            time.sleep(wait)

    def _adapt(self, throttled: bool) -> None:
        with self._lock:
            if throttled:
                self._interval = min(self._interval * 1.5, 5.0)
            else:
                self._interval = max(self._min_interval, self._interval * 0.98)

    @property
    def requests_per_s(self) -> float:
        return 1 / self._interval

    def get_series(self) -> list[dict[str, Any]]:
        return self._get("/series").get("series") or []

    def iter_markets(
        self, historical: bool = False, max_pages: int | None = None, **filters: Any
    ) -> Iterator[dict[str, Any]]:
        """Yield markets matching `filters` from the live or historical endpoint.

        Stops after `max_pages` pages if given (logged), as a guard against generator series
        that list hundreds of thousands of markets.
        """
        path = "/historical/markets" if historical else "/markets"
        cursor: str | None = None
        pages = 0
        while True:
            params = {"limit": self.page_size, **filters}
            if cursor:
                params["cursor"] = cursor
            page = self._get(path, params)
            pages += 1
            yield from page.get("markets") or []
            cursor = page.get("cursor")
            if not cursor:
                return
            if pages >= 5:
                log.info("%s %s: page %d", path, filters, pages)
            if max_pages is not None and pages >= max_pages:
                log.warning("%s %s: stopped after %d pages", path, filters, pages)
                return

    def get_candles(
        self, series: str, ticker: str, start_ts: int, end_ts: int, period_min: int = 60
    ) -> list[dict[str, Any]]:
        """Candles for one market between two epoch-second times, oldest first.

        Tries the series endpoint first; some markets settled before the historical cutoff
        are only on `/historical/markets/{ticker}/candlesticks` (404 on the series one).
        Returns [] if neither endpoint has the market.
        """
        paths = [
            f"/series/{series}/markets/{ticker}/candlesticks",
            f"/historical/markets/{ticker}/candlesticks",
        ]
        for path in paths:
            try:
                out = self._candles_from(path, start_ts, end_ts, period_min)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    continue
                raise
            break
        else:
            log.warning("no candles for %s on either endpoint", ticker)
            return []
        # Windows share their boundary, so drop a repeated candle.
        seen: set[int] = set()
        return [c for c in out if not (c["end_period_ts"] in seen or seen.add(c["end_period_ts"]))]

    def _candles_from(
        self, path: str, start_ts: int, end_ts: int, period_min: int
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        window = CANDLE_WINDOW_DAYS * 86400
        lo = start_ts
        while lo < end_ts:
            hi = min(lo + window, end_ts)
            params = {"start_ts": lo, "end_ts": hi, "period_interval": period_min}
            out.extend(self._get(path, params).get("candlesticks") or [])
            lo = hi
        return out


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ts(value: Any) -> pd.Timestamp | None:
    if not value:
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def question_text(m: dict[str, Any]) -> str:
    """Title plus the YES label if the title doesn't already name it ("RT score?" + "Above 90")."""
    title = (m.get("title") or "").strip()
    label = (m.get("yes_sub_title") or "").strip()
    if label and label.lower() not in title.lower():
        return f"{title} {label}"
    return title


MARKET_COLUMNS = [
    "platform", "market_id", "event_id", "series_ticker", "kalshi_category", "category", "question",
    "start_date", "end_date", "closed_time", "volume_contracts", "neg_risk", "outcome",
]


def market_row(m: dict[str, Any], series: dict[str, Any]) -> dict[str, Any] | None:
    """Flatten one settled Kalshi market into our market schema; None if unusable.

    Keeps plain binary markets that settled cleanly YES or NO. Multivariate (parlay) markets,
    voided or still-open markets, and markets without the needed timestamps are dropped.
    """
    if m.get("market_type") != "binary" or m.get("mve_collection_ticker"):
        return None
    result = m.get("result")
    if result not in ("yes", "no"):
        return None
    start, end, closed = (
        _ts(m.get("open_time")),
        _ts(m.get("expected_expiration_time")),
        _ts(m.get("close_time")),
    )
    if start is None or end is None or closed is None:
        return None
    category = series.get("category") or ""
    return {
        "platform": "kalshi",
        "market_id": m["ticker"],
        "event_id": m.get("event_ticker"),
        "series_ticker": series.get("ticker"),
        "kalshi_category": category,
        "category": CATEGORY_MAP.get(category, "other"),
        "question": question_text(m),
        "start_date": start,
        "end_date": end,  # scheduled end
        "closed_time": closed,  # when trading actually stopped
        "volume_contracts": _num(m.get("volume_fp") if "volume_fp" in m else m.get("volume")),
        "neg_risk": False,
        "outcome": int(result == "yes"),
    }


def _price(block: dict[str, Any] | None, key: str) -> float | None:
    """Read a price field in either response format ("close_dollars" live, "close" historical)."""
    block = block or {}
    return _num(block.get(f"{key}_dollars", block.get(key)))


def candle_price(c: dict[str, Any]) -> float | None:
    """Last traded price known at the end of the candle: this hour's close, else the previous."""
    price = c.get("price")
    p = _price(price, "close")
    return p if p is not None else _price(price, "previous")


HOURLY_COLUMNS = ["market_id", "end_ts", "price", "traded", "mean_price", "volume", "yes_bid",
                  "yes_ask"]


def flatten_candles(market_id: str, candles: list[dict[str, Any]]) -> pd.DataFrame:
    """Hourly candles -> one row per hour: last known trade price, volume, closing bid/ask."""
    rows = []
    for c in candles:
        price = c.get("price")
        rows.append({
            "market_id": market_id,
            "end_ts": int(c["end_period_ts"]),
            "price": candle_price(c),
            "traded": _price(price, "close") is not None,
            "mean_price": _price(price, "mean"),
            "volume": _num(c.get("volume_fp", c.get("volume"))) or 0.0,
            "yes_bid": _price(c.get("yes_bid"), "close"),
            "yes_ask": _price(c.get("yes_ask"), "close"),
        })
    return pd.DataFrame(rows, columns=HOURLY_COLUMNS)


def dollar_volume(hourly: pd.DataFrame) -> float:
    """Approximate dollars traded: contracts x mean trade price, summed over hours."""
    return float((hourly["volume"] * hourly["mean_price"].fillna(0)).sum())


def hourly_to_series(
    hourly: pd.DataFrame, bucket_seconds: int, until_ts: int | None = None
) -> pd.DataFrame:
    """One market's hourly rows -> our price-series schema (timestamp, price, resolution_seconds).

    Each bucket's price is the last known trade price at the end of the latest hour inside it.
    Kalshi omits hours with no activity, while Polymarket's history has a point for every
    bucket, so empty buckets are filled with the previous price (exact, as nothing traded),
    up to the last bucket that ends by `until_ts` (the market's close). A bucket only becomes
    observable at timestamp + resolution_seconds (see features/price_path.observable), so
    nothing after the bucket's end can leak in.
    """
    h = hourly.dropna(subset=["price"]).sort_values("end_ts")
    if h.empty:
        return pd.DataFrame({"timestamp": pd.Series(dtype="int64"),
                             "price": pd.Series(dtype=float),
                             "resolution_seconds": pd.Series(dtype="int64")})
    start = h["end_ts"].astype("int64") - HOUR  # the hour each candle covers
    prices = pd.Series(h["price"].to_numpy(dtype=float), index=start - start % bucket_seconds)
    prices = prices.groupby(level=0).last()
    last = prices.index[-1]
    if until_ts is not None:
        last = max(last, (until_ts // bucket_seconds - 1) * bucket_seconds)
    grid = np.arange(prices.index[0], last + 1, bucket_seconds, dtype="int64")
    filled = prices.reindex(grid).ffill()
    return pd.DataFrame({
        "timestamp": grid,
        "price": filled.to_numpy(dtype=float),
        "resolution_seconds": np.full(len(grid), bucket_seconds, dtype="int64"),
    })
