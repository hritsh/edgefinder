"""Polymarket clients: Gamma API (market metadata) and Data API v2 (price history).

Gamma: the keyset endpoint (`/markets/keyset`) uses cursor pagination via
`after_cursor`/`next_cursor`, max 100 per page, and rejects `offset`. `closed=any` only works
together with an id filter.

Data API v2 `/prices-history`: `interval=max` with `bucket_seconds` of 10800 (3h) or 43200 (12h)
covers a market's whole life. Pages follow `pagination.next_cursor`. The last point of a resolved
market is the settlement payout (`resolution_seconds == 0`), which callers must not use as a
feature.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Sequence
from typing import Any

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_IDS_PER_REQUEST = 100


class PolymarketClient:
    def __init__(
        self,
        gamma_base: str = "https://gamma-api.polymarket.com",
        data_base: str = "https://data-api.polymarket.com/v2",
        page_size: int = 100,
        request_sleep_s: float = 0.25,
        max_retries: int = 5,
        timeout_s: float = 30,
    ) -> None:
        self.gamma_base = gamma_base.rstrip("/")
        self.data_base = data_base.rstrip("/")
        self.page_size = page_size
        self.request_sleep_s = request_sleep_s
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "edgefinder (UIUC CS 441 course project)"

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> PolymarketClient:
        pm = cfg["polymarket"]
        return cls(
            gamma_base=pm["gamma_base"],
            data_base=pm["data_base"],
            page_size=pm["page_size"],
            request_sleep_s=pm["request_sleep_s"],
            max_retries=pm["max_retries"],
            timeout_s=pm["timeout_s"],
        )

    def _get(self, url: str, params: dict[str, Any] | list[tuple[str, Any]]) -> Any:
        """GET with exponential backoff. Raises after max_retries so callers fail loudly."""
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_s)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                log.warning("request error %s (attempt %d): %s", url, attempt + 1, exc)
            else:
                if resp.status_code not in RETRY_STATUS:
                    resp.raise_for_status()
                    return resp.json()
                if attempt == self.max_retries:
                    resp.raise_for_status()
                log.warning("HTTP %d from %s (attempt %d)", resp.status_code, url, attempt + 1)
            time.sleep(min(2**attempt, 60))
        raise RuntimeError("unreachable")

    def iter_markets(self, **filters: Any) -> Iterator[dict[str, Any]]:
        """Yield every market matching `filters`, following the keyset cursor to the end."""
        url = f"{self.gamma_base}/markets/keyset"
        cursor: str | None = None
        while True:
            params = {"limit": self.page_size, **filters}
            if cursor:
                params["after_cursor"] = cursor
            page = self._get(url, params)
            yield from page.get("markets") or []
            cursor = page.get("next_cursor")
            if not cursor:
                return
            time.sleep(self.request_sleep_s)

    def get_markets_by_ids(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        """Fetch markets by Gamma id regardless of open/closed state."""
        out: list[dict[str, Any]] = []
        for i in range(0, len(ids), MAX_IDS_PER_REQUEST):
            chunk = ids[i : i + MAX_IDS_PER_REQUEST]
            params: list[tuple[str, Any]] = [("closed", "any"), ("limit", len(chunk))]
            params += [("id", mid) for mid in chunk]
            page = self._get(f"{self.gamma_base}/markets/keyset", params)
            out.extend(page.get("markets") or [])
            time.sleep(self.request_sleep_s)
        return out

    def get_price_history(self, token_id: str, bucket_seconds: int = 10800) -> list[dict[str, Any]]:
        """Whole-life price series for one outcome token, oldest first.

        Each point is {"timestamp": epoch_s, "price": float, "resolution_seconds": int}.
        """
        url = f"{self.data_base}/prices-history"
        params: dict[str, Any] = {
            "token_id": token_id,
            "interval": "max",
            "bucket_seconds": bucket_seconds,
        }
        points: list[dict[str, Any]] = []
        while True:
            page = self._get(url, params)
            points.extend(page.get("data") or [])
            cursor = (page.get("pagination") or {}).get("next_cursor")
            if not cursor:
                return points
            params = {"token_id": token_id, "cursor": cursor}


def parse_json_list(value: Any) -> list[Any]:
    """Gamma returns some list fields (outcomes, outcomePrices, clobTokenIds) as JSON strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []
