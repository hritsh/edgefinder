"""Kalshi client — stub until the public market-data API is verified (see CLAUDE.md §4)."""

from __future__ import annotations


class KalshiClient:
    def __init__(self, base: str = "https://api.elections.kalshi.com/trade-api/v2") -> None:
        self.base = base

    def iter_open_markets(self):  # pragma: no cover
        raise NotImplementedError("Kalshi support is not implemented yet")
