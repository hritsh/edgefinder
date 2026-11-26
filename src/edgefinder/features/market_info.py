"""Static market features: coarse category from Gamma tag slugs."""

from __future__ import annotations

# First match wins, so more specific groups come first.
CATEGORY_TAGS: list[tuple[str, set[str]]] = [
    ("sports", {"sports", "soccer", "football", "nfl", "nba", "mlb", "nhl", "ufc", "mma", "tennis",
                "golf", "f1", "cricket", "esports", "games", "basketball", "baseball", "hockey"}),
    ("crypto", {"crypto", "crypto-prices", "bitcoin", "ethereum", "solana", "fdv", "airdrops"}),
    ("economy", {"economy", "finance", "fed", "fed-rates", "business", "macro-indicators",
                 "economic-policy", "stocks", "ipos", "pre-market", "oil", "commodities"}),
    ("tech", {"tech", "ai", "big-tech", "openai", "anthropic", "science", "space"}),
    ("geopolitics", {"geopolitics", "world", "middle-east", "ukraine", "russia", "china", "iran",
                     "israel", "diplomacy-ceasefire"}),
    ("politics", {"politics", "elections", "global-elections", "trump", "us-politics", "congress"}),
    ("culture", {"pop-culture", "movies", "celebrities", "awards", "oscars", "music", "tv",
                 "culture", "mentions"}),
]
CATEGORIES = [name for name, _ in CATEGORY_TAGS] + ["other"]


def category_from_tags(tags: str | None) -> str:
    slugs = set((tags or "").lower().split("|"))
    for name, keys in CATEGORY_TAGS:
        if slugs & keys:
            return name
    return "other"
