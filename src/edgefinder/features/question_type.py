"""Market type from the question wording.

Polymarket generates many markets from a handful of templates ("Exact Score: ...", "Spread: ...",
"Will the price of Bitcoin be above $X ...", "Will Elon Musk post 200-219 tweets ..."). Markets
from one template share the same structure, so they tend to share the same crowd biases. The
question text is fixed when a market is created, so this feature cannot leak the future.

The families below describe market structure only. They were written from the question formats
alone, not chosen by how well each one predicts.
"""

from __future__ import annotations

import re

import pandas as pd

# First match wins, so more specific patterns come first.
MARKET_TYPE_PATTERNS: list[tuple[str, str]] = [
    ("exact_score_other", r"^exact score: any other"),
    ("exact_score", r"^exact score:"),
    ("draw", r"end in a draw"),
    ("spread", r"^spread:|\([+-]\d+(\.\d+)?\)"),
    ("over_under", r"\bo/u\b|over/under|\btotal\b.*\b(over|under)\b"),
    ("up_down", r"up or down"),
    ("count_range", r"\b\d[\d,]*\s*-\s*\d[\d,]*\b.*\b(tweets|posts|times)\b|\b(post|tweet)\w* \d"),
    ("mention", r"\b(say|mention|talk about)\b"),
    ("price_level", r"\$\d|\b(reach|dip to|above|below|hit|close (above|below))\b"),
    ("head_to_head", r"\bvs\.?\s"),
    ("win_on_date", r"\bwin on \d{4}-\d{2}-\d{2}"),
    ("economic_stat", r"\b(inflation|cpi|pce|gdp|unemployment|jobs|payrolls|interest rate|"
                      r"fed\b|bps|basis points|approval)"),
    ("election", r"\b(election|elected|nominee|nomination|primary|mayor|governor|president|"
                 r"prime minister|chancellor|seats)\b"),
    ("win", r"\bwin\b"),
]
MARKET_TYPES = [name for name, _ in MARKET_TYPE_PATTERNS] + ["other"]
_COMPILED = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in MARKET_TYPE_PATTERNS]


def market_type(question: str | None) -> str:
    q = question or ""
    for name, pat in _COMPILED:
        if pat.search(q):
            return name
    return "other"


def market_types(questions: pd.Series) -> pd.Categorical:
    return pd.Categorical(questions.map(market_type), categories=MARKET_TYPES)
