from edgefinder.features.question_type import MARKET_TYPES, market_type


def test_templates():
    cases = {
        "Exact Score: Any Other Score?": "exact_score_other",
        "Exact Score: Arsenal 2 - 1 Chelsea?": "exact_score",
        "Will Arsenal FC vs. Chelsea FC end in a draw?": "draw",
        "Spread: Broncos (-3.5)": "spread",
        "Games Total: O/U 2.5": "over_under",
        "Will Elon Musk post 200-219 tweets from May 1 to May 8, 2026?": "count_range",
        "Will Powell say 'recession' during the press conference?": "mention",
        "Will the price of Bitcoin be above $90,000 on December 1?": "price_level",
        "Bills vs. Jets": "head_to_head",
        "Will Real Madrid CF win on 2026-11-29?": "win_on_date",
        "Will Core PCE YoY be 2.8% in October?": "economic_stat",
        "Will Helen Zille be the next mayor of Johannesburg?": "election",
        "Major solar storm by April 30?": "other",
        None: "other",
    }
    for q, expected in cases.items():
        assert market_type(q) == expected, q


def test_every_type_is_a_category():
    assert len(set(MARKET_TYPES)) == len(MARKET_TYPES)
    assert MARKET_TYPES[-1] == "other"
