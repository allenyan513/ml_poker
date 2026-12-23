"""The 169 starting-hand classes and the preflop equity table."""

import random
from itertools import combinations

import pytest

from holdem.preflop import CLASSES, INDEX, combos, hand_class, load, matchups, simulate

equity, deals = load()


def test_169_classes_cover_all_1326_hands():
    assert len(CLASSES) == len(set(CLASSES)) == 169
    assert [len(combos(n)) for n in ("AA", "AKs", "AKo")] == [6, 4, 12]
    seen = {}
    for a, b in combinations(range(52), 2):
        seen.setdefault(hand_class(a, b), set()).add((a, b))
    assert len(seen) == 169 and sum(len(v) for v in seen.values()) == 1326
    for name in CLASSES:  # combos() lists exactly all of this class
        assert {tuple(sorted(c)) for c in combos(name)} == seen[name]


def test_deal_counts_add_up():
    assert sum(map(sum, deals)) == 1326 * 1225
    assert all(deals[i][j] == deals[j][i] for i in range(169) for j in range(169))
    assert deals[INDEX["AA"]][INDEX["AA"]] == 6      # the four aces split into two hands
    assert deals[INDEX["AA"]][INDEX["KK"]] == 36
    assert deals[INDEX["AKs"]][INDEX["AKs"]] == 12   # the suits must differ
    assert len(matchups("AKo", "AKo")) == 12 * 7


def test_table_is_consistent():
    for i in range(169):
        for j in range(169):
            assert equity[i][j] + equity[j][i] == pytest.approx(1)
    total = sum(deals[i][j] * equity[i][j] for i in range(169) for j in range(169))
    assert total / (1326 * 1225) == pytest.approx(0.5)


def against_random(name: str) -> float:
    i = INDEX[name]
    return sum(deals[i][j] * equity[i][j] for j in range(169)) / sum(deals[i])


def test_well_known_numbers():
    """A few numbers everyone knows by heart from public sources."""
    assert equity[INDEX["AA"]][INDEX["KK"]] == pytest.approx(0.82, abs=0.01)
    assert equity[INDEX["AKs"]][INDEX["QQ"]] == pytest.approx(0.46, abs=0.01)
    assert equity[INDEX["AKo"]][INDEX["22"]] == pytest.approx(0.473, abs=0.01)
    assert equity[INDEX["AA"]][INDEX["AA"]] == 0.5
    assert against_random("AA") == pytest.approx(0.852, abs=0.005)   # the best starting hand
    assert against_random("72o") == pytest.approx(0.346, abs=0.005)  # the famous worst hand
    ranked = sorted(CLASSES, key=against_random)
    assert ranked[-1] == "AA" and ranked[0] == "32o"


def test_table_matches_a_fresh_simulation():
    rng = random.Random(5)
    for a, b in (("AA", "KK"), ("JTs", "A2o"), ("72o", "32s")):
        assert simulate(a, b, 20_000, rng) == pytest.approx(equity[INDEX[a]][INDEX[b]], abs=0.015)
