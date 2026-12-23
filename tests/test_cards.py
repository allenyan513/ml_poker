import random
from collections import Counter
from itertools import combinations

from holdem.cards import (FLUSH, FULL_HOUSE, HIGH, PAIR, QUADS, STRAIGHT, STRAIGHT_FLUSH, TRIPS,
                          TWO_PAIR, cards, category, describe, evaluate)


def ev(text):
    return evaluate(cards(text))


def test_categories():
    assert category(ev("As Kd 9c 7h 3s")) == HIGH
    assert category(ev("As Ad 9c 7h 3s")) == PAIR
    assert category(ev("As Ad 9c 9h 3s")) == TWO_PAIR
    assert category(ev("As Ad Ac 7h 3s")) == TRIPS
    assert category(ev("9s 8d 7c 6h 5s")) == STRAIGHT
    assert category(ev("As Js 9s 7s 3s")) == FLUSH
    assert category(ev("As Ad Ac 7h 7s")) == FULL_HOUSE
    assert category(ev("As Ad Ac Ah 7s")) == QUADS
    assert category(ev("9s 8s 7s 6s 5s")) == STRAIGHT_FLUSH


def test_order_and_kickers():
    assert ev("As Ad Kc 7h 3s") > ev("As Ad Qc 7h 3s")      # same pair of aces, the kicker decides
    assert ev("Ks Kd 2c 3h 4s") > ev("Qs Qd Ac Kh Js")      # pairs compare by the pair itself first
    assert ev("As Ad Kc Kh 3s") > ev("As Ad Qc Qh Ks")      # two pair compares the second pair
    assert ev("2s 2d 2c 3h 3s") > ev("As Ks Qs Js 9s")      # a full house beats a flush
    assert ev("As Kd Qc Jh Ts") == ev("Ah Kc Qd Js Th")     # suits have no order


def test_wheel_is_lowest_straight():
    wheel = ev("As 2d 3c 4h 5s")
    assert category(wheel) == STRAIGHT
    assert wheel < ev("2s 3d 4c 5h 6s")
    assert describe(wheel) == "5-high straight"
    assert category(ev("Ks As 2d 3c 4h")) == HIGH  # a straight cannot wrap around


def test_best_five_of_seven():
    assert category(ev("As Ad Kc Kh Qs Qd 2c")) == TWO_PAIR      # three pairs only count as two pair
    assert describe(ev("As Ad Kc Kh Qs Qd 2c")) == "Two pair, A and K"
    assert describe(ev("7s 7d 7c Kh Ks Kd 2c")) == "Full house, K over 7"  # two three-of-a-kinds
    assert describe(ev("As Ks Qs Js Ts 9s 2d")) == "Royal flush"
    assert describe(ev("2s 3s 4s 5s 9s Kd Kc")) == "9-high flush"


def _naive5(hand):
    """A 5-card comparison written in a completely different way, to check evaluate's answers against."""
    ranks = sorted((c >> 2 for c in hand), reverse=True)
    flush = len({c & 3 for c in hand}) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight = len(uniq) == 5 and uniq[0] - uniq[4] == 4
    if uniq == [12, 3, 2, 1, 0]:
        straight, ranks = True, [3, 2, 1, 0, -1]
    groups = sorted(Counter(ranks).items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = [n for _, n in groups]
    order = [r for r, _ in groups]
    if straight and flush:
        cat = 8
    elif shape == [4, 1]:
        cat = 7
    elif shape == [3, 2]:
        cat = 6
    elif flush:
        cat = 5
    elif straight:
        cat = 4
        order = [ranks[0]]
    elif shape == [3, 1, 1]:
        cat = 3
    elif shape == [2, 2, 1]:
        cat = 2
    elif shape == [2, 1, 1, 1]:
        cat = 1
    else:
        cat = 0
    if cat == 8:
        order = [ranks[0]]
    return (cat, order)


def test_matches_brute_force():
    rng = random.Random(42)
    sign = lambda x: (x > 0) - (x < 0)
    for _ in range(1500):
        deal = rng.sample(range(52), 14)
        a, b = deal[:7], deal[7:]
        na = max(_naive5(h) for h in combinations(a, 5))
        nb = max(_naive5(h) for h in combinations(b, 5))
        assert category(evaluate(a)) == na[0]
        assert sign(evaluate(a) - evaluate(b)) == sign((na > nb) - (na < nb)), (a, b)
