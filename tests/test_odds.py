import random

import pytest

from holdem.cards import FLUSH, PAIR, STRAIGHT, cards
from holdem.game import CALL, RAISE, Game
from holdem.odds import describe_hole, equity, hint, outs, strength


@pytest.mark.parametrize("hole, expected", [
    ("As Ah", 0.852),   # 这几个是公开的“对一手随机牌”的翻牌前胜率
    ("As Ks", 0.670),
    ("2s 2h", 0.503),
    ("7s 2h", 0.346),
])
def test_preflop_equity_matches_known_numbers(hole, expected):
    eq = equity(cards(hole), [], 1, 30000, random.Random(1))
    assert abs(eq - expected) < 0.012


def test_equity_extremes_and_more_opponents():
    rng = random.Random(2)
    assert equity(cards("As Ks"), cards("Qs Js Ts 2d 3c"), 1, 500, rng) == 1.0   # 皇家同花顺
    assert equity(cards("2c 3d"), cards("As Ks Qs Js Ts"), 3, 500, rng) == 0.25  # 公共牌最大，四人平分
    heads_up = equity(cards("As Ah"), [], 1, 5000, rng)
    six_max = equity(cards("As Ah"), [], 5, 5000, rng)
    assert six_max < heads_up
    assert strength(six_max, 5) > 0.9          # 折回同一把尺子后仍然是强牌
    assert abs(strength(1 / 6, 5) - 0.5) < 1e-9


def test_outs():
    assert outs(cards("As Js"), cards("Ks 7s 2d")) == {FLUSH: 9, PAIR: 6}      # 同花听牌 + 两张高牌
    assert outs(cards("9c 8d"), cards("7s 6h 2d"))[STRAIGHT] == 8             # 两头顺
    assert outs(cards("8c 8d"), cards("Ks 7s 2d")).get(2) is None             # 公共牌成对不算我的改进
    assert outs(cards("As Js"), []) == {}


def test_hint_numbers():
    g = Game(["me", "bot"], button=1)          # 机器人是庄，翻牌前先行动
    g.start_hand(holes={0: cards("As Js")}, board=cards("Ks 7s 2d"))
    g.apply(RAISE(6))
    g.apply(CALL)
    g.apply(RAISE(6))                          # 翻牌圈我先下 6
    g.apply(RAISE(18))                         # 机器人加到 18
    tip = hint(g.view(0), random.Random(3), 3000)
    assert (tip.pot, tip.to_call) == (36, 12)
    assert tip.need == pytest.approx(0.25)
    assert tip.ev_call == pytest.approx(tip.equity * 48 - 12)
    assert 0.55 < tip.equity < 0.75
    assert tip.outs == (("同花", 9), ("一对", 6))
    assert tip.outs_chance == pytest.approx(15 / 47)
    assert tip.advice in ("加注", "跟注")


def test_hint_says_fold_with_trash_against_all_in():
    g = Game(["me", "bot"], button=1)
    g.start_hand(holes={0: cards("7c 2h")})
    g.apply(RAISE(200))                        # 机器人翻牌前直接全下
    tip = hint(g.view(0), random.Random(4), 2000)
    assert tip.to_call == 198 and tip.need == pytest.approx(198 / 400)
    assert tip.advice == "弃牌" and tip.ev_call < 0


def test_hint_does_not_call_a_shove_on_thin_odds():
    """按公式刚好够赔率，但对手是全下：胜率是对随机牌算的，不该建议跟。"""
    g = Game(["me", "bot"], button=1)
    g.start_hand(holes={0: cards("7c 2h")})
    g.apply(CALL)
    g.apply(RAISE(60))
    g.apply(RAISE(200))
    tip = hint(g.view(0), random.Random(4), 2000)
    assert abs(tip.equity - tip.need) < 0.03   # 账面上差不多打平
    assert tip.advice == "弃牌"


def test_describe_hole():
    assert describe_hole(cards("8c 8d")) == "口袋对 8"
    assert describe_hole(cards("Js As")) == "A J 同花"
    assert describe_hole(cards("7c Kh")) == "K 7 不同花"
