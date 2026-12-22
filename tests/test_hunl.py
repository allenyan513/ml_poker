"""缩小版单挑德州：按通用接口能走完一手，输赢和真引擎一致，抽样 CFR 不改就能跑。"""

import io
import random

import pytest

from holdem.betting import Rules, Tree
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game
from holdem.hunl import HeadsUp, exact_cards, main, speed
from holdem.toy import cfr, exploit, mccfr
from holdem.toy.base import CHANCE, deal, play_out
from holdem.toy.mccfr import MCCFR

game = HeadsUp()


def dealt(text: str):
    """'As Kd | 7c 7d | Ah 8s 2c 9d 3h' -> 发好牌、还没人行动的状态。"""
    return game.next(game.root(), tuple(cards(text.replace("|", " "))))


def walk(s, history: str):
    for a in history:
        s = game.next(s, a)
    return s


def test_root_deals_nine_distinct_cards():
    root = game.root()
    assert game.player(root) == CHANCE and not game.is_over(root)
    rng = random.Random(1)
    for _ in range(100):
        hand = game.draw(root, rng)
        assert len(set(hand)) == 9 and all(0 <= c < 52 for c in hand)
    with pytest.raises(TypeError):
        game.chance(root)  # 列不出来，只能抽样


def test_a_hand_through_the_interface():
    s = dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h")
    assert game.player(s) == 0 and game.actions(s) == ("f", "c", "h", "p", "a")
    assert game.infoset(s) == "AKo:"                       # 翻前写 169 类
    s = walk(s, "p")
    assert game.player(s) == 1 and game.infoset(s) == "77:p"
    s = walk(s, "c")
    assert game.player(s) == 1 and game.infoset(s) == "7c7d|Ah8s2c:pc/"   # 翻牌后大盲先行动，看得到三张公共牌
    s = walk(s, "x")
    assert game.infoset(s) == "AsKd|Ah8s2c:pc/x"
    s = walk(s, "pc")                                      # 小盲下注满池 12，大盲跟
    assert game.infoset(s) == "7c7d|Ah8s2c9d:pc/xpc/"
    s = walk(s, "xxxx")
    assert game.is_over(s) and game.payoff(s) == (9.0, -9.0)  # 一对 A 赢一对 7：各投入 18 = 9 个大盲


def test_fold_and_tie():
    s = dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h")
    assert game.payoff(walk(s, "f")) == (-0.5, 0.5)
    assert game.payoff(walk(s, "pf")) == (1.0, -1.0)
    assert game.payoff(walk(s, "ppf")) == (-3.0, 3.0)      # 小盲加到 6 后弃牌，输 3 个大盲
    tie = dealt("As 2d | Ad 3c | Kh Kc Qs Qd Jh")           # 公共牌的两对加 A 最大，平分
    assert game.payoff(walk(tie, "ac")) == (0.0, 0.0)


def test_showdown_is_judged_per_deal():
    """同一手牌只比一次牌；换一手牌要重新比。"""
    a = walk(dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h"), "ac")
    b = walk(dealt("7c 7d | As Kd | Ah 8s 2c 9d 3h"), "ac")
    assert [game.payoff(s) for s in (a, b, a, a, b)] == [(100.0, -100.0), (-100.0, 100.0), (100.0, -100.0),
                                                        (100.0, -100.0), (-100.0, 100.0)]


def test_infoset_hides_what_the_player_cannot_see():
    a = walk(dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h"), "pc")
    b = walk(dealt("Qs Qh | 7c 7d | Ah 8s 2c 5d 4h"), "pc")  # 对手的牌、还没翻开的转牌河牌都换了
    assert game.infoset(a) == game.infoset(b)


def test_payoffs_match_the_real_engine():
    rng = random.Random(3)
    for _ in range(300):
        s = deal(game, rng)
        cards9 = s[0]
        real = Game(["小盲", "大盲"], button=0)
        real.start_hand(holes={0: list(cards9[0:2]), 1: list(cards9[2:4])}, board=list(cards9[4:]))
        while not game.is_over(s):
            a = rng.choice(game.actions(s))
            real.apply({"f": FOLD, "x": CHECK, "c": CALL}.get(a) or RAISE(s[1].amounts[a]))
            s = game.next(s, a)
        assert real.hand_over
        assert tuple(d / 2 for d in real.result.deltas) == game.payoff(s)


def test_mccfr_runs_unchanged():
    solver = MCCFR(game, seed=1)
    solver.run(300)
    assert 50 < solver.nodes / solver.iterations < 1000
    assert all(":" in key for key in solver.regret)
    for module in (cfr, exploit, mccfr):  # 算法的代码里没有出现任何具体游戏的名字
        code = open(module.__file__, encoding="utf-8").read().split('"""', 2)[2].lower()
        assert "hunl" not in code and "holdem" not in code and "betting" not in code


def test_cards_plug_decides_how_many_infosets():
    """决策点 = 牌怎么写 + 下注动作串。把牌全部抹掉，决策点就只剩下注树上的点。"""
    rules = Rules(sizes="p", cap=1)
    blind = HeadsUp(rules, cards=lambda hole, board: "")
    solver = MCCFR(blind, seed=1)
    solver.run(3000)
    assert len(solver.regret) <= sum(Tree(rules).count()["decisions"]) == 320
    seen = MCCFR(HeadsUp(rules), seed=1)
    seen.run(3000)
    assert len(seen.regret) > 20 * len(solver.regret)  # 牌不抽象：几乎每个决策点都只见过一次


def test_exact_cards_ignores_card_order():
    assert exact_cards((0, 5), ()) == exact_cards((5, 0), ())
    assert exact_cards((0, 5), (10, 20, 30)) == exact_cards((5, 0), (30, 10, 20))
    assert exact_cards((0, 5), (10, 20, 30, 40)) != exact_cards((0, 5), (10, 20, 40, 30))  # 转牌是后发的，不能和翻牌换


def test_random_play_is_zero_sum():
    rng = random.Random(5)
    for _ in range(200):
        s = deal(game, rng)
        while not game.is_over(s):
            s = game.next(s, rng.choice(game.actions(s)))
        a, b = game.payoff(s)
        assert a + b == 0 and abs(a) <= 100


def test_cli():
    out = io.StringIO()
    main([], out=out)
    text = out.getvalue()
    assert "36,992" in text and "hp/3" in text and "199 种" in text
    out = io.StringIO()
    main(["--hand", "--seed", "2"], out=out)
    assert "── 翻前 ──" in out.getvalue() and "结果：小盲" in out.getvalue()
    lines = []
    speed(lambda text="": lines.append(text), seconds=0.05)
    assert any("hp/3" in line for line in lines)
    with pytest.raises(SystemExit):
        main(["--sizes", "xyz"], out=io.StringIO())
