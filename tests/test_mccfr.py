"""抽样的 CFR：每轮只走树的一小部分，平均打法照样收敛到最优解。"""

import io
import itertools

import pytest

from holdem.toy import mccfr
from holdem.toy.base import CHANCE, expected_value, infosets, size, uniform
from holdem.toy.exploit import exploitability
from holdem.toy.kuhn import Kuhn
from holdem.toy.leduc import DECKS, Leduc
from holdem.toy.mccfr import MCCFR
from holdem.toy.play import main


def learned(game, solver):
    """抽样版没走到过的决策点按乱打算，凑成一张完整的策略表。"""
    return {**uniform(game), **solver.average()}


def test_mccfr_solves_kuhn():
    game = Kuhn()
    solver = MCCFR(game, seed=1)
    solver.run(30_000)
    avg = learned(game, solver)
    assert exploitability(game, avg) < 0.015
    assert expected_value(game, avg)[0] == pytest.approx(-1 / 18, abs=0.005)
    assert avg["J:x"]["b"] == pytest.approx(1 / 3, abs=0.06)  # 后手拿 J 诈唬 1/3
    assert avg["K:b"]["c"] > 0.99 and avg["J:b"]["f"] > 0.99


def test_mccfr_learns_leduc():
    game = Leduc()
    solver = MCCFR(game, seed=1)
    solver.run(30_000)
    avg = learned(game, solver)
    assert exploitability(game, avg) < 0.15  # 乱打是 2.37
    assert -0.16 < expected_value(game, avg)[0] < -0.04
    assert avg["JK:xx/xb"]["f"] > 0.9 and avg["JJ:xx/xb"]["f"] < 0.01


def test_more_rounds_get_closer():
    game = Leduc()
    solver = MCCFR(game, seed=2)
    costs = []
    for mark in (300, 3_000, 30_000):
        solver.run(mark - solver.iterations)
        costs.append(exploitability(game, learned(game, solver)))
    assert costs[0] > costs[1] > costs[2]


def test_one_round_walks_a_small_part_of_the_tree():
    game = Leduc()
    solver = MCCFR(game, seed=3)
    solver.step()
    assert len(solver.regret) < 60 < len(infosets(game))  # 表是走到哪建到哪
    solver.run(2_000)
    assert solver.nodes / solver.iterations < size(game) / 20  # 原版每轮 1936 个


def test_cost_per_round_does_not_grow_with_the_deck():
    """牌从 3 种点数加到 13 种，树大了 80 多倍，抽样版每轮走的局面数不变。"""
    small, big = Leduc(), Leduc(DECKS[13])
    assert size(small) == 1936 and size(big) == 166336
    per_round = []
    for game in (small, big):
        solver = MCCFR(game, seed=4)
        solver.run(3_000)
        per_round.append(solver.nodes / solver.iterations)
    assert per_round[1] < per_round[0] * 1.2 < 60


def test_same_seed_same_result():
    game = Kuhn()
    a, b, c = MCCFR(game, seed=7), MCCFR(game, seed=7), MCCFR(game, seed=8)
    for solver in (a, b, c):
        solver.run(500)
    assert a.average() == b.average() != c.average()


def test_mccfr_names_no_game():
    source = open(mccfr.__file__, encoding="utf-8").read().lower()
    code = source.split('"""', 2)[2]  # 开头的说明文字里可以提，代码里不行
    assert "kuhn" not in code and "leduc" not in code and "infosets(" not in code


@pytest.mark.parametrize("n", [3, 4])
def test_bigger_deck_matches_distinct_cards(n):
    """换成更多点数后仍然只记点数。把每张牌当成各不相同、一手一手发出来再算一遍，结果应该一样。"""
    game = Leduc("9TJQKA"[-n:])
    plan = uniform(game)

    def value_with_board(cards, board):
        def walk(s):
            if game.is_over(s):
                return game.payoff(s)[0]
            if game.player(s) == CHANCE:
                return walk(game.next(s, board))
            return sum(p * walk(game.next(s, a)) for a, p in plan[game.infoset(s)].items())
        return walk((cards, -1, ""))

    deck = [r for r in range(n) for _ in range(2)]
    deals = list(itertools.permutations(range(2 * n), 3))
    slow = sum(value_with_board((deck[a], deck[b]), deck[c]) for a, b, c in deals) / len(deals)
    assert expected_value(game, plan)[0] == pytest.approx(slow)
    assert sum(p for _, p in game.chance(game.root())) == pytest.approx(1)


def test_default_deck_is_unchanged():
    assert Leduc().cards == "JQK" and len(infosets(Leduc())) == 288
    assert len(infosets(Leduc(DECKS[6]))) == 1116


def test_cli_train_with_mccfr_then_show_and_play(tmp_path):
    path = tmp_path / "leduc.json"
    out = io.StringIO()
    main(["leduc", "--train", "2000", "--algo", "mccfr", "--seed", "1", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "用 抽样 CFR 训练 Leduc 扑克" in text and "平均每轮" in text and "--algo mccfr" in text
    out = io.StringIO()
    main(["leduc", "--show", "--strategy-file", str(path)], out=out)
    assert "抽样 CFR 训练 2000 轮学到的策略" in out.getvalue()
    out = io.StringIO()
    answers = iter(["x", "c", "x", "c", "q"])
    main(["leduc", "--opponent", "cfr", "--seed", "3", "--strategy-file", str(path)],
         input_fn=lambda _: next(answers), out=out)
    assert "抽样 CFR 训练 2000 轮学出来的策略" in out.getvalue()


def test_cli_race(tmp_path):
    out = io.StringIO()
    main(["kuhn", "--race", "0.2", "--seed", "1"], out=out)
    text = out.getvalue()
    assert "原版 CFR 轮数" in text and "抽样 CFR 轮数" in text and "55 个局面" in text


def test_cli_deck_is_only_for_leduc():
    with pytest.raises(SystemExit):
        main(["kuhn", "--deck", "13", "--list"], out=io.StringIO())
