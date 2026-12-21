import io
import random

import pytest

from holdem.toy.base import CHANCE, deal, expected_value, infosets, play_out, terminals, uniform
from holdem.toy.kuhn import Kuhn
from holdem.toy.play import main

J, Q, K = 0, 1, 2
game = Kuhn()


def test_twelve_decision_points():
    sets = infosets(game)
    assert len(sets) == 12
    assert sum(1 for p, _ in sets.values() if p == 0) == 6
    assert sets["K:"] == (0, ("x", "b"))       # 先手开局：过牌 / 下注
    assert sets["J:x"] == (1, ("x", "b"))      # 后手，先手过牌了
    assert sets["Q:b"] == (1, ("f", "c"))      # 后手，面对下注
    assert sets["Q:xb"] == (0, ("f", "c"))     # 先手过牌后被下注


def test_same_view_same_decision_point():
    # 先手拿 K，对手拿 J 还是 Q，在先手眼里是同一个决策点
    assert game.infoset(((K, J), "")) == game.infoset(((K, Q), "")) == "K:"
    assert game.infoset(((J, K), "x")) == game.infoset(((Q, K), "x")) == "K:x"


def test_turn_order():
    assert game.player(game.root()) == CHANCE
    assert len(game.chance(game.root())) == 6
    assert sum(p for _, p in game.chance(game.root())) == pytest.approx(1)
    s = game.next(game.root(), (K, J))
    assert game.player(s) == 0
    assert game.player(game.next(s, "x")) == 1
    assert game.player(((K, J), "xb")) == 0


@pytest.mark.parametrize("cards, history, payoff", [
    ((K, J), "xx", (1, -1)),     # 都过牌，摊牌，大牌赢 1
    ((J, K), "xx", (-1, 1)),
    ((J, K), "bf", (1, -1)),     # 先手拿 J 诈唬，后手弃牌：先手赢 1
    ((K, J), "bc", (2, -2)),     # 下注被跟，摊牌，赢 2
    ((J, Q), "bc", (-2, 2)),
    ((K, J), "xbf", (-1, 1)),    # 先手过牌后弃牌，哪怕牌更大也输 1
    ((Q, K), "xbc", (-2, 2)),
])
def test_payoffs(cards, history, payoff):
    s = (cards, history)
    assert game.is_over(s)
    assert game.payoff(s) == payoff


def test_every_ending_is_zero_sum():
    ends = terminals(game)
    assert len(ends) == 30                      # 6 种发法 × 5 种打法
    assert all(sum(game.payoff(s)) == 0 for s in ends)


@pytest.mark.parametrize("alpha", [0, 0.1, 0.25, 1 / 3])
def test_textbook_answer_loses_one_eighteenth(alpha):
    """规则写对了的最强证据：按教科书最优解打，先手平均每手正好输 1/18。"""
    v0, v1 = expected_value(game, game.answer(alpha))
    assert v0 == pytest.approx(-1 / 18)
    assert v1 == pytest.approx(1 / 18)


def test_uniform_play_value_and_sampling_agree():
    strategy = uniform(game)
    exact = expected_value(game, strategy)[0]
    assert exact == pytest.approx(1 / 8)        # 两边都乱打时先手每手赢 1/8
    rng = random.Random(1)
    n = 40000
    sampled = sum(play_out(game, strategy, rng)[0] for _ in range(n)) / n
    assert abs(sampled - exact) < 0.03          # 抽样打出来的平均值要和精确值对得上


def test_answer_is_a_valid_strategy():
    for alpha in (0, 0.2, 1 / 3):
        strategy = game.answer(alpha)
        assert set(strategy) == set(infosets(game))
        for key, probs in strategy.items():
            assert set(probs) == set(infosets(game)[key][1])
            assert sum(probs.values()) == pytest.approx(1)
            assert all(p >= -1e-12 for p in probs.values())
    with pytest.raises(ValueError):
        game.answer(0.5)


def run(lines, *argv):
    feed = iter(lines)
    out = io.StringIO()

    def fake_input(prompt=""):
        out.write(prompt)
        try:
            line = next(feed)
        except StopIteration:
            raise EOFError
        out.write(line + "\n")
        return line

    main(list(argv), input_fn=fake_input, out=out)
    return out.getvalue()


def test_cli_list():
    text = run([], "kuhn", "--list")
    assert "一共有 12 个决策点（先手 6 个，后手 6 个）" in text
    assert "先手拿 J：刚发完牌" in text and "后手拿 K：先手下注" in text


def test_cli_play_and_bad_input():
    lines = ["zzz", "", "c", "x", "f", "b", "c"] * 30   # 乱按：不合法的会被拒绝，合法的会被执行
    text = run(lines, "kuhn", "--seed", "1", "--opponent", "answer")
    assert "你对 教科书最优解" in text
    assert "只能输入" in text
    assert "平均每手" in text and text.rstrip().endswith("再见。")
    assert "Traceback" not in text
    assert run(["x", "q"], "--seed", "2") == run(["x", "q"], "--seed", "2")


def test_deal_stops_at_first_decision():
    s = deal(game, random.Random(3))
    assert len(s[0]) == 2 and s[1] == "" and game.player(s) == 0
