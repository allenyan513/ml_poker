"""Leduc 扑克：规则写对了，而且 CFR 和量尺的代码不用改就能用在它上面。"""

import io
import itertools
from pathlib import Path

import pytest

from holdem.toy import cfr, exploit
from holdem.toy.base import CHANCE, expected_value, infosets, terminals, uniform
from holdem.toy.cfr import CFR
from holdem.toy.exploit import exploitability
from holdem.toy.leduc import Leduc
from holdem.toy.play import main

game = Leduc()


def at(cards, board, history):
    return (cards, board, history)


def test_size():
    sets = infosets(game)
    assert len(sets) == 288
    assert sum(1 for p, _ in sets.values() if p == 0) == 144
    assert sum(1 for key in sets if "/" not in key) == 18      # 第一轮：3 种牌 × 6 个位置
    assert {acts for _, acts in sets.values()} == {("x", "b"), ("f", "c", "r"), ("f", "c")}


def test_deal_probabilities():
    assert sum(p for _, p in game.chance(game.root())) == pytest.approx(1)
    for cards in itertools.product(range(3), repeat=2):
        boards = dict(game.chance(at(cards, -1, "xx")))
        assert sum(boards.values()) == pytest.approx(1)
        if cards[0] == cards[1]:
            assert cards[0] not in boards                      # 两张都在手里，公共牌不可能再是它
    assert dict(game.chance(at((0, 2), -1, "xx"))) == {0: 0.25, 1: 0.5, 2: 0.25}


def test_turn_order_and_actions():
    s = at((0, 2), -1, "")
    assert game.player(s) == 0 and game.actions(s) == ("x", "b")
    s = game.next(s, "b")
    assert game.player(s) == 1 and game.actions(s) == ("f", "c", "r")
    s = game.next(s, "r")
    assert game.player(s) == 0 and game.actions(s) == ("f", "c")   # 每轮只能加注一次
    s = game.next(s, "c")
    assert game.player(s) == CHANCE and not game.is_over(s)        # 第一轮打完，翻公共牌
    s = game.next(s, 1)
    assert s == ((0, 2), 1, "brc/") and game.player(s) == 0        # 第二轮还是先手先行动
    assert game.infoset(s) == "JQ:brc/"
    s = game.next(game.next(s, "x"), "x")
    assert game.is_over(s)


@pytest.mark.parametrize("cards, board, history, first_player_wins", [
    ((2, 0), 1, "xx/xx", 1),          # 都没成对，K 比 J 大，各只放了底注
    ((0, 2), 0, "xx/xx", 1),          # J 和公共牌成对，赢 K
    ((0, 2), 2, "xx/xx", -1),
    ((1, 1), 0, "bc/bc", 0),          # 底牌相同，平分
    ((2, 0), 1, "bc/xx", 3),          # 第一轮下注 2 被跟
    ((2, 0), 1, "brc/xx", 5),         # 第一轮下注加注：各放 1 + 4
    ((2, 0), 1, "bc/bc", 7),          # 第二轮每次下 4
    ((2, 0), 1, "brc/brc", 13),       # 最大的底池：各放 1 + 4 + 8
    ((0, 2), 1, "xbrc/xbrc", -13),
    ((0, 2), -1, "bf", 1),            # 后手弃牌，先手赢底注
    ((2, 0), -1, "xbf", -1),          # 先手过牌后弃牌，输底注
    ((2, 0), -1, "brf", -3),          # 先手下注后被加注弃牌，输 1 + 2
    ((2, 0), -1, "xbrf", 3),
    ((0, 2), 1, "bc/bf", 3),          # 第二轮下注，后手弃牌：赢他已经放的 3
    ((0, 2), 1, "bc/xbf", -3),
    ((0, 2), 1, "bc/brf", -7),        # 先手下注 4 后弃牌：输 3 + 4
])
def test_payoff(cards, board, history, first_player_wins):
    s = at(cards, board, history)
    assert game.is_over(s)
    assert game.payoff(s) == (first_player_wins, -first_player_wins)


def test_zero_sum_and_bounded():
    ends = terminals(game)
    assert len(ends) == 1116
    for s in ends:
        a, b = game.payoff(s)
        assert a + b == 0 and abs(a) <= 13


def test_rank_shortcut_matches_six_distinct_cards():
    """状态里只记点数。把 6 张牌当成各不相同、一手一手发出来再算一遍，结果应该一样。"""
    plan = uniform(game)

    def value_with_board(cards, board):
        def walk(s):
            if game.is_over(s):
                return game.payoff(s)[0]
            if game.player(s) == CHANCE:
                return walk(game.next(s, board))
            return sum(p * walk(game.next(s, a)) for a, p in plan[game.infoset(s)].items())
        return walk((cards, -1, ""))

    deck = [0, 0, 1, 1, 2, 2]
    deals = list(itertools.permutations(range(6), 3))
    assert len(deals) == 120
    slow = sum(value_with_board((deck[a], deck[b]), deck[c]) for a, b, c in deals) / 120
    assert expected_value(game, plan)[0] == pytest.approx(slow)
    assert slow == pytest.approx(-0.078125)


def test_infoset_hides_the_opponents_card():
    # 后手拿 Q：不管先手拿 J 还是 K，他看到的都一样
    assert game.infoset(at((0, 1), -1, "b")) == game.infoset(at((2, 1), -1, "b")) == "Q:b"
    assert game.infoset(at((0, 1), 2, "bc/b")) == game.infoset(at((2, 1), 2, "bc/b")) == "QK:bc/b"
    # 先手自己的牌不同，看到的就不同
    assert game.infoset(at((0, 1), 2, "xx/")) != game.infoset(at((2, 1), 2, "xx/"))


def test_yardstick_on_named_strategies():
    examples = game.examples()
    assert exploitability(game, examples["random"][1]) == pytest.approx(2.373611, abs=1e-5)
    assert exploitability(game, examples["caller"][1]) == pytest.approx(22 / 15)
    for _, strategy in examples.values():
        assert set(strategy) == set(infosets(game))


def test_cfr_and_yardstick_know_nothing_about_leduc():
    """第 5 步的重点：CFR 和量尺只认 base.py 的通用接口，换游戏不用改它们。"""
    for module in (cfr, exploit):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        assert "leduc" not in source and "kuhn" not in source


def test_cfr_learns_leduc():
    solver = CFR(game)
    solver.run(300)
    avg = solver.average()
    assert exploitability(game, avg) < 0.1                 # 从乱打的 2.37 降下来
    assert -0.12 < expected_value(game, avg)[0] < -0.06    # 最优解下先手每手约输 0.086
    assert avg["K:x"]["b"] > 0.9                           # 后手拿 K，对手过牌：下注
    assert avg["J:b"]["f"] > 0.6                           # 后手拿 J 被下注：多数弃牌
    assert avg["JK:xx/xb"]["f"] > 0.9                      # 没成对的 J 面对下注：弃牌
    assert avg["JJ:xx/xb"]["r"] > 0.9                      # 成对了被下注：加注
    assert avg["JJ:xx/"]["x"] > 0.8                        # 它还学会了埋伏：成对后先过牌，等对手下注再加注


def test_cli(tmp_path):
    out = io.StringIO()
    main(["leduc", "--list"], out=out)
    assert "一共有 288 个决策点" in out.getvalue() and "加 --all 列出全部" in out.getvalue()
    assert len(out.getvalue().splitlines()) < 30
    out = io.StringIO()
    main(["leduc", "--list", "--all"], out=out)
    assert "KQ:brc/xbr" in out.getvalue() and len(out.getvalue().splitlines()) > 288

    out = io.StringIO()
    main(["leduc", "--measure"], out=out)
    assert "2.374" in out.getvalue() and "1.467" in out.getvalue()

    path = tmp_path / "leduc.json"
    out = io.StringIO()
    main(["leduc", "--train", "200", "--strategy-file", str(path)], out=out)
    assert "自己和自己打 200 轮" in out.getvalue() and path.exists()
    out = io.StringIO()
    main(["leduc", "--show", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "底牌和公共牌成对" in text and "没成对，拿 J" in text and "训练过程" in text
    assert "教科书最优解" not in text

    with pytest.raises(SystemExit):
        main(["leduc", "--opponent", "answer"], out=io.StringIO())


def test_cli_play_shows_the_public_card(tmp_path):
    path = tmp_path / "leduc.json"
    main(["leduc", "--train", "50", "--strategy-file", str(path)], out=io.StringIO())
    typed = iter(["b", "c", "x", "c", "x", "x", "c", "b", "c", "x", "c", "q"])
    out = io.StringIO()
    main(["leduc", "--opponent", "cfr", "--seed", "1", "--strategy-file", str(path)],
         input_fn=lambda prompt: next(typed, "q"), out=out)
    text = out.getvalue()
    assert "公共牌：" in text and "对手的牌是" in text and "再见" in text
