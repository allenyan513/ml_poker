"""全下或弃牌：规则写对了，现成的 CFR / 抽样 CFR 学出来的表和公开答案对得上。"""

import io
import random

import pytest

from holdem.preflop import CLASSES, INDEX
from holdem.toy.base import CHANCE, draw, expected_value, infosets, size, uniform
from holdem.toy.exploit import best_response, exploitability
from holdem.toy.mccfr import MCCFR
from holdem.toy.play import main
from holdem.toy.pushfold import PUBLIC_RANGE, PUBLIC_SHARE, PushFold, grid, parse_range, share

game = PushFold(10)
AA, KK, SEVEN_TWO = INDEX["AA"], INDEX["KK"], INDEX["72o"]


def test_size():
    sets = infosets(game)
    assert len(sets) == 338
    assert sum(1 for p, _ in sets.values() if p == 0) == 169
    assert sets["AKs:"] == (0, ("f", "p")) and sets["AKs:p"] == (1, ("f", "c"))
    assert size(game) == 1 + 169 * 169 * 5


def test_rules():
    root = game.root()
    assert game.player(root) == CHANCE
    assert sum(p for _, p in game.chance(root)) == pytest.approx(1)
    s = game.next(root, (AA, SEVEN_TWO))
    assert game.player(s) == 0 and game.infoset(s) == "AA:"
    assert game.payoff(game.next(s, "f")) == (-0.5, 0.5)       # 小盲弃牌，输小盲
    pushed = game.next(s, "p")
    assert game.player(pushed) == 1 and game.infoset(pushed) == "72o:p"  # 大盲只看得到自己的牌
    assert game.payoff(game.next(pushed, "f")) == (1.0, -1.0)  # 大盲弃牌，输大盲
    won, lost = game.payoff(game.next(pushed, "c"))
    assert won == -lost and 7 < won < 8                        # AA 对 72o 约 88%：10 × (2 × 0.88 − 1)


def test_stack_scales_the_showdown_only():
    deep = PushFold(20)
    s = (AA, KK, "pc")
    assert deep.payoff(s)[0] == pytest.approx(2 * game.payoff(s)[0])
    assert deep.payoff((AA, KK, "f")) == game.payoff((AA, KK, "f"))


def test_draw_follows_the_deal_odds():
    rng = random.Random(1)
    n = 40_000
    hits = sum(draw(game, game.root(), rng)[0] == AA for _ in range(n))
    assert hits / n == pytest.approx(6 / 1326, abs=0.0015)  # 小盲拿到 AA 的机会是 1/221


def test_yardstick_on_simple_strategies():
    examples = game.examples()
    # 什么牌都弃：对手当小盲全下就白赢 1，当大盲坐着白赢 0.5
    assert exploitability(game, examples["rock"][1]) == pytest.approx(0.75)
    assert expected_value(game, examples["rock"][1])[0] == pytest.approx(-0.5)
    assert exploitability(game, examples["maniac"][1]) == pytest.approx(0.473, abs=0.005)
    won, plan = best_response(game, examples["maniac"][1], 1)  # 对付什么牌都全下的小盲：好牌才跟
    assert plan["AA:p"]["c"] == 1 and plan["72o:p"]["f"] == 1 and plan["K5o:p"]["c"] == 1


def test_range_notation():
    assert parse_range("QQ+") == {"QQ", "KK", "AA"}
    assert parse_range("T9s") == {"T9s"}
    assert parse_range("Q9o+") == {"Q9o", "QTo", "QJo"}
    assert len(parse_range("Ax+")) == 24 and len(parse_range("Kx+")) == 46
    weight = lambda n: 6 if len(n) == 2 else 4 if n.endswith("s") else 12
    for stack, texts in PUBLIC_RANGE.items():  # 展开后的占比和原表的百分数一致
        for text, expected in zip(texts, PUBLIC_SHARE[stack]):
            assert sum(map(weight, parse_range(text))) / 13.26 == pytest.approx(expected, abs=0.05)


@pytest.fixture(scope="module")
def learned():
    solver = MCCFR(game, seed=1)
    solver.run(1_000_000)
    return {**uniform(game), **solver.average()}


def test_mccfr_learns_the_chart(learned):
    assert exploitability(game, learned) < 0.01   # 乱打是 0.5，单位是大盲
    assert learned["AA:"]["p"] > 0.99 and learned["AA:p"]["c"] > 0.99
    assert learned["72o:p"]["f"] > 0.99 and learned["32o:"]["f"] > 0.9
    assert learned["22:"]["p"] > 0.95             # 短筹码时小对子也全下
    assert learned["K2o:"]["p"] > 0.8 and learned["K2o:p"]["f"] > 0.9  # 同一手牌：敢全下，不敢跟


def test_matches_the_public_answer(learned):
    push, call = PUBLIC_SHARE[10]
    assert share(learned, "", "p") * 100 == pytest.approx(push, abs=3)
    assert share(learned, "p", "c") * 100 == pytest.approx(call, abs=3)
    for suffix, action, text in (("", "p", PUBLIC_RANGE[10][0]), ("p", "c", PUBLIC_RANGE[10][1])):
        ref = parse_range(text)
        wrong = [n for n in CLASSES if (learned[f"{n}:{suffix}"][action] > 0.5) != (n in ref)]
        assert len(wrong) <= 10, wrong  # 边界上的牌全下和弃牌几乎一样好，允许对不上


def test_grid_layout(learned):
    cells = grid(learned, "", "p")
    assert len(cells) == 13 and all(len(row) == 13 for row in cells)
    assert cells[0][0] == learned["AA:"]["p"]     # 左上角 AA
    assert cells[0][1] == learned["AKs:"]["p"]    # 右上是同花
    assert cells[1][0] == learned["AKo:"]["p"]    # 左下是不同花
    assert cells[12][12] == learned["22:"]["p"]


def test_cli(tmp_path):
    out = io.StringIO()
    main(["pushfold", "--list"], out=out)
    assert "338 个决策点" in out.getvalue() and "AKs" in out.getvalue()
    path = tmp_path / "pf.json"
    out = io.StringIO()
    main(["pushfold", "--train", "20000", "--algo", "mccfr", "--seed", "1", "--strategy-file", str(path)], out=out)
    assert "全下或弃牌（每人 10 个大盲）" in out.getvalue()
    out = io.StringIO()
    main(["pushfold", "--show", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "小盲全下：占所有起手牌的" in text and "公开的答案（10 个大盲）" in text and "类和答案一致" in text
    with pytest.raises(SystemExit):
        main(["kuhn", "--stack", "20", "--list"], out=io.StringIO())


@pytest.mark.parametrize("stack", [10, 15, 20])
def test_public_answer_is_an_equilibrium_in_this_model(stack):
    """不靠任何求解器：把公开的答案原样放进来量，几乎没法被针对。说明规则、胜率表、量尺三样都对。"""
    model = PushFold(stack)
    push, call = (parse_range(text) for text in PUBLIC_RANGE[stack])
    public = {}
    for name in CLASSES:
        public[f"{name}:"] = {"f": 0.0 if name in push else 1.0, "p": 1.0 if name in push else 0.0}
        public[f"{name}:p"] = {"f": 0.0 if name in call else 1.0, "c": 1.0 if name in call else 0.0}
    assert exploitability(model, public) < 0.002  # 单位是大盲；乱打是 0.5 左右
