"""Push/fold: the rules are right, and the table the existing CFR / sampled CFR learns agrees with the published answer."""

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
    assert game.payoff(game.next(s, "f")) == (-0.5, 0.5)       # small blind folds, loses the small blind
    pushed = game.next(s, "p")
    assert game.player(pushed) == 1 and game.infoset(pushed) == "72o:p"  # the big blind sees only their own hand
    assert game.payoff(game.next(pushed, "f")) == (1.0, -1.0)  # big blind folds, loses the big blind
    won, lost = game.payoff(game.next(pushed, "c"))
    assert won == -lost and 7 < won < 8                        # AA vs 72o is about 88%: 10 × (2 × 0.88 − 1)


def test_stack_scales_the_showdown_only():
    deep = PushFold(20)
    s = (AA, KK, "pc")
    assert deep.payoff(s)[0] == pytest.approx(2 * game.payoff(s)[0])
    assert deep.payoff((AA, KK, "f")) == game.payoff((AA, KK, "f"))


def test_draw_follows_the_deal_odds():
    rng = random.Random(1)
    n = 40_000
    hits = sum(draw(game, game.root(), rng)[0] == AA for _ in range(n))
    assert hits / n == pytest.approx(6 / 1326, abs=0.0015)  # the small blind is dealt AA 1 time in 221


def test_yardstick_on_simple_strategies():
    examples = game.examples()
    # Folds every hand: the opponent wins a free 1 by pushing as the small blind, and a free 0.5 by just sitting as the big blind
    assert exploitability(game, examples["rock"][1]) == pytest.approx(0.75)
    assert expected_value(game, examples["rock"][1])[0] == pytest.approx(-0.5)
    assert exploitability(game, examples["maniac"][1]) == pytest.approx(0.473, abs=0.005)
    won, plan = best_response(game, examples["maniac"][1], 1)  # against a small blind that pushes every hand: call only with good hands
    assert plan["AA:p"]["c"] == 1 and plan["72o:p"]["f"] == 1 and plan["K5o:p"]["c"] == 1


def test_range_notation():
    assert parse_range("QQ+") == {"QQ", "KK", "AA"}
    assert parse_range("T9s") == {"T9s"}
    assert parse_range("Q9o+") == {"Q9o", "QTo", "QJo"}
    assert len(parse_range("Ax+")) == 24 and len(parse_range("Kx+")) == 46
    weight = lambda n: 6 if len(n) == 2 else 4 if n.endswith("s") else 12
    for stack, texts in PUBLIC_RANGE.items():  # the expanded share matches the source table's percentages
        for text, expected in zip(texts, PUBLIC_SHARE[stack]):
            assert sum(map(weight, parse_range(text))) / 13.26 == pytest.approx(expected, abs=0.05)


@pytest.fixture(scope="module")
def learned():
    solver = MCCFR(game, seed=1)
    solver.run(1_000_000)
    return {**uniform(game), **solver.average()}


def test_mccfr_learns_the_chart(learned):
    assert exploitability(game, learned) < 0.01   # random play is 0.5, in big blinds
    assert learned["AA:"]["p"] > 0.99 and learned["AA:p"]["c"] > 0.99
    assert learned["72o:p"]["f"] > 0.99 and learned["32o:"]["f"] > 0.9
    assert learned["22:"]["p"] > 0.95             # with short stacks even small pairs go all-in
    assert learned["K2o:"]["p"] > 0.8 and learned["K2o:p"]["f"] > 0.9  # same hand: fine to push, not to call


def test_matches_the_public_answer(learned):
    push, call = PUBLIC_SHARE[10]
    assert share(learned, "", "p") * 100 == pytest.approx(push, abs=3)
    assert share(learned, "p", "c") * 100 == pytest.approx(call, abs=3)
    for suffix, action, text in (("", "p", PUBLIC_RANGE[10][0]), ("p", "c", PUBLIC_RANGE[10][1])):
        ref = parse_range(text)
        wrong = [n for n in CLASSES if (learned[f"{n}:{suffix}"][action] > 0.5) != (n in ref)]
        assert len(wrong) <= 10, wrong  # for borderline hands all-in and fold are almost equally good, so mismatches are allowed


def test_grid_layout(learned):
    cells = grid(learned, "", "p")
    assert len(cells) == 13 and all(len(row) == 13 for row in cells)
    assert cells[0][0] == learned["AA:"]["p"]     # top left is AA
    assert cells[0][1] == learned["AKs:"]["p"]    # top right is suited
    assert cells[1][0] == learned["AKo:"]["p"]    # bottom left is offsuit
    assert cells[12][12] == learned["22:"]["p"]


def test_cli(tmp_path):
    out = io.StringIO()
    main(["pushfold", "--list"], out=out)
    assert "338 infosets" in out.getvalue() and "AKs" in out.getvalue()
    path = tmp_path / "pf.json"
    out = io.StringIO()
    main(["pushfold", "--train", "20000", "--algo", "mccfr", "--seed", "1", "--strategy-file", str(path)], out=out)
    assert "Push/fold (10 bb each)" in out.getvalue()
    out = io.StringIO()
    main(["pushfold", "--show", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "Small blind all-in: " in text and "Published answer (10 bb)" in text and "classes match the answer" in text
    with pytest.raises(SystemExit):
        main(["kuhn", "--stack", "20", "--list"], out=io.StringIO())


@pytest.mark.parametrize("stack", [10, 15, 20])
def test_public_answer_is_an_equilibrium_in_this_model(stack):
    """No solver involved: measure the published answer as it is, and it is almost impossible to exploit. So the rules, the equity table and the yardstick are all right."""
    model = PushFold(stack)
    push, call = (parse_range(text) for text in PUBLIC_RANGE[stack])
    public = {}
    for name in CLASSES:
        public[f"{name}:"] = {"f": 0.0 if name in push else 1.0, "p": 1.0 if name in push else 0.0}
        public[f"{name}:p"] = {"f": 0.0 if name in call else 1.0, "c": 1.0 if name in call else 0.0}
    assert exploitability(model, public) < 0.002  # in big blinds; random play is about 0.5
