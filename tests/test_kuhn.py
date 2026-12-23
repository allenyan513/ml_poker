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
    assert sets["K:"] == (0, ("x", "b"))       # first player opening: check / bet
    assert sets["J:x"] == (1, ("x", "b"))      # second player, after the first player checked
    assert sets["Q:b"] == (1, ("f", "c"))      # second player, facing a bet
    assert sets["Q:xb"] == (0, ("f", "c"))     # first player checked and now faces a bet


def test_same_view_same_decision_point():
    # First player holds K: whether the opponent holds J or Q, it is the same infoset to the first player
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
    ((K, J), "xx", (1, -1)),     # both check, showdown, the higher card wins 1
    ((J, K), "xx", (-1, 1)),
    ((J, K), "bf", (1, -1)),     # first player bluffs with J, second folds: first wins 1
    ((K, J), "bc", (2, -2)),     # bet and call, showdown, wins 2
    ((J, Q), "bc", (-2, 2)),
    ((K, J), "xbf", (-1, 1)),    # first player checks then folds: loses 1 even with the higher card
    ((Q, K), "xbc", (-2, 2)),
])
def test_payoffs(cards, history, payoff):
    s = (cards, history)
    assert game.is_over(s)
    assert game.payoff(s) == payoff


def test_every_ending_is_zero_sum():
    ends = terminals(game)
    assert len(ends) == 30                      # 6 deals × 5 lines of play
    assert all(sum(game.payoff(s)) == 0 for s in ends)


@pytest.mark.parametrize("alpha", [0, 0.1, 0.25, 1 / 3])
def test_textbook_answer_loses_one_eighteenth(alpha):
    """The strongest evidence the rules are right: under the textbook solution the first player loses exactly 1/18 per hand on average."""
    v0, v1 = expected_value(game, game.answer(alpha))
    assert v0 == pytest.approx(-1 / 18)
    assert v1 == pytest.approx(1 / 18)


def test_uniform_play_value_and_sampling_agree():
    strategy = uniform(game)
    exact = expected_value(game, strategy)[0]
    assert exact == pytest.approx(1 / 8)        # with both sides playing at random the first player wins 1/8 per hand
    rng = random.Random(1)
    n = 40000
    sampled = sum(play_out(game, strategy, rng)[0] for _ in range(n)) / n
    assert abs(sampled - exact) < 0.03          # the sampled average has to agree with the exact value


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
    assert "has 12 infosets (first player 6, second player 6)" in text
    assert "First player holds J: cards just dealt" in text and "Second player holds K: first player bet" in text


def test_cli_play_and_bad_input():
    lines = ["zzz", "", "c", "x", "f", "b", "c"] * 30   # random key presses: illegal ones are rejected, legal ones are played
    text = run(lines, "kuhn", "--seed", "1", "--opponent", "answer")
    assert "You vs the textbook solution" in text
    assert "Please type" in text
    assert "per hand on average" in text and text.rstrip().endswith("Goodbye.")
    assert "Traceback" not in text
    assert run(["x", "q"], "--seed", "2") == run(["x", "q"], "--seed", "2")


def test_deal_stops_at_first_decision():
    s = deal(game, random.Random(3))
    assert len(s[0]) == 2 and s[1] == "" and game.player(s) == 0
