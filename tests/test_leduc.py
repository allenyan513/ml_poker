"""Leduc poker: the rules are right, and the CFR and yardstick code works on it unchanged."""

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
    assert sum(1 for key in sets if "/" not in key) == 18      # round 1: 3 cards × 6 spots
    assert {acts for _, acts in sets.values()} == {("x", "b"), ("f", "c", "r"), ("f", "c")}


def test_deal_probabilities():
    assert sum(p for _, p in game.chance(game.root())) == pytest.approx(1)
    for cards in itertools.product(range(3), repeat=2):
        boards = dict(game.chance(at(cards, -1, "xx")))
        assert sum(boards.values()) == pytest.approx(1)
        if cards[0] == cards[1]:
            assert cards[0] not in boards                      # both cards of that rank are in hand, so the board cannot be it
    assert dict(game.chance(at((0, 2), -1, "xx"))) == {0: 0.25, 1: 0.5, 2: 0.25}


def test_turn_order_and_actions():
    s = at((0, 2), -1, "")
    assert game.player(s) == 0 and game.actions(s) == ("x", "b")
    s = game.next(s, "b")
    assert game.player(s) == 1 and game.actions(s) == ("f", "c", "r")
    s = game.next(s, "r")
    assert game.player(s) == 0 and game.actions(s) == ("f", "c")   # only one raise per round
    s = game.next(s, "c")
    assert game.player(s) == CHANCE and not game.is_over(s)        # round 1 is done, turn the board card
    s = game.next(s, 1)
    assert s == ((0, 2), 1, "brc/") and game.player(s) == 0        # the first player acts first in round 2 as well
    assert game.infoset(s) == "JQ:brc/"
    s = game.next(game.next(s, "x"), "x")
    assert game.is_over(s)


@pytest.mark.parametrize("cards, board, history, first_player_wins", [
    ((2, 0), 1, "xx/xx", 1),          # no pair, K beats J, only the antes are in
    ((0, 2), 0, "xx/xx", 1),          # J pairs the board and beats K
    ((0, 2), 2, "xx/xx", -1),
    ((1, 1), 0, "bc/bc", 0),          # equal hole cards, split
    ((2, 0), 1, "bc/xx", 3),          # round 1 bet of 2 is called
    ((2, 0), 1, "brc/xx", 5),         # round 1 bet and raise: each puts in 1 + 4
    ((2, 0), 1, "bc/bc", 7),          # round 2 bets are 4
    ((2, 0), 1, "brc/brc", 13),       # the biggest pot: each puts in 1 + 4 + 8
    ((0, 2), 1, "xbrc/xbrc", -13),
    ((0, 2), -1, "bf", 1),            # second player folds, first wins the ante
    ((2, 0), -1, "xbf", -1),          # first player checks then folds, loses the ante
    ((2, 0), -1, "brf", -3),          # first player bets, is raised and folds: loses 1 + 2
    ((2, 0), -1, "xbrf", 3),
    ((0, 2), 1, "bc/bf", 3),          # round 2 bet, second player folds: wins the 3 they already put in
    ((0, 2), 1, "bc/xbf", -3),
    ((0, 2), 1, "bc/brf", -7),        # first player bets 4 then folds: loses 3 + 4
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
    """The state records ranks only. Treating the 6 cards as all different and dealing hand by hand should give the same result."""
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
    # Second player holds Q: they see the same thing whether the first player holds J or K
    assert game.infoset(at((0, 1), -1, "b")) == game.infoset(at((2, 1), -1, "b")) == "Q:b"
    assert game.infoset(at((0, 1), 2, "bc/b")) == game.infoset(at((2, 1), 2, "bc/b")) == "QK:bc/b"
    # when the first player's own card differs, what they see differs
    assert game.infoset(at((0, 1), 2, "xx/")) != game.infoset(at((2, 1), 2, "xx/"))


def test_yardstick_on_named_strategies():
    examples = game.examples()
    assert exploitability(game, examples["random"][1]) == pytest.approx(2.373611, abs=1e-5)
    assert exploitability(game, examples["caller"][1]) == pytest.approx(22 / 15)
    for _, strategy in examples.values():
        assert set(strategy) == set(infosets(game))


def test_cfr_and_yardstick_know_nothing_about_leduc():
    """The point of step 5: CFR and the yardstick know only the common interface in base.py, so a new game needs no change to them."""
    for module in (cfr, exploit):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        assert "leduc" not in source and "kuhn" not in source


def test_cfr_learns_leduc():
    solver = CFR(game)
    solver.run(300)
    avg = solver.average()
    assert exploitability(game, avg) < 0.1                 # down from 2.37 for random play
    assert -0.12 < expected_value(game, avg)[0] < -0.06    # at the optimum the first player loses about 0.086 per hand
    assert avg["K:x"]["b"] > 0.9                           # second player holds K, opponent checked: bet
    assert avg["J:b"]["f"] > 0.6                           # second player holds J facing a bet: mostly fold
    assert avg["JK:xx/xb"]["f"] > 0.9                      # unpaired J facing a bet: fold
    assert avg["JJ:xx/xb"]["r"] > 0.9                      # paired and facing a bet: raise
    assert avg["JJ:xx/"]["x"] > 0.8                        # it also learned to trap: check a pair first, then raise when the opponent bets


def test_cli(tmp_path):
    out = io.StringIO()
    main(["leduc", "--list"], out=out)
    assert "has 288 infosets" in out.getvalue() and "Add --all to list them all" in out.getvalue()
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
    assert "200 iterations of self-play" in out.getvalue() and path.exists()
    out = io.StringIO()
    main(["leduc", "--show", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "Hole card pairs the board" in text and "No pair, holding J" in text and "Training progress" in text
    assert "Textbook solution" not in text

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
    assert "Board: " in text and "The opponent's hand was" in text and "Goodbye" in text
