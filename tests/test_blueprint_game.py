"""Scaled-down heads-up hold'em: a hand plays through the common interface, results match the real engine,
and sampled CFR runs unchanged."""

import io
import random

import pytest

from holdem.blueprint.betting import Rules, Tree
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game
from holdem.blueprint.game import HeadsUp, exact_cards, main, speed
from holdem.toy import cfr, exploit, mccfr
from holdem.toy.base import CHANCE, deal, play_out
from holdem.toy.mccfr import MCCFR

game = HeadsUp()


def dealt(text: str):
    """'As Kd | 7c 7d | Ah 8s 2c 9d 3h' -> the state with cards dealt and nobody having acted yet."""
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
        game.chance(root)  # cannot be listed, only sampled


def test_a_hand_through_the_interface():
    s = dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h")
    assert game.player(s) == 0 and game.actions(s) == ("f", "c", "h", "p", "a")
    assert game.infoset(s) == "AKo:"                       # preflop uses the 169 classes
    s = walk(s, "p")
    assert game.player(s) == 1 and game.infoset(s) == "77:p"
    s = walk(s, "c")
    assert game.player(s) == 1 and game.infoset(s) == "7c7d|Ah8s2c:pc/"   # after the flop the big blind acts first and sees three board cards
    s = walk(s, "x")
    assert game.infoset(s) == "AsKd|Ah8s2c:pc/x"
    s = walk(s, "pc")                                      # small blind bets pot 12, big blind calls
    assert game.infoset(s) == "7c7d|Ah8s2c9d:pc/xpc/"
    s = walk(s, "xxxx")
    assert game.is_over(s) and game.payoff(s) == (9.0, -9.0)  # pair of A beats pair of 7: 18 put in each = 9 bb


def test_fold_and_tie():
    s = dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h")
    assert game.payoff(walk(s, "f")) == (-0.5, 0.5)
    assert game.payoff(walk(s, "pf")) == (1.0, -1.0)
    assert game.payoff(walk(s, "ppf")) == (-3.0, 3.0)      # small blind raises to 6 then folds, losing 3 bb
    tie = dealt("As 2d | Ad 3c | Kh Kc Qs Qd Jh")           # two pair on the board plus an A is the best hand: split
    assert game.payoff(walk(tie, "ac")) == (0.0, 0.0)


def test_showdown_is_judged_per_deal():
    """One deal is compared only once; a new deal is compared again."""
    a = walk(dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h"), "ac")
    b = walk(dealt("7c 7d | As Kd | Ah 8s 2c 9d 3h"), "ac")
    assert [game.payoff(s) for s in (a, b, a, a, b)] == [(100.0, -100.0), (-100.0, 100.0), (100.0, -100.0),
                                                        (100.0, -100.0), (-100.0, 100.0)]


def test_infoset_hides_what_the_player_cannot_see():
    a = walk(dealt("As Kd | 7c 7d | Ah 8s 2c 9d 3h"), "pc")
    b = walk(dealt("Qs Qh | 7c 7d | Ah 8s 2c 5d 4h"), "pc")  # the opponent's cards and the unseen turn and river all changed
    assert game.infoset(a) == game.infoset(b)


def test_payoffs_match_the_real_engine():
    rng = random.Random(3)
    for _ in range(300):
        s = deal(game, rng)
        cards9 = s[0]
        real = Game(["Small blind", "Big blind"], button=0)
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
    for module in (cfr, exploit, mccfr):  # the algorithms' code never names a specific game
        code = open(module.__file__, encoding="utf-8").read().split('"""', 2)[2].lower()
        assert "hunl" not in code and "holdem" not in code and "betting" not in code


def test_cards_plug_decides_how_many_infosets():
    """Infoset = how the cards are written + the betting action string. Wipe out the cards and the only
    infosets left are the nodes of the betting tree."""
    rules = Rules(sizes="p", cap=1)
    blind = HeadsUp(rules, cards=lambda hole, board: "")
    solver = MCCFR(blind, seed=1)
    solver.run(3000)
    assert len(solver.regret) <= sum(Tree(rules).count()["decisions"]) == 320
    seen = MCCFR(HeadsUp(rules), seed=1)
    seen.run(3000)
    assert len(seen.regret) > 20 * len(solver.regret)  # cards not abstracted: nearly every infoset is seen only once


def test_exact_cards_ignores_card_order():
    assert exact_cards((0, 5), ()) == exact_cards((5, 0), ())
    assert exact_cards((0, 5), (10, 20, 30)) == exact_cards((5, 0), (30, 10, 20))
    assert exact_cards((0, 5), (10, 20, 30, 40)) != exact_cards((0, 5), (10, 20, 40, 30))  # the turn comes later, it cannot swap with the flop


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
    assert "36,992" in text and "hp/3" in text and "199 options" in text
    out = io.StringIO()
    main(["--hand", "--seed", "2"], out=out)
    assert "── Preflop ──" in out.getvalue() and "Result: small blind" in out.getvalue()
    lines = []
    speed(lambda text="": lines.append(text), seconds=0.05)
    assert any("hp/3" in line for line in lines)
    with pytest.raises(SystemExit):
        main(["--sizes", "xyz"], out=io.StringIO())
