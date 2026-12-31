import random

import pytest

from holdem.cards import FLUSH, PAIR, STRAIGHT, cards
from holdem.game import CALL, RAISE, Game
from holdem.odds import describe_hole, equity, hint, outs, strength


@pytest.mark.parametrize("hole, expected", [
    ("As Ah", 0.852),   # these are the published preflop equities "against one random hand"
    ("As Ks", 0.670),
    ("2s 2h", 0.503),
    ("7s 2h", 0.346),
])
def test_preflop_equity_matches_known_numbers(hole, expected):
    eq = equity(cards(hole), [], 1, 30000, random.Random(1))
    assert abs(eq - expected) < 0.012


def test_equity_extremes_and_more_opponents():
    rng = random.Random(2)
    assert equity(cards("As Ks"), cards("Qs Js Ts 2d 3c"), 1, 500, rng) == 1.0   # royal flush
    assert equity(cards("2c 3d"), cards("As Ks Qs Js Ts"), 3, 500, rng) == 0.25  # the board is the best hand, four players split
    heads_up = equity(cards("As Ah"), [], 1, 5000, rng)
    six_max = equity(cards("As Ah"), [], 5, 5000, rng)
    assert six_max < heads_up
    assert strength(six_max, 5) > 0.9          # still a strong hand once back on the same yardstick
    assert abs(strength(1 / 6, 5) - 0.5) < 1e-9


def test_outs():
    assert outs(cards("As Js"), cards("Ks 7s 2d")) == {FLUSH: 9, PAIR: 6}      # flush draw + two overcards
    assert outs(cards("9c 8d"), cards("7s 6h 2d"))[STRAIGHT] == 8             # open-ended straight draw
    assert outs(cards("8c 8d"), cards("Ks 7s 2d")).get(2) is None             # the board pairing is not my improvement
    assert outs(cards("As Js"), []) == {}


def test_hint_numbers():
    g = Game(["me", "bot"], button=1)          # the bot is the button and acts first preflop
    g.start_hand(holes={0: cards("As Js")}, board=cards("Ks 7s 2d"))
    g.apply(RAISE(6))
    g.apply(CALL)
    g.apply(RAISE(6))                          # on the flop I bet 6 first
    g.apply(RAISE(18))                         # the bot raises to 18
    tip = hint(g.view(0), random.Random(3), 3000)
    assert (tip.pot, tip.to_call) == (36, 12)
    assert tip.need == pytest.approx(0.25)
    assert tip.ev_call == pytest.approx(tip.equity * 48 - 12)
    assert 0.55 < tip.equity < 0.75
    assert tip.outs == (("Flush", 9), ("Pair", 6))
    assert tip.outs_chance == pytest.approx(15 / 47)
    assert tip.advice in ("Raise", "Call")


def test_hint_says_fold_with_trash_against_all_in():
    g = Game(["me", "bot"], button=1)
    g.start_hand(holes={0: cards("7c 2h")})
    g.apply(RAISE(200))                        # the bot goes all-in right away preflop
    tip = hint(g.view(0), random.Random(4), 2000)
    assert tip.to_call == 198 and tip.need == pytest.approx(198 / 400)
    assert tip.advice == "Fold" and tip.ev_call < 0


def test_hint_does_not_call_a_shove_on_thin_odds():
    """The formula says the odds are just good enough, but the opponent is all-in: equity is against random cards, so the advice should not be to call."""
    g = Game(["me", "bot"], button=1)
    g.start_hand(holes={0: cards("7c 2h")})
    g.apply(CALL)
    g.apply(RAISE(60))
    g.apply(RAISE(200))
    tip = hint(g.view(0), random.Random(4), 2000)
    assert abs(tip.equity - tip.need) < 0.03   # roughly break-even on paper
    assert tip.advice == "Fold"


def test_describe_hole():
    assert describe_hole(cards("8c 8d")) == "Pocket 8"
    assert describe_hole(cards("Js As")) == "A J suited"
    assert describe_hole(cards("7c Kh")) == "K 7 offsuit"


def test_quick_equity_reads_the_table_before_the_flop_and_keeps_the_simulation_noise():
    """Before the flop the rule bots read a table instead of simulating; mean and spread must match the simulation."""
    import statistics

    from holdem import preflop
    from holdem.odds import equity, quick_equity
    rng = random.Random(1)
    table = preflop.crowd()
    assert len(table) == 169 and all(len(row) == 8 for row in table)
    assert all(row[0] > row[-1] for row in table)                         # every hand is worth less against more opponents
    hole = list(preflop.combos("AKs")[0])
    simulated = [equity(hole, [], 3, 300, rng) for _ in range(300)]
    quick = [quick_equity(hole, [], 3, 300, rng) for _ in range(300)]
    assert statistics.mean(quick) == pytest.approx(statistics.mean(simulated), abs=0.01)
    assert statistics.stdev(quick) == pytest.approx(statistics.stdev(simulated), rel=0.25)
    board = [0, 5, 22]
    rest = [c for c in range(52) if c not in board][:2]
    assert quick_equity(rest, board, 2, 50, random.Random(4)) == equity(rest, board, 2, 50, random.Random(4))   # after the flop: unchanged
