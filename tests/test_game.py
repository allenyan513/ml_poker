import random

import pytest

from holdem.bots import RandomBot
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game, IllegalAction


def play(game, *actions):
    for a in actions:
        game.apply(a)


def test_heads_up_positions():
    g = Game(["a", "b"], button=0)
    g.start_hand()
    assert (g.sb_seat, g.bb_seat) == (0, 1)      # heads-up: the button is the small blind
    assert g.stacks == [199, 198]
    assert g.to_act == 0                          # preflop the button acts first
    g.apply(CALL)
    assert g.to_act == 1                          # the big blind still gets one chance to act
    assert g.legal().check and g.legal().raise_min == 4
    g.apply(CHECK)
    assert g.street == 1 and g.to_act == 1        # after the flop the big blind acts first
    g.apply(CHECK)
    g.apply(CHECK)
    assert g.street == 2


def test_three_handed_positions_and_button_moves():
    g = Game(["a", "b", "c"], button=0)
    g.start_hand()
    assert (g.button, g.sb_seat, g.bb_seat, g.to_act) == (0, 1, 2, 0)
    play(g, FOLD, FOLD)
    assert g.hand_over and g.stacks == [200, 199, 201]
    g.start_hand()
    assert (g.button, g.sb_seat, g.bb_seat, g.to_act) == (1, 2, 0, 1)


def test_min_raise_and_illegal_actions_leave_state_alone():
    g = Game(["a", "b"], button=0)
    g.start_hand()
    before = (list(g.stacks), list(g.bets), g.to_act, len(g.events))
    for bad in (CHECK, RAISE(3), RAISE(500), RAISE(-4)):
        with pytest.raises(IllegalAction):
            g.apply(bad)
    assert (list(g.stacks), list(g.bets), g.to_act, len(g.events)) == before
    g.apply(RAISE(6))                       # raised by 4
    assert g.legal().raise_min == 10        # the next raise must add at least 4 too
    with pytest.raises(IllegalAction):
        g.apply(RAISE(9))
    g.apply(RAISE(20))                      # raised by 14
    assert g.legal().raise_min == 34
    g.apply(CALL)
    with pytest.raises(IllegalAction):
        g.apply(FOLD)                       # cannot fold when nobody has bet
    with pytest.raises(IllegalAction):
        g.apply(CALL)


def test_fold_wins_and_uncalled_bet_returns():
    g = Game(["a", "b"], button=0)
    g.start_hand()
    play(g, RAISE(6), CALL, RAISE(50), FOLD)   # on the flop b bets 50, a folds
    assert g.hand_over and not g.result.showdown
    assert g.stacks == [194, 206]
    assert g.result.pot_total == 12            # the uncalled 50 does not count toward the pot
    assert g.result.shown == {}                # no showdown, no cards shown


def test_short_all_in_does_not_reopen_raising():
    g = Game(["a", "b", "c"], button=0)
    g.stacks = [500, 500, 150]
    g.start_hand()
    play(g, CALL, CALL, CHECK)                 # all see the flop, pot 6
    play(g, RAISE(100))                        # b bets 100
    play(g, RAISE(148))                        # c is all-in for the last 148, short of a full raise
    assert g.to_act == 0
    assert g.legal().raise_min == 248          # a has not acted yet and may raise: 148 + 100
    g.apply(CALL)
    lg = g.legal()                             # back to b: only 48 short, cannot raise again
    assert g.to_act == 1 and lg.call == 48 and lg.raise_max == 0
    with pytest.raises(IllegalAction):
        g.apply(RAISE(400))
    g.apply(CALL)
    assert g.street == 2 and g.to_act == 1     # c is all-in, a and b carry on


def test_side_pots():
    g = Game(["a", "b", "c"], button=0)
    g.stacks = [50, 120, 300]
    g.start_hand(holes={0: cards("As Ad"), 1: cards("Ks Kd"), 2: cards("7c 2h")},
                 board=cards("3s 8d Jc 4h 9s"))
    play(g, RAISE(50), RAISE(120), CALL)       # a all-in for 50, b all-in for 120, c calls
    assert g.hand_over and g.result.showdown
    assert [p["amount"] for p in g.result.pots] == [150, 140]
    assert g.result.pots[0]["winners"] == {0: 150}   # all three are in the main pot, AA wins
    assert g.result.pots[1]["winners"] == {1: 140}   # only b and c are in the side pot, KK wins
    assert g.stacks == [150, 140, 180]


def test_all_in_runs_out_board_and_refunds_extra():
    g = Game(["a", "b"], button=0)
    g.stacks = [40, 200]
    g.start_hand(holes={0: cards("As Ad"), 1: cards("7c 2h")}, board=cards("3s 8d Jc 4h 9s"))
    play(g, RAISE(40), CALL)
    assert g.hand_over and len(g.board) == 5
    assert g.stacks == [80, 160]
    g2 = Game(["a", "b"], button=1)
    g2.stacks = [40, 200]
    g2.start_hand(holes={0: cards("7c 2h"), 1: cards("As Ad")}, board=cards("3s 8d Jc 4h 9s"))
    play(g2, RAISE(200), CALL)                 # b all-in for 200, a can only call 40, the extra 160 is returned
    assert g2.stacks == [0, 240]
    assert g2.result.pot_total == 80


def test_split_pot_and_odd_chip():
    g = Game(["a", "b", "c"], button=0)
    board = cards("As Ks Qd Jc Th")            # the board itself is a straight, everyone splits
    g.start_hand(holes={0: cards("2c 3d"), 1: cards("2d 3h"), 2: cards("4c 4d")}, board=board)
    play(g, FOLD, CALL, CHECK, *[CHECK] * 6)
    assert g.result.pots[0]["winners"] == {1: 2, 2: 2}
    g = Game(["a", "b", "c"], button=0)
    g.start_hand(holes={0: cards("2c 3d"), 1: cards("2d 3h"), 2: cards("4c 4d")}, board=board)
    play(g, RAISE(5), FOLD, CALL, *[CHECK] * 6)   # pot 11, a and c split, the odd chip goes to c, first left of the button
    assert g.result.pots[0]["winners"] == {2: 6, 0: 5}
    assert sum(g.stacks) == 600


def test_blind_all_in():
    g = Game(["a", "b"], button=0)
    g.stacks = [1, 200]                        # a is all-in just posting the small blind
    g.start_hand()
    assert g.hand_over and sum(g.stacks) == 201
    assert g.result.pot_total == 2


def test_record_is_json_ready():
    import json
    g = Game(["a", "b"], button=0, seed=1)
    g.start_hand()
    play(g, CALL, CHECK, *[CHECK] * 6)
    rec = json.loads(json.dumps(g.record()))
    assert rec["showdown"] and len(rec["board"]) == 5 and sum(rec["deltas"]) == 0
    assert all(len(h) == 2 for h in rec["holes"])


@pytest.mark.parametrize("players", [2, 3, 6])
def test_soak_random_play(players):
    """10,000 hands of random play (three table sizes in total): total chips stay the same, every hand finishes, no illegal state shows up."""
    hands = {2: 4000, 3: 3000, 6: 3000}[players]
    rng = random.Random(players)
    g = Game([str(i) for i in range(players)], seed=players)
    bots = [RandomBot(seed=rng.random()) for _ in range(players)]
    total = 200 * players
    showdowns = side_pots = 0
    for _ in range(hands):
        if not g.can_start():
            g.stacks = [200] * players
        g.start_hand()
        steps = 0
        while not g.hand_over:
            seat = g.to_act
            assert g.in_hand[seat] and g.stacks[seat] > 0
            g.apply(bots[seat].act(g.view(seat)))
            steps += 1
            assert steps < 400, "this hand never finishes"
        assert sum(g.stacks) == total
        assert all(s >= 0 for s in g.stacks)
        assert sum(g.result.deltas) == 0
        showdowns += g.result.showdown
        side_pots += len(g.result.pots) > 1
    assert showdowns > hands // 20
    if players > 2:
        assert side_pots > 20      # side pots really were exercised
