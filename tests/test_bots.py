import dataclasses
import random

import pytest

from holdem.bots import STYLES, Bot, RandomBot
from holdem.cards import cards
from holdem.game import CALL, RAISE, Game, View
from holdem.odds import hint


def test_view_has_no_hidden_fields():
    # Adding a field to View will trip this test: first think hard about whether this seat can really see the new field
    assert {f.name for f in dataclasses.fields(View)} == {
        "seat", "hole", "board", "street", "hand_no", "names", "button", "sb", "bb", "pot",
        "stacks", "bets", "in_hand", "current_bet", "legal", "history",
    }


@pytest.mark.parametrize("style", list(STYLES))
def test_bot_and_hint_cannot_see_hidden_cards(style):
    """With the opponent's hole cards and the undealt cards swapped out, the bot's decision and the hint must be exactly the same."""
    def spot(their_hole, future):
        g = Game(["bot", "them"], button=0)
        g.start_hand(holes={0: cards("Qs Jd"), 1: cards(their_hole)},
                     board=cards("Qh 8c 3d " + future))
        g.apply(CALL)
        g.apply(RAISE(6))
        g.apply(CALL)
        g.apply(RAISE(8))      # the opponent bets on the flop, it is the bot's turn
        return g.view(0)

    a = spot("Ah Ad", "2s 2c")
    b = spot("7c 4h", "Kc Ks")
    assert a == b
    for seed in range(20):
        assert Bot(style, seed=seed).act(a) == Bot(style, seed=seed).act(b)
    assert hint(a, random.Random(1), 500) == hint(b, random.Random(1), 500)


def _duel(bot_a, bot_b, hands, seed):
    """Two bots play `hands` heads-up hands, each starting from 200 chips. Returns how much a wins per hand on average."""
    g = Game(["a", "b"], seed=seed)
    bots = [bot_a, bot_b]
    profit = 0
    for _ in range(hands):
        g.stacks = [200, 200]
        g.start_hand()
        while not g.hand_over:
            g.apply(bots[g.to_act].act(g.view(g.to_act)))   # an illegal action from a bot raises here
        assert sum(g.stacks) == 400
        profit += g.result.deltas[0]
    return profit / hands


@pytest.mark.parametrize("style", list(STYLES))
def test_bots_beat_random_player(style):
    won = _duel(Bot(style, seed=1, iters=100), RandomBot(seed=2), hands=400, seed=3)
    assert won > 2, f"{style} only wins {won:.1f} per hand on average"


def test_bots_play_legally_at_a_full_table():
    g = Game([str(i) for i in range(6)], seed=5)
    bots = [Bot("ctlctl"[i], seed=i, iters=60) for i in range(6)]
    for _ in range(150):
        if not g.can_start():
            g.stacks = [200] * 6
        g.start_hand()
        while not g.hand_over:
            g.apply(bots[g.to_act].act(g.view(g.to_act)))
        assert sum(g.stacks) == 1200
