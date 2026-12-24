"""The shipped pro clone (phase 5): plain Python, no PyTorch, at any table size. Training is tested in test_deep_clone.py."""

import subprocess
import sys

import pytest

from holdem import cli
from holdem.clone import ALLIN, FIRST, OUTPUTS, PASS, PERSONAS, CloneBot, allowed, choose, shipped_path
from holdem.game import Game


def test_shipped_clone_plays_legal_hands_at_every_table_size():
    assert shipped_path().exists() and shipped_path().stat().st_size < 600_000
    assert CloneBot.load(1).weights is CloneBot.load(2).weights          # the file is read once per process
    kinds = set()
    for seats in (2, 3, 6):
        bots = [CloneBot.load(seed=10 * seats + i) for i in range(seats)]
        game = Game([f"p{i}" for i in range(seats)], stack=200, sb=1, bb=2, seed=seats)
        for _ in range(25):
            game.stacks = [200] * seats
            game.start_hand()
            while not game.hand_over:
                view = game.view(game.to_act)
                probs = bots[view.seat].probs(view)
                assert len(probs) == OUTPUTS and sum(probs) == pytest.approx(1)
                assert all(p == 0 for p, ok in zip(probs, allowed(view)) if not ok)
                action = bots[view.seat].act(view)
                kinds.add(action.kind)
                game.apply(action)                                       # the engine raises on anything illegal
            assert sum(game.stacks) == 200 * seats
    assert kinds == {"fold", "check", "call", "raise"}


def test_choose_ignores_illegal_cells():
    probs = choose([5.0, 1.0, 1.0], [False, True, True])
    assert probs == [0.0, 0.5, 0.5]


def test_personas_lean_the_same_network():
    """A persona adds fixed numbers to the scores: same cards, same network, different leanings. Illegal cells stay at 0."""
    assert list(PERSONAS) == ["pro", "maniac", "station", "rock", "gambler"] and not any(PERSONAS["pro"].bias)
    assert choose([0.0, 0.0], [True, True], [1.0, 0.0])[0] == pytest.approx(2.718281828 / 3.718281828)
    bots = {key: CloneBot.load(seed=1, persona=key) for key in PERSONAS}
    total = dict.fromkeys(PERSONAS, None)
    spots = 0
    game = Game([f"p{i}" for i in range(6)], stack=200, sb=1, bb=2, seed=5)
    driver = CloneBot.load(seed=9)
    for _ in range(40):
        game.stacks = [200] * 6
        game.start_hand()
        while not game.hand_over:
            view = game.view(game.to_act)
            if view.legal.fold and view.legal.raise_max:
                spots += 1
                for key, bot in bots.items():
                    probs = bot.probs(view)
                    assert sum(probs) == pytest.approx(1) and all(p == 0 for p, ok in zip(probs, allowed(view)) if not ok)
                    fold, call, raises, big = probs[0], probs[PASS], sum(probs[FIRST:]), sum(probs[FIRST + 5:])
                    total[key] = [a + b for a, b in zip(total[key] or [0] * 4, (fold, call, raises, big))]
                    action = bot.act(view)                               # sized by the persona's own top, still legal
                    assert action.kind != "raise" or view.legal.raise_min <= action.amount <= view.legal.raise_max
            game.apply(driver.act(view))
    fold, call, raises, big = ({key: total[key][i] / spots for key in PERSONAS} for i in range(4))
    assert spots > 100
    assert fold["rock"] > fold["pro"] > fold["maniac"] and fold["pro"] > fold["station"]
    assert raises["maniac"] > raises["pro"] > raises["station"] and call["station"] > call["pro"]
    assert big["gambler"] > 3 * big["pro"] and big["maniac"] > big["pro"]
    assert ALLIN == OUTPUTS - 1


def test_command_line_letter_p_needs_no_torch():
    assert cli._bots_ok("ppppp") and cli._bots_ok("ptl") and not cli._bots_ok("pa")
    assert isinstance(cli._make_bot("p", 0.5), CloneBot)
    code = ("import sys; from holdem.cli import _make_bot; from holdem.game import Game; g = Game(list('abcdef')); g.start_hand();"
            "g.apply(_make_bot('p', 0.3).act(g.view(g.to_act))); assert 'torch' not in sys.modules and 'numpy' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
