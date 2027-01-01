"""The shipped pro clone (phase 5): plain Python, no PyTorch, at any table size. Training is tested in test_deep_clone.py."""

import subprocess
import sys

import pytest

from holdem import cli
from holdem.clone.bot import ALLIN, FIRST, OUTPUTS, PASS, CloneBot, allowed, choose, shipped_path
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


def test_command_line_letter_p_needs_no_torch():
    assert cli._bots_ok("ppppp") and cli._bots_ok("ptl") and not cli._bots_ok("pa")
    assert isinstance(cli._make_bot("p", 0.5), CloneBot)
    code = ("import sys; from holdem.cli import _make_bot; from holdem.game import Game; g = Game(list('abcdef')); g.start_hand();"
            "g.apply(_make_bot('p', 0.3).act(g.view(g.to_act))); assert 'torch' not in sys.modules and 'numpy' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
