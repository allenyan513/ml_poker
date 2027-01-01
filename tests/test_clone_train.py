"""Imitation (phase 5 step 1): actions <-> output cells, inputs from a View, a tiny training run, the bot at a six-player table."""

import io
import random

import pytest

torch = pytest.importorskip("torch")

from holdem.bots import Bot, RandomBot
from holdem.cards import cards
from holdem.clone import bot as table
from holdem.clone import train as clone
from holdem.clone.train import (ALLIN, FIRST, NUMBERS, OUTPUTS, PASS, CloneBot, Data, allowed, baseline, chooser, encode,
                               export, fit, label, load, numbers, realize, save, selfplay, style)
from holdem.game import CALL, CHECK, FOLD, RAISE, Game


def random_hands(count, seed=5, seats=6):
    return selfplay(lambda seat, s: RandomBot(s), count, seats=seats, seed=seed, stack=200, sb=1, bb=2)


def test_every_action_lands_in_a_legal_cell_and_comes_back():
    rng = random.Random(1)
    seen = set()
    for _, steps in random_hands(300):
        for view, action in steps:
            cell, mask = label(view, action), allowed(view)
            assert mask[cell] and mask[PASS] and mask[0] == view.legal.fold
            seen.add(cell)
            for other in range(OUTPUTS):
                if mask[other]:                          # a legal cell turns into a legal action that is read back as the same cell
                    back = realize(view, other, rng)
                    game_legal = view.legal
                    if back.kind == "raise":
                        assert game_legal.raise_min <= back.amount <= game_legal.raise_max
                    assert label(view, back) == other or (back.kind == "raise" and abs(label(view, back) - other) == 1)
    assert seen == set(range(OUTPUTS))


def test_cells_for_a_known_spot():
    game = Game(["a", "b", "c"], stack=200, sb=1, bb=2, button=0)
    game.start_hand(holes={0: cards("As Kd")})
    view = game.view(0)                                  # button opens: pot 3, 2 to call
    assert label(view, FOLD) == 0 and label(view, CALL) == PASS and label(view, RAISE(200)) == ALLIN
    assert label(view, RAISE(5)) == FIRST + 3            # call 2, add 3 = 0.6 of the pot of 5
    assert label(view, RAISE(7)) == FIRST + 4            # the pot-sized raise
    assert not allowed(view)[FIRST] and allowed(view)[FIRST + 1]   # the minimum raise (to 4) is already 0.4 pot
    row = encode(view)
    assert row[:7] == [*cards("As Kd"), 52, 52, 52, 52, 52] and len(row) == 7 + NUMBERS == len(numbers(view)) + 7
    assert numbers(view)[:4] == [1, 0, 0, 0] and numbers(view)[4:10] == [1, 0, 0, 0, 0, 0]   # preflop, on the button
    game.apply(CALL)
    game.apply(CALL)
    assert label(game.view(2), CHECK) == PASS and not allowed(game.view(2))[0]   # big blind may check: no folding


def test_train_save_load_and_play(tmp_path):
    played = selfplay(lambda seat, s: Bot("tlc"[seat % 3], seed=s, iters=30), 150, seed=2, stack=200, sb=1, bb=2)
    hands = [({"players": names}, None, steps) for names, steps in played]
    data = Data(hands, "clone1")
    everyone = Data(hands, "pros")
    assert len(everyone.train[0]) > 3 * len(data.train[0]) and len(data.test[0]) > 0
    with pytest.raises(ValueError):
        Data(hands, "nobody")
    net, history = fit(everyone, epochs=8, batch=32, width=32, dim=8)
    assert history[-1]["train"] < history[0]["train"] and history[-1]["loss"] < baseline(everyone)["loss"]
    meta = {"who": "pros", "outputs": OUTPUTS, "numbers": NUMBERS, "width": 32, "dim": 8, **history[-1]}
    path = tmp_path / "clone-pros.pt"
    save(net, meta, path)
    again = load(path)[1]
    view = hands[0][2][0][0]
    a, b = CloneBot(net, 1).probs(view), CloneBot(again, 1).probs(view)
    assert a == pytest.approx(b) and sum(a) == pytest.approx(1) and all(p == 0 for p, ok in zip(a, allowed(view)) if not ok)
    assert CloneBot.load(path=path, seed=3).net is CloneBot.load(path=path, seed=4).net        # read once per process
    export(net, meta, tmp_path / "clone.json.gz")        # the same network as plain numbers, computed without PyTorch
    plain = table.CloneBot.load(1, tmp_path / "clone.json.gz")
    for _, _, steps in hands[:40]:
        for spot, _ in steps:
            assert plain.probs(spot) == pytest.approx(CloneBot(net, 1).probs(spot), abs=1e-4)
    with pytest.raises(FileNotFoundError):
        CloneBot.load("nobody", path=tmp_path / "missing.pt")
    for seats in (2, 3, 6, 9):                           # any table size; selfplay checks that chips are conserved
        selfplay(lambda seat, s: CloneBot(again, s), 30, seats=seats, seed=seats, stack=200, sb=1, bb=2)
    mixed = [CloneBot(again, 1), Bot("t", seed=2, iters=30), RandomBot(3), CloneBot(again, 4)]
    game = Game(["a", "b", "c", "d"], seed=8)
    for _ in range(40):                                  # stacks carry over, players bust
        if not game.can_start():
            break
        game.start_hand()
        while not game.hand_over:
            game.apply(mixed[game.to_act].act(game.view(game.to_act)))
    assert sum(game.stacks) == 800


def test_style_numbers_on_hands_counted_by_hand():
    game = Game(["hero", "x", "y"], stack=200, sb=1, bb=2, button=0)
    steps = []

    def do(action):
        view = game.view(game.to_act)
        game.apply(action)
        steps.append((view, action))

    game.start_hand()
    for action in (RAISE(5), FOLD, RAISE(16), CALL, RAISE(16), CALL, CHECK, RAISE(40), FOLD):
        do(action)                                       # hero opens to 2.5bb, y 3-bets, hero calls; flop y bets half pot, hero calls; turn y checks, hero bets 40 into 65, y folds
    s = style([(game.names, steps)], chooser("hero"))
    assert (s["hands"], s["vpip"], s["pfr"], s["open"]) == (1, 100, 100, 2.5)
    assert (s["bet"], s["fold"], s["allin"]) == (100, 0, 0) and s["betsize"] == pytest.approx(40 / 65)
    them = style([(game.names, steps)], chooser("y"))
    assert them["threebet"] == 100 and them["fold"] == 100 and them["bet"] == 50
    assert style([(game.names, steps)])["hands"] == 3


def test_command_line(tmp_path, monkeypatch):
    out = io.StringIO()
    with pytest.raises(SystemExit, match="git clone"):
        clone.main(["--data", str(tmp_path / "none")], out)
    from test_clone_phh import HAND, write
    for i in range(30):
        write(tmp_path, f"hands/{i}.phh", HAND)
    monkeypatch.setattr(clone, "models_dir", lambda: tmp_path / "models")
    clone.main(["--data", str(tmp_path / "hands"), "--train", "2", "--scratch"], out)
    clone.main(["--data", str(tmp_path / "hands"), "--style", "20"], out)
    clone.main(["--data", str(tmp_path / "hands")], out)
    text = out.getvalue()
    assert "30 hands replayed" in text and "never looks at its cards" in text and "Saved" in text
    assert "six clones" in text and "real Pluribus" in text and "clone of pros: held-out loss" in text
