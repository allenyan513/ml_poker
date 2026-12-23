import io
import json

import pytest

from holdem.toy.base import expected_value, uniform
from holdem.toy.cfr import CFR, regret_matching
from holdem.toy.exploit import exploitability
from holdem.toy.kuhn import Kuhn
from holdem.toy.play import checkpoints, main

game = Kuhn()


@pytest.fixture(scope="module")
def trained():
    solver = CFR(game)
    solver.run(60_000)
    return solver.average()


def test_regret_matching():
    assert regret_matching({"x": 3.0, "b": 1.0}) == {"x": 0.75, "b": 0.25}
    assert regret_matching({"x": -2.0, "b": 4.0}) == {"x": 0.0, "b": 1.0}   # negative regret counts as 0
    assert regret_matching({"x": -1.0, "b": 0.0}) == {"x": 0.5, "b": 0.5}   # no regret at all: play evenly


def test_starts_from_uniform_play():
    solver = CFR(game)
    assert solver.current() == uniform(game)
    assert solver.step() == pytest.approx(1 / 8)          # the first iteration is both sides playing at random
    assert solver.average() == uniform(game)
    assert solver.iterations == 1


def test_exploitability_keeps_falling():
    solver = CFR(game)
    seen = []
    for mark in (1, 10, 100, 1000, 10000):
        solver.run(mark - solver.iterations)
        seen.append(exploitability(game, solver.average()))
    assert seen == sorted(seen, reverse=True)
    assert seen[0] == pytest.approx(11 / 24) and seen[-1] < 0.005


def test_converges_to_equilibrium(trained):
    assert exploitability(game, trained) < 0.001
    assert expected_value(game, trained)[0] == pytest.approx(-1 / 18, abs=0.0005)


def test_learned_strategy_matches_textbook_shape(trained):
    """Nobody taught it, yet what it learned has the same shape as the textbook solution."""
    alpha = trained["J:"]["b"]                              # how often the first player bluffs with J
    assert 0 <= alpha <= 1 / 3 + 0.02
    assert trained["K:"]["b"] == pytest.approx(3 * alpha, abs=0.03)       # bets with K 3 times as often as the bluff
    assert trained["Q:xb"]["c"] == pytest.approx(alpha + 1 / 3, abs=0.03)
    assert trained["Q:"]["b"] < 0.01                        # the middle card never bets
    assert trained["J:x"]["b"] == pytest.approx(1 / 3, abs=0.02)          # second player with J bluffs 1/3 of the time
    assert trained["Q:b"]["c"] == pytest.approx(1 / 3, abs=0.02)
    assert trained["K:b"]["c"] > 0.99 and trained["K:x"]["b"] > 0.99 and trained["K:xb"]["c"] > 0.99
    assert trained["J:b"]["f"] > 0.99 and trained["J:xb"]["f"] > 0.99      # the lowest card does not call


def test_training_is_deterministic():
    a, b = CFR(game), CFR(game)
    a.run(200)
    b.run(200)
    assert a.average() == b.average()


def test_checkpoints():
    assert checkpoints(1) == [1]
    assert checkpoints(1000) == [1, 10, 100, 1000]
    assert checkpoints(2500) == [1, 10, 100, 1000, 2500]


def test_cli_train_then_play(tmp_path):
    path = tmp_path / "kuhn.json"
    out = io.StringIO()
    main(["kuhn", "--train", "2000", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "0.45833" in text and "2000" in text and "The learned strategy was saved to" in text
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["iterations"] == 2000 and len(saved["strategy"]) == 12
    assert saved["exploitability"] == pytest.approx(exploitability(game, saved["strategy"]))

    feed = iter(["x", "c", "b", "f"] * 5)
    out = io.StringIO()

    def fake_input(prompt=""):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError

    main(["kuhn", "--opponent", "cfr", "--strategy-file", str(path), "--seed", "1"],
         input_fn=fake_input, out=out)
    assert "You vs the strategy learned by CFR in 2000 iterations" in out.getvalue()
    with pytest.raises(SystemExit):                       # trying to play before training
        main(["kuhn", "--opponent", "cfr", "--strategy-file", str(tmp_path / "none.json")], out=io.StringIO())


def test_each_round_swings_but_the_average_settles():
    """The key property of CFR: each iteration's strategy swings back and forth; the average strategy is what converges."""
    solver = CFR(game)
    now, avg = [], []
    for _ in range(2000):
        solver.step()
        now.append(solver.current()["J:x"]["b"])     # second player with J: how much it bluffs this iteration
        avg.append(solver.average()["J:x"]["b"])
    late_now, late_avg = now[1000:], avg[1000:]
    assert min(late_now) < 0.05 and max(late_now) > 0.95        # this iteration's strategy still swings between 0 and 1
    assert max(late_avg) - min(late_avg) < 0.08                 # the average strategy has settled
    assert all(abs(v - 1 / 3) < 0.06 for v in late_avg)


def test_one_third_is_the_only_unexploitable_bluff_frequency():
    from holdem.toy.exploit import best_response
    costs = {}
    for freq in (0, 0.2, 1 / 3, 0.5, 1):
        trial = game.answer()
        trial["J:x"] = {"x": 1 - freq, "b": freq}
        costs[freq] = exploitability(game, trial)
        reply = best_response(game, trial, 0)[1]["Q:xb"]
        if freq < 0.3:
            assert reply["f"] == 1.0        # too few bluffs: the opponent always folds Q
        if freq > 0.4:
            assert reply["c"] == 1.0        # too many bluffs: the opponent always calls with Q
    assert costs[1 / 3] == pytest.approx(0, abs=1e-12)
    assert costs[0] == pytest.approx(1 / 18) and costs[1] == pytest.approx(1 / 9)
    assert costs[0] > costs[0.2] > costs[1 / 3] < costs[0.5] < costs[1]


def test_cli_show(tmp_path):
    path = tmp_path / "kuhn.json"
    main(["kuhn", "--train", "3000", "--strategy-file", str(path)], out=io.StringIO())
    out = io.StringIO()
    main(["kuhn", "--show", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "Strategy learned by CFR in 3000 iterations" in text and "Textbook solution" in text
    assert "Second player holds J: first player checked" in text and "Largest gap from the textbook" in text
    assert "call or fold, no difference" in text and "always folds" in text and "always calls" in text
    assert "Training progress" in text and "█" in text
    with pytest.raises(SystemExit):
        main(["kuhn", "--show", "--strategy-file", str(tmp_path / "none.json")], out=io.StringIO())
