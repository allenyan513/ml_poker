"""Training: trains by time, saves snapshots, resumes after a stop; the yardstick (an exploiter built
to beat it) goes down with training."""

import io
import json
import random

import pytest

from holdem.blueprint.abstraction import Abstracted, Pool
from holdem.blueprint.betting import Rules
from holdem.blueprint.train import (Exploiter, Trainer, curve, duel, exploit, load_strategy, main, pack, save_strategy,
                              show_curve, tag, total_regret)
from holdem.toy.mccfr import MCCFR

RULES = Rules(sizes="p", cap=1)
K = 3


@pytest.fixture(scope="module")
def pool():
    return Pool.build(600, samples=30, seed=3, workers=1)


@pytest.fixture(scope="module")
def game(pool):
    return Abstracted(RULES, K, pool, pool.cuts())


@pytest.fixture(scope="module")
def learned(game):
    solver = MCCFR(game, seed=1)
    solver.run(30000)
    return pack(solver.average())


def test_pack_keeps_weights_small_and_never_empty():
    packed = pack({"a": {"f": 0.25, "c": 0.75}, "b": {"f": 0.0004, "c": 0.9996}, "c": {"x": 1 / 3, "p": 1 / 3, "a": 1 / 3}})
    assert packed == {"a": {"f": 250, "c": 750}, "b": {"c": 1000}, "c": {"x": 333, "p": 333, "a": 333}}


def test_strategy_file_round_trip(tmp_path, learned):
    save_strategy(tmp_path / "s.json.gz", {"k": K, "iterations": 7}, {"AA:": {"f": 0.0, "p": 0.6, "a": 0.4}})
    meta, strategy = load_strategy(tmp_path / "s.json.gz")
    assert meta == {"k": K, "iterations": 7} and strategy == {"AA:": {"p": 600, "a": 400}}
    assert tag(RULES, K) == "p1-k3" and tag(Rules(sizes="", cap=0), 10) == "a0-k10"


def test_trainer_saves_snapshots_on_schedule(game, tmp_path):
    trainer = Trainer(game, tmp_path, seed=1)
    lines = []
    trainer.train(1.2, lambda text="": lines.append(text), marks=(0.4, 0.8, 5.0))
    rounds = [row[0] for row in trainer.history]
    assert len(rounds) == 3 and rounds == sorted(set(rounds))            # one each at 0.4 s, 0.8 s and at the end
    assert [row[1] for row in trainer.history] == pytest.approx([0.4, 0.8, 1.2], abs=0.1)
    assert len(lines) == 4
    names = sorted(path.name for path in (tmp_path / "snapshots").iterdir())
    assert names == [f"{n:010d}.json.gz" for n in rounds]
    meta, strategy = load_strategy(tmp_path / "strategy.json.gz")
    assert meta["iterations"] == rounds[-1] == trainer.solver.iterations
    assert (meta["sizes"], meta["cap"], meta["k"], meta["stack"]) == ("p", 1, K, 200)
    assert meta["infosets"] == game.infoset_count() >= meta["seen"] == len(strategy)
    assert meta["history"] == trainer.history
    early, _ = load_strategy(tmp_path / "snapshots" / names[0])
    assert early["iterations"] == rounds[0] and len(early["history"]) == 1
    for probs in strategy.values():
        assert 990 <= sum(probs.values()) <= 1010 and all(v > 0 for v in probs.values())


def test_training_can_be_resumed(game, tmp_path):
    assert not Trainer(game, tmp_path).resume()                           # no training state
    first = Trainer(game, tmp_path, seed=1)
    first.train(0.5, marks=())
    again = Trainer(game, tmp_path, seed=99)
    assert again.resume()
    assert again.solver.iterations == first.solver.iterations and again.elapsed == first.elapsed
    assert again.solver.regret == first.solver.regret and again.solver.total == first.solver.total
    assert again.solver.rng.getstate() == first.solver.rng.getstate()
    again.train(0.5, marks=())
    assert again.solver.iterations > first.solver.iterations
    assert again.elapsed == pytest.approx(1.0, abs=0.1) and len(again.history) == 2
    assert len(list((tmp_path / "snapshots").iterdir())) == 2


def test_regret_per_round_goes_down(game):
    solver = MCCFR(game, seed=2)
    solver.run(500)
    early = total_regret(solver)
    solver.run(8000)
    assert 0 < total_regret(solver) < early / 2


def test_exploiter_never_changes_the_frozen_side(game, learned):
    before = json.dumps(learned, sort_keys=True)
    rival = Exploiter(game, learned, seed=1)
    rival.run(300)
    assert json.dumps(learned, sort_keys=True) == before and rival.iterations == 300
    plan = rival.strategy()
    assert plan and all(len(probs) == 1 for probs in plan.values())       # one action only at each infoset
    for key, probs in plan.items():
        assert next(iter(probs)) in rival.regret[key]


def test_exploiter_finds_less_to_win_from_a_trained_strategy(game, learned):
    from_random, se = exploit(game, {}, 6000, 6000, seed=1)
    from_trained, _ = exploit(game, learned, 6000, 6000, seed=1)
    assert se > 0 and from_random > 4                                     # random play loses several bb per hand
    assert from_trained < from_random / 4


def test_duel_swaps_seats_on_every_deal(game, learned):
    rng = random.Random(4)
    mirror, se = duel(game, learned, learned, 3000, rng)
    assert abs(mirror) < 4 * se                                           # playing itself: breaks even
    win, se = duel(game, learned, None, 3000, rng)
    assert win > 4 * se > 0                                               # against random play: a clear win
    lose, _ = duel(game, None, learned, 3000, rng)
    assert lose < 0


def test_curve_measures_every_snapshot(game, pool, tmp_path):
    trainer = Trainer(game, tmp_path / "bp", seed=1)
    trainer.train(1.0, marks=(0.3,))
    pool.save(tmp_path / "pool.bin")
    rows = curve(RULES, K, tmp_path / "bp", tmp_path / "pool.bin", 1500, 1500, workers=1)
    assert [row[0] for row in rows] == [0] + [row[0] for row in trainer.history]
    assert rows[0][2] > rows[-1][2]                                       # random play is easier to exploit than a trained strategy
    saved = json.loads((tmp_path / "bp" / "curve.json").read_text())
    assert saved["rows"] == rows and saved["iterations"] == 1500
    lines = []
    show_curve(tmp_path / "bp", lambda text="": lines.append(text))
    assert any("Untrained" in line for line in lines) and any("█" in line for line in lines)
    show_curve(tmp_path / "nothing", lines.append)                        # never measured: prints nothing, raises nothing


def test_cli(pool, tmp_path):
    def run(*args):
        out = io.StringIO()
        main(["--sizes", "p", "--cap", "1", "-k", "3", "--dir", str(tmp_path / "bp"),
              "--pool", str(tmp_path / "pool.bin"), *args], out=out)
        return out.getvalue()

    assert "has not been trained yet" in run()
    with pytest.raises(SystemExit):
        run("--train", "0.01")                                            # no deal pool
    pool.save(tmp_path / "pool.bin")
    with pytest.raises(SystemExit):
        run("--curve", "100")                                             # no snapshots
    text = run("--train", "0.01")
    assert "Starting from scratch" in text and "Infosets reached" in text
    text = run("--train", "0.01", "--curve", "800", "--deals", "500", "--workers", "1")
    assert "Resuming" in text and "Exploited for" in text
    assert len(list((tmp_path / "bp" / "snapshots").iterdir())) == 2
    text = run()
    assert "Blueprint: pot, all-in" in text and "Small blind's first action: raise" in text
    assert "Training curve" in text and "b2" in text
    text = run("--train", "0.01", "--fresh")
    assert "Starting from scratch" in text and len(list((tmp_path / "bp" / "snapshots").iterdir())) == 1
    assert not (tmp_path / "bp" / "curve.json").exists()
    with pytest.raises(SystemExit):
        main(["--sizes", "xyz"], out=io.StringIO())
