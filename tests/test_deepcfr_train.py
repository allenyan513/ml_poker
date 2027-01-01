"""Phase 4, step 5: the proper training run. Training state saves and resumes; models save and load; both yardsticks work. Skipped automatically without PyTorch."""

import io
import pickle
import random

import pytest

from holdem.blueprint.betting import Rules
from holdem.toy.kuhn import Kuhn

SMALL = {"traversals": 50, "steps": 10, "policy_steps": 20, "policy_batch": 64, "capacity": 5000}
RULES = Rules(sizes="p", cap=1)


@pytest.fixture(scope="module")
def T():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from holdem.deepcfr import train as module
    return module


@pytest.fixture(scope="module")
def pool():
    from holdem.blueprint.abstraction import Pool
    return Pool.build(200, samples=20, seed=3, workers=1)


@pytest.fixture(scope="module")
def reader(T, pool):
    from holdem.nets.reader import train_reader
    return train_reader(pool, steps=20, dim=8, width=16, batch=64)


@pytest.fixture(scope="module")
def trained(T, reader, pool, tmp_path_factory):
    """A small model trained for under a second, shared by the tests below."""
    folder = tmp_path_factory.mktemp("models") / T.tag(RULES)
    pool.save(folder.parent / "pool.bin")
    trainer = T.Trainer(RULES, folder, reader, seed=1, **SMALL)
    trainer.train(0.3, marks=(0.1,))
    return trainer


@pytest.mark.parametrize("batched", [False, True])
def test_saved_state_continues_exactly_where_it_stopped(T, batched):
    """Train 2 iterations, save, load and train 2 more = train 4 in one go: sample pools, regret networks and random numbers all pick up exactly."""
    import torch

    from holdem.deepcfr.cfr import DeepCFR
    settings = dict(traversals=30, steps=20, capacity=300, batched=batched)   # pool deliberately small: random replacement once full must match too
    whole = DeepCFR(Kuhn(), seed=3, **settings)
    whole.run(4)

    first = DeepCFR(Kuhn(), seed=3, **settings)
    first.run(2)
    saved = pickle.loads(pickle.dumps(first.state()))
    second = DeepCFR(Kuhn(), seed=99, **settings)      # a different seed is fine: the random-number state comes from the save
    second.restore(saved)
    assert second.iterations == 2 and second.regrets[0].seen == first.regrets[0].seen
    second.run(2)

    assert second.iterations == whole.iterations == 4 and second.nodes == whole.nodes
    for a, b in zip((*whole.regrets, whole.played), (*second.regrets, second.played)):
        assert a.size == b.size and a.seen == b.seen
        assert (a.x[:a.size] == b.x[:b.size]).all() and (a.y[:a.size] == b.y[:b.size]).all()
    for a, b in zip(whole.nets, second.nets):
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_trainer_leaves_snapshots_and_a_checkpoint(T, trained):
    folder, solver = trained.folder, trained.solver
    assert {p.name for p in folder.iterdir()} == {"policy.pt", "snapshots", "checkpoint.pkl", "training.json"}
    assert len(trained.history) == 2 == len(list((folder / "snapshots").glob("*.pt")))
    first, last = trained.history
    assert 0 < first[0] < last[0] == solver.iterations and first[1] >= 0.1 and last[1] >= 0.3
    assert last[2] == solver.regrets[0].seen + solver.regrets[1].seen and last[3] == solver.played.seen
    assert trained.elapsed >= 0.3


def test_policy_file_needs_nothing_else(T, trained):
    """A saved model carries its betting scheme and network size: loading needs no card-reader file, and it answers like the network in training."""
    import torch

    meta, player = T.load_policy(trained.folder / "policy.pt")
    assert (meta["sizes"], meta["cap"], meta["width"], meta["dim"]) == ("p", 1, 16, 8)
    assert meta["iterations"] == trained.solver.iterations and meta["walks"] == meta["iterations"] * SMALL["traversals"]
    assert meta["settings"] == SMALL and meta["history"] == trained.history
    key = "AsKd:"
    row = torch.from_numpy(trained.encoder.encode(key))[None]
    with torch.no_grad():
        assert torch.equal(player.policy(row), trained.solver.policy(row))
    probs = T.spot(player, key)
    assert set(probs) == {"f", "c", "p", "a"} and abs(sum(probs.values()) - 1) < 1e-5
    early, _ = T.load_policy(sorted((trained.folder / "snapshots").glob("*.pt"))[0])
    assert early["iterations"] == trained.history[0][0]


def test_resume_picks_up_the_saved_run(T, trained, reader, tmp_path):
    import shutil

    folder = tmp_path / T.tag(RULES)
    shutil.copytree(trained.folder, folder)
    again = T.Trainer(RULES, folder, reader, seed=7, traversals=999)     # settings follow what was saved last time
    assert again.resume()
    assert again.settings == SMALL and again.seed == 1 and again.solver.traversals == 50
    assert again.solver.iterations == trained.solver.iterations and again.history == trained.history
    assert again.solver.regrets[1].seen == trained.solver.regrets[1].seen
    before = again.elapsed
    again.train(0.1, marks=())
    assert again.solver.iterations > trained.solver.iterations and again.elapsed >= before + 0.1
    assert len(again.history) == 3 == len(list((folder / "snapshots").glob("*.pt")))
    again.train(2e-4, marks=(again.elapsed + 1e-4,))                     # one iteration crosses both time points: only one snapshot kept
    assert len(again.history) == 4 and again.history[-1][0] == again.history[-2][0] + 1
    assert not T.Trainer(RULES, tmp_path / "nothing", reader).resume()


def test_exploiter_finds_an_obvious_leak(T, pool):
    """The opponent folds whenever it can: the exploiter should learn to bet every hand and collect the blinds."""
    from holdem.blueprint.abstraction import Abstracted
    from holdem.deepcfr.game import duel

    game = Abstracted(RULES, 10, pool)

    def folder(game, s):
        acts = game.actions(s)
        return {"f": 1} if "f" in acts else {"x": 1}

    rival = T.Exploiter(game, folder, seed=1)
    rival.run(300)
    assert rival.iterations == 300 and rival.regret
    mean, _ = duel(game, rival.player(), folder, 200, random.Random(2))
    assert mean > 0.5                                   # big blind collects 0.5 for free, small blind raises and takes 1
    blind = T.Exploiter(game, None, seed=1)             # the exploited side plays at random
    blind.run(20)
    assert blind.regret


def test_curve_and_exploit_are_saved(T, trained):
    folder, pool_path = trained.folder, trained.folder.parent / "pool.bin"
    result = T.curve(RULES, folder, pool_path, deals=20, workers=1)
    assert result["deals"] == 20 and [row[0] for row in result["rows"]] == [line[0] for line in trained.history]
    assert all(len(row) in (4, 6) for row in result["rows"])
    out = io.StringIO()
    T.show_curve(folder, lambda text="": print(text, file=out))
    assert "vs random" in out.getvalue() and out.getvalue().count("±") >= 2

    result = T.exploit(RULES, folder, pool_path, iterations=30, deals=20, workers=1)
    assert [row[0] for row in result["rows"]][0] == "Network (real cards)" and result["rows"][-1][0] == "Random"
    assert result["model"][0] == trained.solver.iterations
    out = io.StringIO()
    T.show_exploit(folder, lambda text="": print(text, file=out))
    assert "30 iterations" in out.getvalue() and "Random" in out.getvalue()


def test_preflop_grid_asks_one_hand_per_class(T, trained):
    _, player = T.load_policy(trained.folder / "policy.pt")
    raises, folds = T.preflop_grid(player, "", "pa"), T.preflop_grid(player, "", "f")
    assert len(raises) == 13 and all(len(row) == 13 for row in raises)
    assert all(0 <= r <= 1 and 0 <= f <= 1 and r + f <= 1 + 1e-5 for a, b in zip(raises, folds) for r, f in zip(a, b))
    aces = T.spot(player, "AsAh:")                      # the top-left cell asks about A♠A♥
    assert abs(raises[0][0] - aces["p"] - aces["a"]) < 1e-6


def test_cli(T, pool, tmp_path):
    from holdem.deepcfr import cfr, game as hunl

    where = ["--dir", str(tmp_path / "models"), "--pool", str(tmp_path / "pool.bin"), "--sizes", "p", "--cap", "1"]
    small = ["--traversals", "50", "--steps", "10", "--policy-steps", "20", "--policy-batch", "64", "--capacity", "5000"]

    def run(*argv) -> str:
        out = io.StringIO()
        cfr.main(["train", *argv, *where], out=out)
        return out.getvalue()

    assert "has not been trained yet" in run()
    with pytest.raises(SystemExit):                     # no pre-trained card reader yet
        run("0.005", *small)
    pool.save(tmp_path / "pool.bin")
    hunl.main(["--reader", "20", "--dir", str(tmp_path / "models"), "--pool", str(tmp_path / "pool.bin")], out=io.StringIO())

    text = run("0.005", *small)
    assert "Starting from scratch" in text and "frozen" in text and "Model saved to" in text and "50 traversals per player" in text
    text = run("0.005")
    assert "Resuming" in text and "50 traversals per player" in text
    assert "Starting from scratch" in run("0.005", "--fresh", *small)

    assert "The curve has not been measured yet" in run() and "No exploiter has been trained against it yet" in run()
    assert "vs random" in run("--curve", "20", "--workers", "1")
    assert "Exploited" in run("--exploit", "30", "--deals", "20", "--workers", "1")
    text = run()
    assert "cards are not bucketed" in text and "vs random" in text and "Exploited" in text and "Small blind's first action: raise" in text

    for bad in (["0"], ["--curve", "0"], ["--exploit", "0"], ["--steps", "0", "1"], ["--workers", "0", "--curve"]):
        with pytest.raises(SystemExit):
            run(*bad)
    with pytest.raises(SystemExit):
        cfr.main(["train", "--sizes", "z"], out=io.StringIO())
