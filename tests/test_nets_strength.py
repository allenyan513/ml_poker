"""Phase 4, step 1: the network that guesses hand strength from the cards. Without PyTorch, the tests that need it are skipped automatically."""

import io
import random
import subprocess
import sys
from array import array

import pytest

from holdem.blueprint.abstraction import Pool, strength
from holdem.cards import cards


def test_the_rest_of_the_package_never_imports_torch():
    """The game, the rule-based bots and the tabular AI do not depend on PyTorch: only the training modules (nets/, deepcfr/, clone/train.py, rl/train.py) may use it."""
    code = ("import sys, holdem.cli, holdem.blueprint.bot, holdem.arena, holdem.blueprint.train, holdem.blueprint.abstraction, holdem.toy.play, holdem.clone.bot, holdem.clone.phh, holdem.rl.env, holdem.ring, holdem.webapi;"
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def S():
    pytest.importorskip("torch")
    from holdem.nets import strength as module
    return module


def fake_pool(n: int, seed: int = 1, rule=None) -> Pool:
    """Deal n random hands. "Hand strength" is not really computed: by default each slot gets a recognisable number; if rule is given, it is used."""
    rng = random.Random(seed)
    deck, raw, values = list(range(52)), bytearray(), array("H")
    for i in range(n):
        deal = rng.sample(deck, 9)
        raw += bytes(deal)
        for seat in (0, 1):
            for street in range(3):
                hole = deal[2 * seat:2 * seat + 2]
                values.append(rule(hole) if rule else (i * 6 + 3 * seat + street) % 10000)
    return Pool(bytes(raw), values, samples=500, seed=seed)


def easy(hole) -> int:
    """An easy-to-learn fake hand strength: the higher the two hole cards' ranks, the stronger."""
    return round(10000 * ((hole[0] >> 2) + (hole[1] >> 2)) / 24)


def test_examples_layout(S):
    pool = fake_pool(5)
    x, y = S.examples(pool, 0, 5)
    assert x.shape == (30, 7) and y.shape == (30,)
    deal = list(pool.cards[9 * 3:9 * 4])                            # deal number 3
    rows = {(street, seat): 10 * street + 5 * seat + 3 for street in range(3) for seat in (0, 1)}
    assert x[rows[0, 0]].tolist() == deal[0:2] + deal[4:7] + [52, 52]      # small blind, flop: two not dealt
    assert x[rows[1, 1]].tolist() == deal[2:4] + deal[4:8] + [52]          # big blind, turn
    assert x[rows[2, 0]].tolist() == deal[0:2] + deal[4:9]                 # river: all five there
    for (street, seat), row in rows.items():
        assert y[row].item() == pytest.approx((3 * 6 + 3 * seat + street) / 10000)
    assert S.encode(cards("As Kd"), cards("Ah 7c 2d")) == cards("As Kd Ah 7c 2d") + [52, 52]


def test_split_keeps_deals_apart(S):
    data = S.Data(fake_pool(50))
    assert len(data.train[1]) == 45 * 6 and len(data.test[1]) == 5 * 6
    seen = {tuple(sorted(row[:2])) + tuple(row[2:5]) for row in data.train[0].tolist()}
    assert not any(tuple(sorted(row[:2])) + tuple(row[2:5]) in seen for row in data.test[0].tolist())


@pytest.mark.parametrize("name", ["flat", "cards"])
def test_models_output_one_probability_per_hand(S, name):
    import torch

    torch.manual_seed(0)
    model = S.make(name)
    x, _ = S.examples(fake_pool(20), 0, 20)
    out = S.predict(model, x)
    assert out.shape == (120,) and bool(((out > 0) & (out < 1)).all())
    assert S.parameters(model) == {"flat": 92_929, "cards": 185_857}[name]
    a = S.guess(model, cards("As Kd"), cards("Ah 7c 2d"))
    assert a == pytest.approx(S.guess(model, cards("As Kd"), cards("Ah 7c 2d")))          # compute only, no learning: same cards, same number
    assert a == pytest.approx(S.guess(model, cards("Kd As"), cards("2d Ah 7c")), abs=1e-5)   # reordering cards within a group changes nothing
    assert a != pytest.approx(S.guess(model, cards("As Kd"), cards("Ah 7c 2d 9s")), abs=1e-6)
    with pytest.raises(ValueError):
        S.make("nope")


@pytest.mark.parametrize("name", ["flat", "cards"])
def test_training_learns_and_generalizes(S, name):
    import torch

    data = S.Data(fake_pool(3000, rule=easy))
    torch.manual_seed(1)
    model = S.make(name)
    before = S.measure(model, *data.test)["all"]
    history = S.fit(model, data, epochs=4, batch=256)
    after = history[-1]["test"]
    always_mean = (data.test[1] - data.train[1].mean()).abs().mean().item()
    assert [h["epoch"] for h in history] == [1, 2, 3, 4]
    assert after["all"] < 0.35 * always_mean and after["all"] < before          # learned on unseen cards too
    assert history[-1]["train"] < history[0]["train"]
    assert set(after) == {"all", "Flop", "Turn", "River"}


def test_fit_is_reproducible_and_saves(S, tmp_path):
    import torch

    data = S.Data(fake_pool(300, rule=easy))
    runs = []
    for _ in range(2):
        torch.manual_seed(5)                                        # the network's initial parameters are random too: seed before building it
        model = S.make("cards")
        runs.append(S.fit(model, data, epochs=1, batch=128, seed=5))
    assert runs[0][0]["test"] == runs[1][0]["test"] and runs[0][0]["train"] == runs[1][0]["train"]
    path = S.model_path("cards", tmp_path)
    S.save(model, "cards", runs[1], path)
    loaded, history = S.load(path)
    assert history == runs[1]
    hand = cards("Qs Jd"), cards("Qh 8c 3d 2s")
    assert S.guess(loaded, *hand) == pytest.approx(S.guess(model, *hand))
    with pytest.raises(FileNotFoundError):
        S.load(S.model_path("flat", tmp_path))


def test_truth_compares_against_precise_strength(S):
    import torch

    torch.manual_seed(2)
    r = S.truth(S.make("cards"), S.Data(fake_pool(40), held=0.5), n=6, samples=400, workers=1)
    assert r["n"] == 6 and r["samples"] == 400
    assert r["label"] > 0.2                # the "answers" in the fake pool are made up (all near 0), far from real strength
    assert 0.02 < r["net"] < 0.6           # an untrained network guesses around 50% everywhere


def test_cli(S, tmp_path):
    def run(*argv):
        out = io.StringIO()
        S.main([*argv, "--dir", str(tmp_path / "models"), "--pool", str(tmp_path / "pool.bin")], out=out)
        return out.getvalue()

    assert "No trained model yet" in run()
    with pytest.raises(SystemExit, match="No deal pool"):
        run("--train", "1")
    fake_pool(400, rule=easy).save(tmp_path / "pool.bin")
    text = run("--train", "2", "--model", "flat")
    assert "2,160 samples" in text and "plus 240 held out for the exam" in text and "Epoch  2" in text and "Saved to" in text
    assert (tmp_path / "models" / "nets" / "strength-flat.pt").exists()
    text = run()
    assert "flat (104 cells of 0/1)" in text and "92,929" in text and "Training curve" in text and "A few hands" in text
    text = run("--hand", "9h 8h", "7h 6h 2c", "--model", "flat")
    assert f"Computed hand strength {strength(cards('9h 8h'), cards('7h 6h 2c')) * 100:.1f}%" in text and "network (flat) guesses" in text
    with pytest.raises(FileNotFoundError):
        run("--hand", "9h 8h", "7h 6h 2c")                          # the cards model has not been trained
    with pytest.raises(SystemExit):
        run("--hand", "9h 8h", "9h 6h 2c", "--model", "flat")       # a repeated card
