"""Phase 4, step 3: push/fold, the network reads the two real cards. Skipped automatically without PyTorch."""

import io
import json
import random

import pytest

from holdem.cards import card
from holdem.preflop import CLASSES
from holdem.toy.base import CHANCE, uniform
from holdem.toy.exploit import exploitability
from holdem.toy.mccfr import MCCFR
from holdem.toy.play import main as toy_main
from holdem.toy.pushfold import PushFold


@pytest.fixture(scope="module")
def P():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from holdem.deepcfr import pushfold as module
    return module


def test_1326_hands_in_169_classes(P):
    assert len(P.COMBOS) == len(set(P.NAMES)) == 1326
    assert all(a > b for a, b in P.COMBOS)
    count = {name: 0 for name in CLASSES}
    for kind in P.KIND:
        count[CLASSES[kind]] += 1
    assert count["AA"] == 6 and count["AKs"] == 4 and count["72o"] == 12
    assert sorted(set(count.values())) == [4, 6, 12]


def test_raw_game_plays_like_the_class_game(P):
    raw, classes = P.RawPushFold(10), PushFold(10)
    rng = random.Random(3)
    with pytest.raises(NotImplementedError):
        raw.chance(raw.root())
    assert raw.player(raw.root()) == CHANCE
    for _ in range(200):
        s = raw.next(raw.root(), raw.draw(raw.root(), rng))
        small, big = s[0], s[1]
        assert len({*small, *big}) == 4 and small[0] > small[1] and big[0] > big[1]
        assert raw.player(s) == 0 and raw.actions(s) == ("f", "p")
        assert raw.infoset(s) == P.NAMES[P.COMBOS.index(small)] + ":"
        pushed = raw.next(s, "p")
        assert raw.player(pushed) == 1 and raw.actions(pushed) == ("f", "c")
        assert raw.infoset(pushed) == P.NAMES[P.COMBOS.index(big)] + ":p"
        i, j = P.KIND[P.COMBOS.index(small)], P.KIND[P.COMBOS.index(big)]
        for h in ("f", "pf", "pc"):
            end = (small, big, h)
            assert raw.is_over(end) and raw.payoff(end) == classes.payoff((i, j, h))


def test_infoset_hides_the_other_hand(P):
    raw = P.RawPushFold(10)
    mine = (card("As"), card("Kd"))
    a, b = (mine, (card("7c"), card("2d")), ""), (mine, (card("Qh"), card("Qs")), "")
    assert raw.infoset(a) == raw.infoset(b) == "AsKd:"
    theirs = (card("9h"), card("8h"))
    assert raw.infoset((a[1], theirs, "p")) == raw.infoset((b[1], theirs, "p")) == "9h8h:p"


@pytest.mark.parametrize("stack", [5, 10])
def test_yardstick_agrees_with_the_class_game(P, stack):
    """When the strategy ignores suits, the real-card yardstick and Phase 3's exploitability are the same number."""
    game = PushFold(stack)
    yard = P.Yardstick(game)
    solver = MCCFR(game, seed=1)
    solver.run(20_000)
    examples = {name: strategy for name, (_, strategy) in game.examples().items()}
    examples["mccfr"] = {**uniform(game), **solver.average()}
    for name, strategy in examples.items():
        assert yard.exploitability(*P.expand(strategy)) == pytest.approx(exploitability(game, strategy), abs=1e-9), name


def test_yardstick_is_never_negative_and_punishes_suit_tricks(P):
    import numpy as np
    game = PushFold(10)
    yard = P.Yardstick(game)
    rng = np.random.default_rng(1)
    for _ in range(5):
        assert yard.exploitability(rng.random(1326), rng.random(1326)) > 0
    solver = MCCFR(game, seed=1)
    solver.run(100_000)
    push, call = P.expand({**uniform(game), **solver.average()})
    good = yard.exploitability(push, call)
    spades = np.array([a & 3 == 0 or b & 3 == 0 for a, b in P.COMBOS])   # play nonsense whenever holding a spade: always fold
    assert yard.exploitability(np.where(spades, 0.0, push), call) > good + 0.05


def test_class_view_of_a_raw_strategy(P):
    import numpy as np
    game = PushFold(10)
    solver = MCCFR(game, seed=2)
    solver.run(5_000)
    strategy = {**uniform(game), **solver.average()}
    push, call = P.expand(strategy)
    back = P.by_class(push, call)
    assert all(back[key][a] == pytest.approx(strategy[key][a]) for key in strategy for a in strategy[key])
    assert max(P.spread(push)) == 0 and len(P.spread(call)) == 169
    lopsided = push.copy()
    aces = [i for i, k in enumerate(P.KIND) if CLASSES[k] == "AA"]
    lopsided[aces[0]] = 0.0
    assert P.spread(lopsided)[CLASSES.index("AA")] == pytest.approx(push[aces[1]])
    assert P.by_class(lopsided, call)["AA:"]["p"] == pytest.approx(push[aces[1]] * 5 / 6)
    # infosets never reached count as fifty-fifty
    some = {"AsKd:": {"f": 0.2, "p": 0.8}}
    push, call = P.vectors(some)
    assert push[P.NAMES.index("AsKd")] == 0.8 and np.count_nonzero(push == 0.5) == 1325 and (call == 0.5).all()
    assert set(P.SPOTS) == {name + suffix for name in P.NAMES for suffix in (":", ":p")}


@pytest.mark.parametrize("model", ["cards", "flat"])
def test_encoder_and_networks(P, model):
    import torch
    encoder = P.CardEncoder(model)
    assert encoder.actions == ("c", "f", "p") and encoder.width == 3
    assert encoder.encode("AsKd:p").tolist() == [card("As"), card("Kd"), 1.0]
    assert encoder.encode("7c2d:").tolist() == [card("7c"), card("2d"), 0.0]
    torch.manual_seed(1)
    net = encoder.network(3, 32)
    x = torch.tensor([[card("As"), card("Kd"), 1.0], [card("Kd"), card("As"), 1.0], [card("As"), card("Kd"), 0.0],
                      [card("Ah"), card("Kd"), 1.0]])
    out = net(x)
    assert out.shape == (4, 3)
    assert torch.allclose(out[0], out[1])           # which card comes first does not matter
    assert not torch.allclose(out[0], out[2])       # different seat, different output
    assert not torch.allclose(out[0], out[3])       # nobody told it suits are interchangeable: at first A♠ and A♥ are different things
    with pytest.raises(ValueError):
        P.CardEncoder("nope")


def test_deep_cfr_learns_from_raw_cards(P):
    """The same DeepCFR, unchanged: it trains even though the deals cannot be listed, learns far better than random play, pushes big hands and does not call with junk."""
    from holdem.deepcfr.cfr import DeepCFR
    game = P.RawPushFold(10)
    yard = P.Yardstick(game)
    solver = DeepCFR(game, encoder=P.CardEncoder("cards"), traversals=1500, steps=150, seed=1)
    solver.run(6)
    push, call = P.vectors(solver.ask(solver.average_net(steps=600), P.SPOTS))
    assert yard.exploitability(push, call) < 0.15       # random play is 0.499
    learned = P.by_class(push, call)
    assert learned["AA:"]["p"] > 0.95 and learned["AA:p"]["c"] > 0.95
    assert learned["72o:p"]["c"] < 0.1 and learned["32o:p"]["c"] < 0.1
    assert sum(P.spread(push)) / 169 < 0.25             # hands of one class differing in suits already play alike


def test_cli_train_then_show(P, tmp_path):
    from holdem.deepcfr import cfr
    path = tmp_path / "pushfold10-deep.json"
    out = io.StringIO()
    cfr.main(["pushfold", "--train", "3", "--traversals", "300", "--steps", "30", "--seed", "1",
              "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "the network reads the two cards directly (cards)" in text and "Real cards, 2652 cells" in text
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["algo"] == "deep" and saved["model"] == "cards" and saved["stack"] == 10
    assert [row[2] for row in saved["history"]] == [300, 900] == [row[0] for row in saved["references"]]
    assert len(saved["raw"]["push"]) == len(saved["raw"]["call"]) == 1326
    assert set(saved["strategy"]) == {name + suffix for name in CLASSES for suffix in (":", ":p")}

    out = io.StringIO()
    cfr.main(["pushfold", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "suits don't matter" in text and "Small blind all-in" in text and "Published answer" in text and "Training history" in text

    # what is saved is the 169-class table, so the original toy command line can show it too
    out = io.StringIO()
    toy_main(["pushfold", "--show", "--algo", "deep", "--strategy-file", str(path)], out=out)
    assert "Strategy learned by Deep CFR in 3 iterations" in out.getvalue()


def test_cli_needs_a_trained_strategy(P, tmp_path):
    with pytest.raises(SystemExit):
        P.main(["--strategy-file", str(tmp_path / "none.json")], out=io.StringIO())
    with pytest.raises(SystemExit):
        P.main(["--train", "--stack", "1"], out=io.StringIO())
