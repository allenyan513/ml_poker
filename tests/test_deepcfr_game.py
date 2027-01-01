"""Phase 4, step 4: hold'em infosets become network input; the batched way of running traversals. Skipped automatically without PyTorch."""

import io
import random

import pytest

from holdem.blueprint.betting import Rules, Tree
from holdem.cards import card
from holdem.toy.kuhn import Kuhn


@pytest.fixture(scope="module")
def H():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from holdem.deepcfr import game as module
    return module


def decisions(rules: Rules) -> list[str]:
    """Every action string on the betting tree where a decision is needed."""
    tree, out, todo = Tree(rules), [], [Tree(rules).root]
    todo = [tree.root]
    while todo:
        node = todo.pop()
        if node.over:
            continue
        out.append(node.history)
        todo.extend(tree.expand(node).children.values())
    return out


def test_key_shows_only_what_the_player_sees(H):
    game = H.raw_game(Rules(sizes="p", cap=3))
    deal = tuple(card(c) for c in ("Kd", "As", "9h", "9c", "7h", "6h", "2c", "Ts", "3d"))
    s = game.next(game.root(), deal)
    assert game.infoset(s) == "AsKd:"                       # small blind acts first; higher hole card first
    s = game.next(s, "p")
    assert game.infoset(s) == "9c9h:p"                      # the big blind cannot see the small blind's cards
    s = game.next(game.next(s, "c"), "x")
    assert game.infoset(s) == "AsKd7h6h2c:pc/x"             # the flop shows 3 cards; turn and river are not visible yet
    other = game.next(game.next(game.next(game.next(game.root(), deal[:2] + (card("Qh"), card("Qs")) + deal[4:]), "p"), "c"), "x")
    assert game.infoset(other) == game.infoset(s)           # swap the opponent's hole cards: same infoset


@pytest.mark.parametrize("sizes,cap", [("p", 1), ("p", 3), ("hp", 2), ("thp", 1)])
def test_every_betting_spot_gets_its_own_row(H, sizes, cap):
    """The betting part loses nothing: different action strings give different encodings; the slots reserved per street are enough."""
    rules = Rules(sizes=sizes, cap=cap)
    encoder = H.StateEncoder(rules)
    histories = decisions(rules)
    assert len(histories) == sum(Tree(rules).count()["decisions"])
    rows = {encoder.bet_part(h).tobytes() for h in histories}
    assert len(rows) == len(histories)
    assert max(len(part) for h in histories for part in h.split("/")) <= encoder.per_street
    assert encoder.width == 7 + encoder.bets and encoder.actions == ("f", "x", "c", *sizes, "a")


def test_encoded_row_of_a_known_spot(H):
    encoder = H.StateEncoder(Rules(sizes="p", cap=3))
    row = encoder.encode("AsKd7h6h2c:pc/xp")
    assert row[:7].tolist() == [card("As"), card("Kd"), card("7h"), card("6h"), card("2c"), 52, 52]
    bets = row[7:]
    block, per = len(encoder.letters), encoder.per_street
    hot = {i for i, v in enumerate(bets[:-8]) if v}
    letters = encoder.letters
    assert hot == {letters["p"], block + letters["c"], per * block + letters["x"], (per + 1) * block + letters["p"]}
    street, seat, pot, price, left = bets[-8:-4].tolist(), bets[-4], bets[-3], bets[-2], bets[-1]
    assert street == [0, 1, 0, 0] and seat == 1             # flop, big blind to act
    # preflop each put in 6; on the flop the small blind bets 12: pot 24, the big blind pays 12 to call, pot 36 after
    assert price == pytest.approx(12 / 36) and left == pytest.approx(194 / 200)
    assert 0 < pot < 1
    assert encoder.encode("AsKd:")[2:7].tolist() == [52] * 5
    assert encoder.encode("AsKd7h6h2c:pc/xp") is not row    # a fresh row every time, safe to modify
    assert "pot" in "\n".join(encoder.describe("AsKd7h6h2c:pc/xp"))


def test_network_reads_cards_as_sets(H):
    import torch
    torch.manual_seed(1)
    encoder = H.StateEncoder(Rules(sizes="p", cap=3), width=32, dim=8)
    net = encoder.network(len(encoder.actions))
    row = lambda key: torch.from_numpy(encoder.encode(key))
    base = row("AsKd7h6h2c9s:pc/xpc/")
    x = torch.stack([base, base.clone(), base.clone(), base.clone(), row("AsKd7h6h2c:pc/xp")])
    x[1, [0, 1]] = x[1, [1, 0]]             # swap the two hole cards
    x[2, [2, 4]] = x[2, [4, 2]]             # reorder the three flop cards
    x[3, [1, 5]] = x[3, [5, 1]]             # swap a hole card with the turn: that is a different hand
    with torch.no_grad():
        out = net(x)
    assert out.shape == (5, 5)
    assert torch.allclose(out[0], out[1], atol=1e-6) and torch.allclose(out[0], out[2], atol=1e-6)
    assert not torch.allclose(out[0], out[3]) and not torch.allclose(out[0], out[4])
    with torch.no_grad():                   # a "not dealt" card carries no information
        assert net.cards(torch.full((1, 7), 52)).abs().sum() == 0


def test_sweep_samples_the_same_thing_as_walk(H):
    """Batched and one-at-a-time walks should store the same regret samples. Checked on Kuhn: in iteration 1 both play uniformly."""
    import numpy as np

    from holdem.deepcfr.cfr import DeepCFR

    def average_regret(batched: bool):
        solver = DeepCFR(Kuhn(), traversals=6000, steps=1, seed=5, batched=batched)
        for me in (0, 1):
            if batched:
                for _ in range(6):
                    solver._sweep(me, 1, 1000)
            else:
                for _ in range(6000):
                    solver._walk(solver.game.root(), me, 1)
        table = {}
        for memory in solver.regrets:
            x, y, legal = memory.x[:memory.size], memory.y[:memory.size], memory.legal[:memory.size]
            assert np.allclose((y * legal).sum(1), 0, atol=1e-5)   # under uniform play, the actions' regrets sum to 0
            for key in solver.encoder.keys:
                rows = (x == solver.encoder.encode(key)).all(1)
                if rows.any():
                    table[key] = y[rows].mean(0)
        return table, solver.played.seen, solver.nodes

    one, played_one, nodes_one = average_regret(False)
    many, played_many, nodes_many = average_regret(True)
    assert set(one) == set(many) and len(one) == 12
    assert max(np.abs(one[key] - many[key]).max() for key in one) < 0.12
    assert abs(played_one - played_many) < 0.05 * played_one and abs(nodes_one - nodes_many) < 0.05 * nodes_one


def test_batched_deep_cfr_still_learns_kuhn(H):
    from holdem.deepcfr.cfr import DeepCFR
    from holdem.toy.exploit import exploitability
    solver = DeepCFR(Kuhn(), traversals=60, steps=150, seed=1, batched=True)
    solver.run(40)
    assert exploitability(Kuhn(), solver.average()) < 0.06
    assert solver.clock[0] > 0 and solver.clock[1] > 0


def test_players_and_duel(H):
    rules = Rules(sizes="p", cap=1)
    game, encoder = H.raw_game(rules), H.StateEncoder(rules, width=16, dim=4)
    player = H.NetPlayer(encoder.network(len(encoder.actions)), encoder)
    rng = random.Random(2)
    s = game.next(game.root(), game.draw(game.root(), rng))
    probs = player(game, s)
    assert tuple(probs) == game.actions(s) and sum(probs.values()) == pytest.approx(1)
    assert sum(H.play(game, (player, None), rng, s[0])) == pytest.approx(0)     # what one wins the other loses

    def folder(game, s):                    # fold if possible, otherwise check
        return {"f": 1} if "f" in game.actions(s) else {"x": 1}

    def caller(game, s):                    # never folds, never raises
        return {a: 1 for a in game.actions(s) if a in "xc"}

    # in the small blind it gives away half a bb every hand; in the big blind both check to showdown and split evenly. Averaged over both passes: about 0.25 lost per hand
    mean, error = H.duel(game, folder, caller, 300, random.Random(3))
    assert -0.35 < mean < -0.15 and error < 0.05
    same, _ = H.duel(game, caller, caller, 300, random.Random(3))
    assert same == pytest.approx(0)         # same strategy on both sides, nothing sampled: swapping seats cancels exactly


def test_deep_cfr_runs_on_holdem(H):
    """The whole chain runs on the smallest scheme: sample, store samples, train both networks, play matches. How strong it is belongs to step 5."""
    from holdem.deepcfr.cfr import DeepCFR
    rules = Rules(sizes="p", cap=1)
    game, encoder = H.raw_game(rules), H.StateEncoder(rules, width=32, dim=8)
    solver = DeepCFR(game, encoder=encoder, traversals=300, steps=40, seed=1, batched=True)
    solver.run(2)
    for memory in (*solver.regrets, solver.played):
        x = memory.x[:memory.size]
        assert memory.size > 300
        assert x[:, :7].min() >= 0 and x[:, :7].max() <= 52 and (x[:, :2] < 52).all()
        assert (memory.legal[:memory.size].sum(1) >= 2).all()
    policy = solver.average_net(steps=60)
    mean, error = H.duel(game, H.NetPlayer(policy, encoder), None, 100, random.Random(1))
    assert abs(mean) < 100 and error > 0


@pytest.fixture(scope="module")
def pool():
    from holdem.blueprint.abstraction import Pool
    return Pool.build(200, samples=20, seed=3, workers=1)


def test_reader_is_trained_once_then_frozen(H, pool, tmp_path):
    """Teach card reading first: the trained front half goes into every new network, stays fixed in training, and the rest learns as usual."""
    import torch

    from holdem.deepcfr.cfr import DeepCFR
    reader = H.train_reader(pool, steps=30, dim=8, width=16, batch=64)
    assert 0 < reader["error"]["postflop"] < 0.5 and 0 < reader["error"]["preflop"] < 0.5
    H.save_reader(reader, tmp_path / "reader.pt")
    loaded = H.load_reader(tmp_path / "reader.pt")
    assert H.load_reader(tmp_path / "none.pt") is None
    assert loaded["dim"] == 8 and all(torch.equal(v, loaded["cards"][k]) for k, v in reader["cards"].items())

    rules = Rules(sizes="p", cap=1)
    encoder = H.StateEncoder(rules, reader=loaded)
    assert (encoder.hidden, encoder.dim) == (16, 8)             # the network's size follows the card reader
    first, second = encoder.network(len(encoder.actions)), encoder.network(len(encoder.actions))
    assert torch.equal(first.cards.rank.weight, second.cards.rank.weight)          # every new network has the same card reader
    assert not torch.equal(first.both[0].weight, second.both[0].weight)            # the rest starts from scratch each time
    assert 0 < H.trainable(first) < sum(p.numel() for p in first.parameters())

    solver = DeepCFR(H.raw_game(rules), encoder=encoder, traversals=200, steps=30, seed=1, batched=True)
    solver.run(2)
    net = solver.nets[0]
    assert torch.equal(net.cards.rank.weight, reader["cards"]["rank.weight"])      # after training, the card reader is unchanged
    assert torch.equal(net.seen[0].weight, reader["seen"]["0.weight"])
    assert not torch.equal(net.both[0].weight, first.both[0].weight)


def test_try_training_plays_the_net_against_tables(H, pool):
    out = io.StringIO()
    result = H.try_training(Rules(sizes="p", cap=1), 2, lambda text="": print(text, file=out), traversals=200,
                            steps=30, deals=60, seed=1, pool=pool, width=32, dim=8)
    text = out.getvalue()
    assert "Network, real cards, card reading from scratch" in text and "same 400 traversals" in text and "vs random" in text
    assert result["fit"] > 0 and result["walk"] > 0 and len(result["net"]) == len(result["table"]) >= 1


def test_cli(H, pool, tmp_path):
    from holdem.deepcfr import cfr

    where = ["--dir", str(tmp_path / "models"), "--pool", str(tmp_path / "pool.bin")]
    out = io.StringIO()
    cfr.main(["holdem", *where], out=out)
    text = out.getvalue()
    assert "AsKd7h6h2c:pc/xp" in text and "A♠ K♦ 7♥ 6♥ 2♣ -- --" in text and "parameters" in text
    assert "no pre-trained card reader yet" in text

    with pytest.raises(SystemExit):                             # no deal pool
        H.main(["--reader", "20", *where], out=io.StringIO())
    pool.save(tmp_path / "pool.bin")
    out = io.StringIO()
    H.main(["--reader", "20", *where], out=out)
    assert "saved to" in out.getvalue() and (tmp_path / "models" / "nets" / "reader.pt").exists()
    out = io.StringIO()
    H.main(where, out=out)
    assert "pre-trained" in out.getvalue() and "20 steps" in out.getvalue()
    out = io.StringIO()
    H.main(["--try", "2", "--sizes", "p", "--cap", "1", "--traversals", "100", "--steps", "20", "--deals", "30", *where], out=out)
    assert "frozen" in out.getvalue() and "Network, real cards" in out.getvalue()
    out = io.StringIO()
    H.main(["--try", "1", "--sizes", "p", "--cap", "1", "--traversals", "100", "--steps", "20", "--deals", "30",
            "--scratch", *where], out=out)
    assert "all learned from scratch" in out.getvalue()

    out = io.StringIO()
    H.main(["--sizes", "hp", "--spot", "Qh Qs", "", "c"], out=out)
    assert "QhQs:c" in out.getvalue() and "legal here: x h p a" in out.getvalue()

    out = io.StringIO()
    H.main(["--sizes", "hp"], out=out)      # another scheme: it finds an infoset on the flop itself as the example
    assert "Flop: " in out.getvalue()

    for bad in (["--spot", "Qh Qs", "Qh 2c 3d", "pc/x"],      # repeated card
                ["--spot", "Qh Qs", "", "pc/x"],              # on the flop but no board given
                ["--spot", "Qh Qs", "", "h"],                 # this scheme has no half pot
                ["--spot", "Qh Qs", "", "pf"],                # the hand is already over
                ["--sizes", "z"], ["--try", "0"]):
        with pytest.raises(SystemExit):
            H.main(bad, out=io.StringIO())


def test_speed_report(H):
    out = io.StringIO()
    result = H.speed(Rules(sizes="p", cap=1), lambda text="": print(text, file=out), quick=True)
    text = out.getvalue()
    assert "one at a time" in text and "batched" in text and "Training the network" in text
    assert result["batched"] < result["single"]             # batched asking is always faster
