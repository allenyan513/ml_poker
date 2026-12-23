"""第四阶段第 4 步：德州的决策点变成网络的输入；攒着问网络的抽样走法。没装 PyTorch 时自动跳过。"""

import io
import random

import pytest

from holdem.betting import Rules, Tree
from holdem.cards import card
from holdem.toy.kuhn import Kuhn


@pytest.fixture(scope="module")
def H():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from holdem.deep import hunl as module
    return module


def decisions(rules: Rules) -> list[str]:
    """下注树上所有需要做决定的动作串。"""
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
    assert game.infoset(s) == "AsKd:"                       # 小盲先行动；底牌大的在前
    s = game.next(s, "p")
    assert game.infoset(s) == "9c9h:p"                      # 大盲看不到小盲的牌
    s = game.next(game.next(s, "c"), "x")
    assert game.infoset(s) == "AsKd7h6h2c:pc/x"             # 翻牌翻开 3 张，转牌、河牌还看不到
    other = game.next(game.next(game.next(game.next(game.root(), deal[:2] + (card("Qh"), card("Qs")) + deal[4:]), "p"), "c"), "x")
    assert game.infoset(other) == game.infoset(s)           # 换掉对手的底牌，决策点不变


@pytest.mark.parametrize("sizes,cap", [("p", 1), ("p", 3), ("hp", 2), ("thp", 1)])
def test_every_betting_spot_gets_its_own_row(H, sizes, cap):
    """下注那一段不丢信息：动作串不同，编码就不同；每条街预留的位置够用。"""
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
    assert street == [0, 1, 0, 0] and seat == 1             # 翻牌，轮到大盲
    # 翻前各放 6；翻牌小盲下注 12：底池 24，大盲跟注要付 12，付完底池 36
    assert price == pytest.approx(12 / 36) and left == pytest.approx(194 / 200)
    assert 0 < pot < 1
    assert encoder.encode("AsKd:")[2:7].tolist() == [52] * 5
    assert encoder.encode("AsKd7h6h2c:pc/xp") is not row    # 每次给一行新的，可以放心改
    assert "底池" in "\n".join(encoder.describe("AsKd7h6h2c:pc/xp"))


def test_network_reads_cards_as_sets(H):
    import torch
    torch.manual_seed(1)
    encoder = H.StateEncoder(Rules(sizes="p", cap=3), width=32, dim=8)
    net = encoder.network(len(encoder.actions))
    row = lambda key: torch.from_numpy(encoder.encode(key))
    base = row("AsKd7h6h2c9s:pc/xpc/")
    x = torch.stack([base, base.clone(), base.clone(), base.clone(), row("AsKd7h6h2c:pc/xp")])
    x[1, [0, 1]] = x[1, [1, 0]]             # 两张底牌换个顺序
    x[2, [2, 4]] = x[2, [4, 2]]             # 翻牌的三张换个顺序
    x[3, [1, 5]] = x[3, [5, 1]]             # 把一张底牌和转牌对调：这是另一手牌
    with torch.no_grad():
        out = net(x)
    assert out.shape == (5, 5)
    assert torch.allclose(out[0], out[1], atol=1e-6) and torch.allclose(out[0], out[2], atol=1e-6)
    assert not torch.allclose(out[0], out[3]) and not torch.allclose(out[0], out[4])
    with torch.no_grad():                   # “没发”的牌不带任何信息
        assert net.cards(torch.full((1, 7), 52)).abs().sum() == 0


def test_sweep_samples_the_same_thing_as_walk(H):
    """攒着走和一个个走，存下来的遗憾样本应该是同一回事。用 Kuhn 查：第 1 轮两人都平均出。"""
    import numpy as np

    from holdem.deep.cfr import DeepCFR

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
            assert np.allclose((y * legal).sum(1), 0, atol=1e-5)   # 平均出时，各动作的遗憾加起来是 0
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
    from holdem.deep.cfr import DeepCFR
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
    assert sum(H.play(game, (player, None), rng, s[0])) == pytest.approx(0)     # 一个人赢的就是另一个人输的

    def folder(game, s):                    # 能弃就弃，不能弃就过牌
        return {"f": 1} if "f" in game.actions(s) else {"x": 1}

    def caller(game, s):                    # 从不弃牌、从不加注
        return {a: 1 for a in game.actions(s) if a in "xc"}

    # 坐小盲时每手白送半个大盲；坐大盲时两人一路过牌到摊牌，输赢各半。两遍平均：每手输 0.25 左右
    mean, error = H.duel(game, folder, caller, 300, random.Random(3))
    assert -0.35 < mean < -0.15 and error < 0.05
    same, _ = H.duel(game, caller, caller, 300, random.Random(3))
    assert same == pytest.approx(0)         # 两边打法一样、从不抽样：换位置后正好抵消


def test_deep_cfr_runs_on_holdem(H):
    """整条链路在最小的方案上跑得通：抽样、存样本、训练两种网络、拿去对打。强不强是第 5 步的事。"""
    from holdem.deep.cfr import DeepCFR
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
    from holdem.abstraction import Pool
    return Pool.build(200, samples=20, seed=3, workers=1)


def test_reader_is_trained_once_then_frozen(H, pool, tmp_path):
    """先教会看牌：练出来的前半截装进每一个新网络，训练时它不动，别的部分照常学。"""
    import torch

    from holdem.deep.cfr import DeepCFR
    reader = H.train_reader(pool, steps=30, dim=8, width=16, batch=64)
    assert 0 < reader["error"]["postflop"] < 0.5 and 0 < reader["error"]["preflop"] < 0.5
    H.save_reader(reader, tmp_path / "reader.pt")
    loaded = H.load_reader(tmp_path / "reader.pt")
    assert H.load_reader(tmp_path / "none.pt") is None
    assert loaded["dim"] == 8 and all(torch.equal(v, loaded["cards"][k]) for k, v in reader["cards"].items())

    rules = Rules(sizes="p", cap=1)
    encoder = H.StateEncoder(rules, reader=loaded)
    assert (encoder.hidden, encoder.dim) == (16, 8)             # 网络的大小跟着看牌部分走
    first, second = encoder.network(len(encoder.actions)), encoder.network(len(encoder.actions))
    assert torch.equal(first.cards.rank.weight, second.cards.rank.weight)          # 每个新网络的看牌部分都一样
    assert not torch.equal(first.both[0].weight, second.both[0].weight)            # 其余部分各自从头来
    assert 0 < H.trainable(first) < sum(p.numel() for p in first.parameters())

    solver = DeepCFR(H.raw_game(rules), encoder=encoder, traversals=200, steps=30, seed=1, batched=True)
    solver.run(2)
    net = solver.nets[0]
    assert torch.equal(net.cards.rank.weight, reader["cards"]["rank.weight"])      # 训练过后，看牌部分原样
    assert torch.equal(net.seen[0].weight, reader["seen"]["0.weight"])
    assert not torch.equal(net.both[0].weight, first.both[0].weight)


def test_try_training_plays_the_net_against_tables(H, pool):
    out = io.StringIO()
    result = H.try_training(Rules(sizes="p", cap=1), 2, lambda text="": print(text, file=out), traversals=200,
                            steps=30, deals=60, seed=1, pool=pool, width=32, dim=8)
    text = out.getvalue()
    assert "网络，看真牌，从头学看牌" in text and "同样抽样 400 次" in text and "对乱打" in text
    assert result["fit"] > 0 and result["walk"] > 0 and len(result["net"]) == len(result["table"]) >= 1


def test_cli(H, pool, tmp_path):
    from holdem.deep import cfr

    where = ["--dir", str(tmp_path / "models"), "--pool", str(tmp_path / "pool.bin")]
    out = io.StringIO()
    cfr.main(["holdem", *where], out=out)
    text = out.getvalue()
    assert "AsKd7h6h2c:pc/xp" in text and "A♠ K♦ 7♥ 6♥ 2♣ -- --" in text and "个参数" in text
    assert "还没有先练好的" in text

    with pytest.raises(SystemExit):                             # 没有牌池
        H.main(["--reader", "20", *where], out=io.StringIO())
    pool.save(tmp_path / "pool.bin")
    out = io.StringIO()
    H.main(["--reader", "20", *where], out=out)
    assert "存到了" in out.getvalue() and (tmp_path / "models" / "reader.pt").exists()
    out = io.StringIO()
    H.main(where, out=out)
    assert "先练好的" in out.getvalue() and "20 步" in out.getvalue()
    out = io.StringIO()
    H.main(["--try", "2", "--sizes", "p", "--cap", "1", "--traversals", "100", "--steps", "20", "--deals", "30", *where], out=out)
    assert "冻住不动" in out.getvalue() and "网络，看真牌" in out.getvalue()
    out = io.StringIO()
    H.main(["--try", "1", "--sizes", "p", "--cap", "1", "--traversals", "100", "--steps", "20", "--deals", "30",
            "--scratch", *where], out=out)
    assert "全部从头学" in out.getvalue()

    out = io.StringIO()
    H.main(["--sizes", "hp", "--spot", "Qh Qs", "", "c"], out=out)
    assert "QhQs:c" in out.getvalue() and "能做的是 x h p a" in out.getvalue()

    out = io.StringIO()
    H.main(["--sizes", "hp"], out=out)      # 别的方案：自己找一个翻牌上的决策点当例子
    assert "翻牌：" in out.getvalue()

    for bad in (["--spot", "Qh Qs", "Qh 2c 3d", "pc/x"],      # 牌重复
                ["--spot", "Qh Qs", "", "pc/x"],              # 到了翻牌却没给公共牌
                ["--spot", "Qh Qs", "", "h"],                 # 这个方案没有半池
                ["--spot", "Qh Qs", "", "pf"],                # 牌局已经结束
                ["--sizes", "z"], ["--try", "0"]):
        with pytest.raises(SystemExit):
            H.main(bad, out=io.StringIO())


def test_speed_report(H):
    out = io.StringIO()
    result = H.speed(Rules(sizes="p", cap=1), lambda text="": print(text, file=out), quick=True)
    text = out.getvalue()
    assert "一个个问" in text and "攒着问" in text and "训练网络" in text
    assert result["batched"] < result["single"]             # 攒着问一定更快
