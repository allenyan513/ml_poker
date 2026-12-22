"""第四阶段第 2 步：Deep CFR 的最小版。没装 PyTorch 时自动跳过。"""

import io
import json
import random

import pytest

from holdem.toy.base import infosets, uniform
from holdem.toy.cfr import regret_matching
from holdem.toy.exploit import exploitability
from holdem.toy.kuhn import Kuhn
from holdem.toy.leduc import Leduc
from holdem.toy.play import main as toy_main


@pytest.fixture(scope="module")
def D():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from holdem.deep import cfr as module
    return module


def test_encoder_gives_every_infoset_its_own_row(D):
    for game in (Kuhn(), Leduc()):
        encoder = D.KeyEncoder(game)
        rows = {encoder.encode(key).tobytes() for key in infosets(game)}
        assert len(rows) == len(infosets(game))
    kuhn = D.KeyEncoder(Kuhn())
    assert kuhn.actions == ("b", "c", "f", "x")
    assert kuhn.width == 3 + 3                      # 3 种牌；动作串第 1 位 x/b，第 2 位 b
    assert kuhn.encode("K:xb").sum() == 3           # 一张牌 + 两个动作


def test_encoder_shares_inputs_between_similar_infosets(D):
    encoder = D.KeyEncoder(Leduc())
    same_cards = encoder.encode("KQ:brc/") * encoder.encode("KQ:xx/b")
    assert same_cards.sum() == 2                    # 牌相同：两格重合，动作不重合
    same_start = encoder.encode("K:b") * encoder.encode("J:br")
    assert same_start.sum() == 1                    # 第一个动作相同
    assert (encoder.encode("K:") * encoder.encode("J:")).sum() == 0


def test_memory_keeps_a_fair_sample(D):
    memory = D.Memory(200, width=2, actions=3, rng=random.Random(1))
    for t in range(1, 5001):
        memory.add([t, 0], [t % 3], [1.0], t)
    assert memory.size == 200 and memory.seen == 5000
    kept = memory.t[:200]
    assert 2000 < kept.mean() < 3000                # 早的晚的都留着，不是只剩最后 200 个
    assert kept.min() < 500 and kept.max() > 4500
    assert (memory.legal.sum(1) == 1).all()         # 被顶掉的格子清干净了：每个例子只有一个能做的动作
    assert (memory.x[:, 0] == memory.t).all()
    assert all(memory.legal[i, int(memory.t[i]) % 3] == 1 for i in range(200))


def test_match_is_regret_matching(D):
    for regret in ([3.0, 1.0, -2.0], [0.5, 0.0], [2.0, 2.0, 2.0]):
        assert D.match(regret) == list(regret_matching(dict(enumerate(regret))).values())
    # 都不后悔时：表格版平均出，这里选最不后悔的那个
    assert D.match([-0.3, -0.1, -2.0]) == [0.0, 1.0, 0.0]


def test_fit_learns_the_round_weighted_average(D):
    """同一个决策点，第 1 轮的例子说 [1, 0]，第 3 轮的说 [0, 1]：网络应该学到按轮数加权的平均 [1/4, 3/4]。"""
    import torch
    memory = D.Memory(100, width=2, actions=3, rng=random.Random(1))
    for _ in range(40):
        memory.add([1, 0], [0, 1], [1.0, 0.0], 1)
        memory.add([1, 0], [0, 1], [0.0, 1.0], 3)
    torch.manual_seed(1)
    generator = torch.Generator().manual_seed(1)
    net = D.fit(D.network(2, 3, 16), memory, steps=400, batch=64, lr=1e-2, generator=generator)
    out = net(torch.tensor([1.0, 0.0])).tolist()
    assert out[:2] == pytest.approx([0.25, 0.75], abs=0.03)
    policy = D.fit(D.network(2, 3, 16), memory, steps=400, batch=64, lr=1e-2, generator=generator, strategy=True)
    logits = policy(torch.tensor([1.0, 0.0]))
    probs = torch.softmax(logits[:2], dim=0).tolist()   # 第 3 个动作不能做，不算
    assert probs == pytest.approx([0.25, 0.75], abs=0.03)


def test_samples_only_hold_what_the_player_sees(D):
    game = Kuhn()
    solver = D.DeepCFR(game, traversals=50, steps=20, seed=1)
    solver.step()
    sets = infosets(game)
    rows = {solver.encoder.encode(key).tobytes(): sets[key][0] for key in sets}
    for me in (0, 1):
        memory = solver.regrets[me]
        assert memory.size > 0
        assert {rows[memory.x[i].tobytes()] for i in range(memory.size)} == {me}   # 遗憾样本只来自自己的决策点
    assert solver.played.size > 0
    assert (solver.played.y[:solver.played.size].sum(1) == pytest.approx(1.0))     # 打法样本：概率加起来是 1
    assert solver.iterations == 1 and solver.nodes > 0


def test_deep_cfr_learns_kuhn(D):
    game = Kuhn()
    solver = D.DeepCFR(game, traversals=60, steps=150, seed=1)
    solver.run(40)
    learned = solver.average()
    assert set(learned) == set(infosets(game))
    assert all(sum(probs.values()) == pytest.approx(1.0) for probs in learned.values())
    assert exploitability(game, learned) < 0.06 < exploitability(game, uniform(game))   # 乱打是 0.458
    assert learned["K:b"]["c"] > 0.9 and learned["J:b"]["f"] > 0.9     # 拿 K 被下注一定跟，拿 J 一定弃
    assert learned["Q:"]["b"] < 0.2                                    # 中间的牌不主动下注


def test_deep_cfr_improves_on_leduc(D):
    game = Leduc()
    solver = D.DeepCFR(game, traversals=100, steps=150, seed=1)
    solver.run(12)
    assert exploitability(game, solver.average()) < 1.2                # 乱打是 2.37


def test_same_seed_same_result(D):
    def run():
        solver = D.DeepCFR(Kuhn(), traversals=20, steps=20, seed=7)
        solver.run(3)
        return solver.average(steps=50)
    assert run() == run()


def test_cli_train_show_and_play(D, tmp_path):
    path = tmp_path / "kuhn-deep.json"
    out = io.StringIO()
    D.main(["kuhn", "--train", "12", "--traversals", "30", "--seed", "1", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "用 Deep CFR 训练 Kuhn 扑克" in text and "表格版抽样 CFR 同样走 360 次" in text
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["algo"] == "deep" and saved["iterations"] == 12 and [row[0] for row in saved["history"]] == [10, 12]
    assert set(saved["strategy"]) == set(infosets(Kuhn()))

    out = io.StringIO()
    D.main(["kuhn", "--strategy-file", str(path)], out=out)
    text = out.getvalue()
    assert "网络版 Deep CFR" in text and "教科书最优解" in text and "训练过程" in text

    # 原来的小游戏命令行也能看它、和它打
    out = io.StringIO()
    toy_main(["kuhn", "--show", "--algo", "deep", "--strategy-file", str(path)], out=out)
    assert "Deep CFR 训练 12 轮学到的策略" in out.getvalue()
    out = io.StringIO()
    answers = iter(["x", "q"])
    toy_main(["kuhn", "--opponent", "cfr", "--algo", "deep", "--strategy-file", str(path), "--seed", "1"],
             input_fn=lambda prompt: next(answers, "q"), out=out)
    assert "Deep CFR 训练 12 轮学出来的策略" in out.getvalue()


def test_toy_cli_does_not_train_deep():
    with pytest.raises(SystemExit):
        toy_main(["kuhn", "--train", "10", "--algo", "deep"], out=io.StringIO())


def test_cli_needs_a_trained_strategy(D, tmp_path):
    with pytest.raises(SystemExit):
        D.main(["leduc", "--strategy-file", str(tmp_path / "none.json")], out=io.StringIO())
