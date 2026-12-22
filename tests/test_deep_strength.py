"""第四阶段第 1 步：看牌猜牌力的网络。没装 PyTorch 时，需要它的测试自动跳过。"""

import io
import random
import subprocess
import sys
from array import array

import pytest

from holdem.abstraction import Pool, strength
from holdem.cards import cards


def test_the_rest_of_the_package_never_imports_torch():
    """游戏、规则机器人、表格 AI 不依赖 PyTorch：只有 holdem.deep 下面的模块可以用它。"""
    code = ("import sys, holdem.cli, holdem.agent, holdem.arena, holdem.blueprint, holdem.abstraction, holdem.toy.play;"
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def S():
    pytest.importorskip("torch")
    from holdem.deep import strength as module
    return module


def fake_pool(n: int, seed: int = 1, rule=None) -> Pool:
    """随便发 n 手牌。“牌力”不真算：默认每个位置填一个认得出的数，rule 给了就按它算。"""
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
    """容易学的假牌力：两张底牌点数越大越强。"""
    return round(10000 * ((hole[0] >> 2) + (hole[1] >> 2)) / 24)


def test_examples_layout(S):
    pool = fake_pool(5)
    x, y = S.examples(pool, 0, 5)
    assert x.shape == (30, 7) and y.shape == (30,)
    deal = list(pool.cards[9 * 3:9 * 4])                            # 第 3 手牌
    rows = {(street, seat): 10 * street + 5 * seat + 3 for street in range(3) for seat in (0, 1)}
    assert x[rows[0, 0]].tolist() == deal[0:2] + deal[4:7] + [52, 52]      # 小盲、翻牌：两张没发
    assert x[rows[1, 1]].tolist() == deal[2:4] + deal[4:8] + [52]          # 大盲、转牌
    assert x[rows[2, 0]].tolist() == deal[0:2] + deal[4:9]                 # 河牌：五张都在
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
    assert a == pytest.approx(S.guess(model, cards("As Kd"), cards("Ah 7c 2d")))          # 只算不学：同样的牌同样的数
    assert a == pytest.approx(S.guess(model, cards("Kd As"), cards("2d Ah 7c")), abs=1e-5)   # 同一组里的牌换个顺序不影响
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
    assert after["all"] < 0.35 * always_mean and after["all"] < before          # 在没见过的牌上也学会了
    assert history[-1]["train"] < history[0]["train"]
    assert set(after) == {"all", "翻牌", "转牌", "河牌"}


def test_fit_is_reproducible_and_saves(S, tmp_path):
    import torch

    data = S.Data(fake_pool(300, rule=easy))
    runs = []
    for _ in range(2):
        torch.manual_seed(5)                                        # 网络的初始参数也是随机的：种子要在造网络之前定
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
    assert r["label"] > 0.2                # 假牌池里的“答案”是乱填的（都接近 0），离真牌力很远
    assert 0.02 < r["net"] < 0.6           # 没训练过的网络猜的都在 50% 上下


def test_cli(S, tmp_path):
    def run(*argv):
        out = io.StringIO()
        S.main([*argv, "--dir", str(tmp_path / "models"), "--pool", str(tmp_path / "pool.bin")], out=out)
        return out.getvalue()

    assert "还没有训练过的模型" in run()
    with pytest.raises(SystemExit, match="没有牌池"):
        run("--train", "1")
    fake_pool(400, rule=easy).save(tmp_path / "pool.bin")
    text = run("--train", "2", "--model", "flat")
    assert "2,160 个例子" in text and "另留 240 个考试用" in text and "第  2 遍" in text and "存到" in text
    assert (tmp_path / "models" / "strength-flat.pt").exists()
    text = run()
    assert "flat（104 个 0/1）" in text and "92,929" in text and "训练曲线" in text and "几手牌" in text
    text = run("--hand", "9h 8h", "7h 6h 2c", "--model", "flat")
    assert f"算出来的牌力 {strength(cards('9h 8h'), cards('7h 6h 2c')) * 100:.1f}%" in text and "网络（flat）猜" in text
    with pytest.raises(FileNotFoundError):
        run("--hand", "9h 8h", "7h 6h 2c")                          # cards 模型没训练过
    with pytest.raises(SystemExit):
        run("--hand", "9h 8h", "9h 6h 2c", "--model", "flat")       # 重复的牌
