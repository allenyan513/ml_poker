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
    assert regret_matching({"x": -2.0, "b": 4.0}) == {"x": 0.0, "b": 1.0}   # 负的遗憾当 0
    assert regret_matching({"x": -1.0, "b": 0.0}) == {"x": 0.5, "b": 0.5}   # 都不后悔就平均出


def test_starts_from_uniform_play():
    solver = CFR(game)
    assert solver.current() == uniform(game)
    assert solver.step() == pytest.approx(1 / 8)          # 第一轮就是两边乱打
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
    """没人教它，但学出来的形状和教科书最优解一样。"""
    alpha = trained["J:"]["b"]                              # 先手拿 J 诈唬的频率
    assert 0 <= alpha <= 1 / 3 + 0.02
    assert trained["K:"]["b"] == pytest.approx(3 * alpha, abs=0.03)       # 拿 K 下注是诈唬的 3 倍
    assert trained["Q:xb"]["c"] == pytest.approx(alpha + 1 / 3, abs=0.03)
    assert trained["Q:"]["b"] < 0.01                        # 中间的牌从不下注
    assert trained["J:x"]["b"] == pytest.approx(1 / 3, abs=0.02)          # 后手拿 J，1/3 的时候诈唬
    assert trained["Q:b"]["c"] == pytest.approx(1 / 3, abs=0.02)
    assert trained["K:b"]["c"] > 0.99 and trained["K:x"]["b"] > 0.99 and trained["K:xb"]["c"] > 0.99
    assert trained["J:b"]["f"] > 0.99 and trained["J:xb"]["f"] > 0.99      # 最小的牌不跟注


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
    assert "0.45833" in text and "2000" in text and "学到的策略存到了" in text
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
    assert "你对 CFR 训练 2000 轮学出来的策略" in out.getvalue()
    with pytest.raises(SystemExit):                       # 还没训练就想对打
        main(["kuhn", "--opponent", "cfr", "--strategy-file", str(tmp_path / "none.json")], out=io.StringIO())
