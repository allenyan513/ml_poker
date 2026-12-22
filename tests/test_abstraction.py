"""牌的抽象：牌力算得对，分档人数相等，接上以后决策点只剩“档 + 动作串”，抽样 CFR 不改就能跑。"""

import io
import itertools
import json
import random

import pytest

from holdem.abstraction import (CUTS_FILE, Abstracted, Buckets, Pool, load_cuts, main, play_hand, strength,
                                strengths, try_training)
from holdem.betting import Rules, Tree
from holdem.cards import cards, evaluate
from holdem.hunl import HeadsUp
from holdem.odds import equity
from holdem.preflop import CLASSES, hand_class
from holdem.toy.mccfr import MCCFR

SAMPLES = 30  # 测试用的小牌池：抽样次数少一点，快


@pytest.fixture(scope="module")
def pool():
    return Pool.build(600, samples=SAMPLES, seed=3, workers=1)


@pytest.fixture(scope="module")
def cuts(pool):
    return pool.cuts()


def test_strength_on_the_river_is_exact():
    assert strength(cards("As Ks"), cards("Qs Js Ts 2d 3c")) == 1.0   # 皇家同花顺
    assert strength(cards("2c 7d"), cards("As Ks Qs Js Ts")) == 0.5   # 公共牌就是最大的牌：和谁都平分
    hole, board = cards("9h 8h"), cards("7h 6h 2c Ks Ad")
    rest = [c for c in range(52) if c not in hole + board]
    mine = evaluate(hole + board)
    score = sum((evaluate(list(o) + board) < mine) + 0.5 * (evaluate(list(o) + board) == mine)
                for o in itertools.combinations(rest, 2))
    assert strength(hole, board) == pytest.approx(score / 990)


def test_strength_before_the_river_is_a_stable_estimate():
    hole, board = cards("9h 8h"), cards("7h 6h 2c")
    value = strength(hole, board)
    assert value == strength(hole[::-1], board[::-1])                 # 牌的顺序不影响，同样的牌永远同一个数
    reference = equity(hole, board, 1, 20000, random.Random(1))       # 第一阶段的胜率函数，抽 2 万次
    assert strength(hole, board, 20000) == pytest.approx(reference, abs=0.015)
    assert value == pytest.approx(reference, abs=0.08)                # 抽 500 次：误差的标准差约 0.02
    assert strength(cards("Ah Ad"), cards("Kc 7d 2s")) > 0.85 > 0.3 > strength(cards("7h 2c"), cards("Kc Qd Js"))


def test_pool_is_reproducible_and_survives_a_round_trip(pool, tmp_path):
    again = Pool.build(600, samples=SAMPLES, seed=3, workers=2)       # 多进程算出来的也一样
    assert again.cards == pool.cards and again.values == pool.values
    assert Pool.build(600, samples=SAMPLES, seed=4, workers=1).cards != pool.cards
    pool.save(tmp_path / "pool.bin")
    loaded = Pool.load(tmp_path / "pool.bin")
    assert (loaded.n, loaded.samples, loaded.seed) == (600, SAMPLES, 3)
    assert loaded.cards == pool.cards and loaded.values == pool.values
    (tmp_path / "broken.bin").write_bytes((tmp_path / "pool.bin").read_bytes()[:-5])
    with pytest.raises(ValueError):
        Pool.load(tmp_path / "broken.bin")


def test_pool_holds_what_it_says(pool):
    for i in (0, 123, 599):
        deal = pool.cards[9 * i:9 * i + 9]
        assert len(set(deal)) == 9 and max(deal) < 52
        assert list(pool.values[6 * i:6 * i + 6]) == strengths(deal, SAMPLES)


def test_cuts_are_permille_points(cuts):
    assert len(cuts["streets"]) == 3
    for street in cuts["streets"]:
        assert len(street) == 999 and street == sorted(street) and 0 <= street[0] and street[-1] <= 10000


@pytest.mark.parametrize("k", [2, 5, 10])
def test_buckets_have_equal_population(pool, cuts, k):
    buckets = Buckets(k, cuts)
    rows = pool.table(buckets)
    assert len(rows) == 17 * pool.n
    for street in (1, 2, 3):
        count = [0] * k
        for i in range(pool.n):
            for p in (0, 1):
                count[rows[17 * i + 10 + 3 * p + street]] += 1
        assert sum(count) == 2 * pool.n
        assert max(count) - min(count) <= 0.5 * 2 * pool.n / k        # 人数大致相等（牌力相同的牌只能在同一档，所以有零头）


def test_bucket_follows_strength(cuts):
    buckets = Buckets(10, cuts)
    for street in (1, 2, 3):
        got = [buckets.of(street, v) for v in range(0, 10001, 50)]
        assert got == sorted(got) and got[0] == 0 and got[-1] == 9
        assert buckets.span(street, 0)[0] == 0.0 and buckets.span(street, 9)[1] == 1.0
        for b in range(9):
            assert buckets.span(street, b)[1] == buckets.span(street, b + 1)[0]
    with pytest.raises(ValueError):
        Buckets(0, cuts)


def test_table_row_layout(pool, cuts):
    buckets = Buckets(5, cuts)
    rows = pool.table(buckets)
    for i in (0, 77, 599):
        row = rows[17 * i:17 * i + 17]
        assert row[:9] == pool.cards[9 * i:9 * i + 9]
        assert CLASSES[row[9]] == hand_class(row[0], row[1]) and CLASSES[row[10]] == hand_class(row[2], row[3])
        assert list(row[11:]) == [buckets.of(j % 3 + 1, pool.values[6 * i + j]) for j in range(6)]
        assert buckets.pack(list(row[:9])) == row                      # 现算的和牌池里存的一样
        assert buckets.bucket(row[2:4], row[4:8]) == row[15]           # 大盲在转牌的档


def test_shipped_cuts_file():
    shipped = load_cuts()
    assert shipped["deals"] >= 100_000 and shipped["samples"] >= 300
    for street in shipped["streets"]:
        assert len(street) == 999 and street == sorted(street)
        assert 4000 < street[499] < 6000                               # 一半的牌胜率在 50% 上下
    buckets = Buckets()                                                # 默认 10 档，用自带的分档线
    assert buckets.bucket(cards("Ah Ad"), cards("Kc 7d 2s")) == 9
    assert buckets.bucket(cards("7h 2c"), cards("Kc Qd Js")) == 0
    assert buckets.bucket(cards("As Ks"), cards("Qs Js Ts 2d 3c")) == 9
    assert json.loads(CUTS_FILE.read_text())["streets"] == shipped["streets"]


def test_infoset_is_class_or_bucket_plus_history(pool, cuts):
    game = Abstracted(Rules(), 5, pool, cuts)
    rng = random.Random(1)
    for _ in range(50):
        s = game.next(game.root(), game.draw(game.root(), rng))
        deal = s[0]
        assert len(deal) == 17
        assert game.infoset(s) == hand_class(deal[0], deal[1]) + ":"
        s = game.next(game.next(s, "p"), "c")                          # 翻牌，大盲先行动
        assert game.infoset(s) == f"b{deal[14]}:pc/"
        s = game.next(s, "x")
        assert game.infoset(s) == f"b{deal[11]}:pc/x"
        s = game.next(s, "x")                                          # 转牌，又是大盲先行动
        assert game.infoset(s) == f"b{deal[15]}:pc/xx/"
        s = game.next(game.next(s, "p"), "c")                          # 河牌
        assert game.infoset(s) == f"b{deal[16]}:pc/xx/pc/"


def test_payoff_is_the_same_game(pool, cuts):
    """并的只是决策点里写什么，牌和输赢还是真的。"""
    game, exact = Abstracted(Rules(), 5, pool, cuts), HeadsUp(Rules())
    rng = random.Random(2)
    for _ in range(200):
        s = game.next(game.root(), game.draw(game.root(), rng))
        e = exact.next(exact.root(), tuple(s[0][:9]))
        while not game.is_over(s):
            assert game.actions(s) == exact.actions(e)
            a = rng.choice(game.actions(s))
            s, e = game.next(s, a), exact.next(e, a)
        assert game.payoff(s) == exact.payoff(e)


def test_draws_without_a_pool(cuts):
    game = Abstracted(Rules(), 5, cuts={**cuts, "samples": 20})
    row = game.draw(game.root(), random.Random(1))
    assert len(row) == 17 and len(set(row[:9])) == 9 and max(row[11:]) < 5
    assert row == game.buckets.pack(list(row[:9]))


def test_mccfr_fills_a_table_that_now_fits(pool, cuts):
    rules = Rules(sizes="p", cap=1)
    game = Abstracted(rules, 4, pool, cuts)
    assert game.infoset_count() == 8 * 169 + (24 + 72 + 216) * 4
    solver = MCCFR(game, seed=1)
    solver.run(4000)
    keys = set(solver.regret)
    tree = Tree(rules)
    for key in keys:                                                   # 每个决策点都是“类别或档 + 真实存在的下注局面”
        hand, history = key.split(":")
        node = tree.at(history)
        assert not node.over and (hand in CLASSES if node.street == 0 else hand in {"b0", "b1", "b2", "b3"})
    assert len(keys) <= game.infoset_count()
    assert sum(1 for key in keys if key.startswith("b")) > 0.95 * (24 + 72 + 216) * 4   # 翻牌后的决策点几乎都走到了


def test_a_short_training_already_beats_random_play(pool, cuts):
    lines = []
    result = try_training(5, pool, 1.5, 1, lambda text="": lines.append(text), cuts, hands=4000)
    assert result["seen"] <= result["total"] == 8 * 169 + 312 * 5
    assert result["edge"] > 0.5
    assert result["call"][4] > result["call"][0]                       # 面对下注，最好的一档比最差的一档更愿意跟
    assert any("b4" in line for line in lines)


def test_play_hand_with_no_strategy_is_random_and_zero_sum(pool, cuts):
    game = Abstracted(Rules(), 5, pool, cuts)
    rng = random.Random(3)
    for _ in range(100):
        a, b = play_hand(game, (None, {}), rng)
        assert a + b == 0 and abs(a) <= 100


def test_cli(pool, tmp_path):
    def run(*args):
        out = io.StringIO()
        main(list(args), out=out)
        return out.getvalue()

    pool_file, cuts_file = tmp_path / "pool.bin", tmp_path / "cuts.json"
    text = run("--build", "300", "--pool", str(pool_file), "--cuts", str(cuts_file), "--seed", "5")
    assert "300 / 300" in text and Pool.load(pool_file).n == 300 and len(load_cuts(cuts_file)["streets"]) == 3
    text = run("--pool", str(pool_file))
    assert "b9" in text and "37.9 万" in text and "1636.9 万亿" in text and "每档里随便挑两手牌" in text
    assert "185.7 万" in run("-k", "50", "--pool", str(tmp_path / "none.bin"))
    text = run("--hand", "As Kd", "Ah 7c 2d 9s 3c")
    assert "AKo" in text and text.count("牌力") == 3 and "河牌" in text
    for bad in (["--hand", "As Kd", "As 7c 2d"], ["--hand", "As", "Ah 7c 2d"], ["-k", "0"],
                ["--try", "1", "--pool", str(tmp_path / "none.bin")]):
        with pytest.raises(SystemExit):
            run(*bad)
