"""翻前的 169 类起手牌，和它们两两全下到底的胜率表。

52 张里取 2 张有 1326 种，但翻前花色本身没有大小，只有“是不是同花”有意义，
所以可以无损地并成 169 类：13 种对子（AA）、78 种同花（AKs）、78 种不同花（AKo）。
这是德州里第一种“牌的抽象”，而且一点信息都不丢。

胜率表：A 类对 B 类、五张公共牌全发完，A 平均赢多少（平分算一半）。
精确算要枚举每种对局的 171 万种公共牌，纯 Python 太慢，所以用真的比牌器做蒙特卡洛：

    uv run python -m holdem.preflop --build     # 重新生成 data/preflop_equity.json（10 核约 6 分钟）

表是算一次存下来的（进 git）；每格模拟 10 万次，误差约 0.15 个百分点。
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

from .cards import RANKS, evaluate

TABLE = Path(__file__).with_name("data") / "preflop_equity.json"


def _names() -> list[str]:
    out = []
    for hi in range(12, -1, -1):
        for lo in range(hi, -1, -1):
            if hi == lo:
                out.append(RANKS[hi] * 2)
            else:
                out += [RANKS[hi] + RANKS[lo] + "s", RANKS[hi] + RANKS[lo] + "o"]
    return out


CLASSES = _names()                       # 169 个名字：AA、AKs、AKo、AQs……22
INDEX = {name: i for i, name in enumerate(CLASSES)}


def hand_class(a: int, b: int) -> str:
    """两张具体的牌 -> 它属于哪一类，比如 (A♠, K♠) -> 'AKs'。"""
    ra, rb = a >> 2, b >> 2
    if ra == rb:
        return RANKS[ra] * 2
    hi, lo = max(ra, rb), min(ra, rb)
    return RANKS[hi] + RANKS[lo] + ("s" if a & 3 == b & 3 else "o")


@lru_cache(maxsize=None)
def combos(name: str) -> tuple[tuple[int, int], ...]:
    """这一类包含哪些具体的两张牌：对子 6 种，同花 4 种，不同花 12 种。"""
    hi, lo = RANKS.index(name[0]), RANKS.index(name[1])
    out = []
    for s1 in range(4):
        for s2 in range(4):
            if hi == lo and s1 >= s2:
                continue
            if hi != lo and (s1 == s2) != name.endswith("s"):
                continue
            out.append((hi * 4 + s1, lo * 4 + s2))
    return tuple(out)


def matchups(a: str, b: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """A 类和 B 类同时出现时，所有不撞牌的具体对局。"""
    return [(x, y) for x in combos(a) for y in combos(b) if not set(x) & set(y)]


def simulate(a: str, b: str, samples: int, rng: random.Random) -> float:
    """A 类对 B 类全下到底，A 的胜率。每种具体对局发同样多次公共牌。"""
    games = matchups(a, b)
    per = -(-samples // len(games))
    won = 0.0
    for x, y in games:
        hx, hy = list(x), list(y)
        deck = [c for c in range(52) if c not in x and c not in y]
        for _ in range(per):
            board = rng.sample(deck, 5)
            mine, theirs = evaluate(hx + board), evaluate(hy + board)
            won += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
    return won / (per * len(games))


def _job(args) -> list[int]:
    i, samples, seed = args
    rng = random.Random(seed * 1000 + i)
    return [round(simulate(CLASSES[i], CLASSES[j], samples, rng) * 10000) for j in range(i + 1, 169)]


def build(samples: int = 100_000, seed: int = 1, workers: int | None = None, path: Path = TABLE) -> None:
    """把整张表算出来存成 JSON。equity 是上三角（i < j）按行排开的万分数；deals 是每对出现的次数。"""
    from multiprocessing import Pool

    with Pool(workers) as pool:
        rows = pool.map(_job, [(i, samples, seed) for i in range(169)], chunksize=1)
    deals = [[len(matchups(CLASSES[i], CLASSES[j])) for j in range(i, 169)] for i in range(169)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"samples": samples, "seed": seed, "classes": CLASSES,
                                "equity": rows, "deals": deals}, separators=(",", ":")), encoding="utf-8")


@lru_cache(maxsize=1)
def load(path: Path = TABLE) -> tuple[list[list[float]], list[list[int]]]:
    """读表。返回 (equity, deals)，都是 169×169：
    equity[i][j] = i 类对 j 类的胜率；deals[i][j] = 这一对有多少种具体发法（总数 1326×1225）。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["classes"] == CLASSES
    equity = [[0.5] * 169 for _ in range(169)]
    deals = [[0] * 169 for _ in range(169)]
    for i in range(169):
        for k, j in enumerate(range(i + 1, 169)):
            equity[i][j] = raw["equity"][i][k] / 10000
            equity[j][i] = 1 - equity[i][j]
        for k, j in enumerate(range(i, 169)):
            deals[i][j] = deals[j][i] = raw["deals"][i][k]
    return equity, deals


def main(argv=None) -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(prog="preflop", description="翻前 169 类起手牌的胜率表")
    parser.add_argument("--build", action="store_true", help="重新用蒙特卡洛生成整张表")
    parser.add_argument("--samples", type=int, default=100_000, help="每一对模拟多少次（默认 10 万）")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("hands", nargs="*", help="两类牌，比如 AKs QQ：查它们对打的胜率")
    args = parser.parse_args(argv)
    if args.build:
        started = time.time()
        build(args.samples, args.seed)
        print(f"生成完毕，用时 {time.time() - started:.0f} 秒：{TABLE}")
        return
    if len(args.hands) == 2:
        a, b = args.hands
        equity, deals = load()
        print(f"{a} 对 {b}：{a} 的胜率 {equity[INDEX[a]][INDEX[b]]:.1%}（{deals[INDEX[a]][INDEX[b]]} 种具体对局）")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
