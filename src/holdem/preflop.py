"""The 169 classes of preflop starting hands, and the table of their equity all-in against each other.

There are 1326 ways to pick 2 cards out of 52, but preflop the suits themselves have no order; only "suited or not" matters,
so they merge into 169 classes with no loss: 13 pairs (AA), 78 suited (AKs), 78 offsuit (AKo).
This is the first "card abstraction" in hold'em, and it loses no information at all.

Equity table: class A against class B with all five board cards dealt, how often A wins on average (a split counts as half).
An exact answer means going through 1.71 million boards per matchup, too slow in pure Python, so it is Monte Carlo with the real hand evaluator:

    uv run python -m holdem.preflop --build     # rebuild data/preflop_equity.json (about 6 minutes on 10 cores)

The table is computed once and saved (it is in git); 100,000 simulations per cell, error about 0.15 percentage points.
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


CLASSES = _names()                       # 169 names: AA, AKs, AKo, AQs ... 22
INDEX = {name: i for i, name in enumerate(CLASSES)}


def hand_class(a: int, b: int) -> str:
    """Two concrete cards -> the class they belong to, e.g. (A♠, K♠) -> 'AKs'."""
    ra, rb = a >> 2, b >> 2
    if ra == rb:
        return RANKS[ra] * 2
    hi, lo = max(ra, rb), min(ra, rb)
    return RANKS[hi] + RANKS[lo] + ("s" if a & 3 == b & 3 else "o")


@lru_cache(maxsize=None)
def combos(name: str) -> tuple[tuple[int, int], ...]:
    """The concrete two-card hands in this class: 6 for a pair, 4 for suited, 12 for offsuit."""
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
    """All concrete matchups of class A against class B that share no card."""
    return [(x, y) for x in combos(a) for y in combos(b) if not set(x) & set(y)]


def simulate(a: str, b: str, samples: int, rng: random.Random) -> float:
    """Class A all-in against class B: A's equity. Every concrete matchup gets the same number of boards."""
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
    """Compute the whole table and save it as JSON. equity is the upper triangle (i < j) row by row, in units of 1/10000; deals is how many ways each pair comes up."""
    from multiprocessing import Pool

    with Pool(workers) as pool:
        rows = pool.map(_job, [(i, samples, seed) for i in range(169)], chunksize=1)
    deals = [[len(matchups(CLASSES[i], CLASSES[j])) for j in range(i, 169)] for i in range(169)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"samples": samples, "seed": seed, "classes": CLASSES,
                                "equity": rows, "deals": deals}, separators=(",", ":")), encoding="utf-8")


@lru_cache(maxsize=1)
def load(path: Path = TABLE) -> tuple[list[list[float]], list[list[int]]]:
    """Read the table. Returns (equity, deals), both 169×169:
    equity[i][j] = equity of class i against class j; deals[i][j] = number of concrete deals for that pair (1326×1225 in total)."""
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


# ---- Against several random hands: what the rule bots need before the flop ----

CROWD = Path(__file__).parent / "data" / "preflop_crowd.json"
MOST = 8                                 # at most eight opponents (a nine-player table)


def _crowd_job(args) -> list[int]:
    from .odds import equity
    i, samples, seed = args
    rng = random.Random(seed * 1000 + i)
    hands = combos(CLASSES[i])
    per = -(-samples // len(hands))
    return [round(sum(equity(list(h), [], n, per, rng) for h in hands) / len(hands) * 10000) for n in range(1, MOST + 1)]


def build_crowd(samples: int = 100_000, seed: int = 1, workers: int | None = None, path: Path = CROWD) -> None:
    """Equity of each of the 169 classes against 1 to 8 random hands, five board cards to come. Units of 1/10000."""
    from multiprocessing import Pool

    with Pool(workers) as pool:
        rows = pool.map(_crowd_job, [(i, samples, seed) for i in range(169)], chunksize=1)
    path.write_text(json.dumps({"samples": samples, "seed": seed, "classes": CLASSES, "equity": rows},
                               separators=(",", ":")), encoding="utf-8")


@lru_cache(maxsize=1)
def crowd(path: Path = CROWD) -> list[list[float]]:
    """crowd()[class index][opponents - 1] = equity of that class against that many random hands."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["classes"] == CLASSES
    return [[v / 10000 for v in row] for row in raw["equity"]]


def main(argv=None) -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(prog="preflop", description="Equity table for the 169 classes of preflop starting hands")
    parser.add_argument("--build", action="store_true", help="rebuild the whole table with Monte Carlo")
    parser.add_argument("--crowd", action="store_true", help="rebuild the table against 1 to 8 random hands (what the rule bots use)")
    parser.add_argument("--samples", type=int, default=100_000, help="simulations per pair (default 100,000)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("hands", nargs="*", help="two classes, e.g. AKs QQ: look up their equity against each other")
    args = parser.parse_args(argv)
    if args.crowd:
        started = time.time()
        build_crowd(args.samples, args.seed)
        print(f"Done in {time.time() - started:.0f} s: {CROWD}")
        return
    if args.build:
        started = time.time()
        build(args.samples, args.seed)
        print(f"Done in {time.time() - started:.0f} s: {TABLE}")
        return
    if len(args.hands) == 2:
        a, b = args.hands
        equity, deals = load()
        print(f"{a} vs {b}: {a} has {equity[INDEX[a]][INDEX[b]]:.1%} equity ({deals[INDEX[a]][INDEX[b]]} concrete matchups)")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
