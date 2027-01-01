"""Card abstraction: merge cards that "look different but play about the same" into one bucket, so that
there are few enough infosets to train.

Preflop needs no merging: the 1326 starting hands are only 169 classes anyway (preflop.py), with no loss at all.
After the flop, cards are bucketed by hand strength. Hand strength = your equity against an opponent holding
two random cards, with the missing board cards dealt at random (a tie counts as half).
Line up all possible cards from weakest to strongest and cut the line into k buckets of equal size: bucket 0
is the worst 1/k, bucket k-1 is the best 1/k. An infoset (decision point) no longer spells out the cards, only
the bucket: `b7:pc/xh` = on this street my cards are in bucket 7 and the action string is pc/xh.

Each street is bucketed afresh, and only the current street's bucket is kept (not the previous street's).

Three things:

- strength(hole, board): hand strength. On the river all 990 opponent hands are compared (exact); on the flop
  and turn it is estimated by sampling.
- Cut lines (data/strength_cuts.json, in git): the 999 permille points of hand strength on each street.
  With them, the bucket of any hand can be looked up directly.
- The deal pool, Pool (data/deal_pool.bin, not in git): a large batch of deals made in advance, with the
  hand strength of both players on all three streets already worked out. One hand strength takes 1-3 ms,
  several times slower than a training iteration, so it cannot be computed while training: spend a few
  minutes building the pool first, then draw from it during training.

Abstracted is the scaled-down hold'em with buckets plugged in, still the toy/base.py interface.

    uv run buckets                       # cut lines, what each bucket looks like, how far the infoset count drops
    uv run buckets --hand "As Kd" "Ah 7c 2d"    # hand strength and bucket of one hand
    uv run buckets --build 400000        # deal a new pool and set new cut lines (about 5 minutes on 10 cores)
    uv run buckets --try 30              # trial-train 30 seconds on a small betting scheme, see what each bucket learns
"""

from __future__ import annotations

import json
import random
from array import array
from bisect import bisect_right
from pathlib import Path

from .betting import Rules, Tree
from ..cards import cards as parse_cards
from ..cards import evaluate, pretty
from .game import HeadsUp, describe_rules
from ..preflop import CLASSES, INDEX, hand_class

SAMPLES = 500           # samples per flop / turn strength estimate (error about 0.5 / sqrt(samples) = 0.022)
STREETS = ("Flop", "Turn", "River")
CUTS_FILE = Path(__file__).parents[1] / "data" / "strength_cuts.json"
_DECK = list(range(52))


def strength(hole, board, samples: int = SAMPLES) -> float:
    """Equity against a random opponent. The same cards always give the same number (the cards set the sampling seed)."""
    hole, board = list(hole), list(board)
    seen = set(hole) | set(board)
    deck = [c for c in _DECK if c not in seen]
    score = 0  # 2 points per win, 1 per tie
    if len(board) == 5:  # river: compare against all 990 opponent hands
        mine = evaluate(hole + board)
        for i, a in enumerate(deck):
            for b in deck[i + 1:]:
                theirs = evaluate([a, b] + board)
                if theirs < mine:
                    score += 2
                elif theirs == mine:
                    score += 1
        return score / 1980
    key = 0
    for c in sorted(hole) + sorted(board):
        key = key * 53 + c + 1
    sample = random.Random(key).sample
    missing = 5 - len(board)
    for _ in range(samples):
        drawn = sample(deck, missing + 2)
        full = board + drawn[:missing]
        mine, theirs = evaluate(hole + full), evaluate(drawn[missing:] + full)
        if theirs < mine:
            score += 2
        elif theirs == mine:
            score += 1
    return score / (2 * samples)


def strengths(deal, samples: int = SAMPLES) -> list[int]:
    """Hand strength of both players on all three streets of one deal (9 cards), in units of 1/10000:
    the small blind's flop, turn, river, then the big blind's."""
    out = []
    for p in (0, 1):
        hole = deal[2 * p:2 * p + 2]
        for shown in (3, 4, 5):
            out.append(round(10000 * strength(hole, deal[4:4 + shown], samples)))
    return out


# ---- deal pool ----

def _chunk(args) -> tuple[bytes, bytes]:
    seed, count, samples = args
    rng = random.Random(seed)
    cards, values = bytearray(), array("H")
    for _ in range(count):
        deal = rng.sample(_DECK, 9)
        cards += bytes(deal)
        values.extend(strengths(deal, samples))
    return bytes(cards), values.tobytes()


class Pool:
    """Deals made in advance. cards is 9 bytes per deal, values is 6 hand strengths per deal (in 1/10000)."""

    def __init__(self, cards: bytes, values: array, samples: int, seed: int):
        self.cards, self.values, self.samples, self.seed = cards, values, samples, seed
        self.n = len(cards) // 9

    @classmethod
    def build(cls, n: int, samples: int = SAMPLES, seed: int = 1, workers: int | None = None, say=None) -> "Pool":
        import time
        jobs = [(seed * 1_000_003 + i, min(500, n - start), samples) for i, start in enumerate(range(0, n, 500))]
        cards, values = bytearray(), array("H")
        started = time.perf_counter()

        def take(done, part):
            cards.extend(part[0])
            values.frombytes(part[1])
            if say and (done % 100 == 0 or done == len(jobs)):
                say(f"  {len(cards) // 9:>9,} / {n:,} deals   {time.perf_counter() - started:5.0f} s")

        if workers == 1 or len(jobs) == 1:
            for i, job in enumerate(jobs, 1):
                take(i, _chunk(job))
        else:
            from multiprocessing import Pool as Processes
            with Processes(workers) as procs:
                for i, part in enumerate(procs.imap(_chunk, jobs), 1):
                    take(i, part)
        return cls(bytes(cards), values, samples, seed)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        head = json.dumps({"deals": self.n, "samples": self.samples, "seed": self.seed}).encode()
        with open(path, "wb") as f:
            f.write(head + b"\n" + self.cards + self.values.tobytes())

    @classmethod
    def load(cls, path: Path) -> "Pool":
        with open(path, "rb") as f:
            head = json.loads(f.readline())
            cards = f.read(9 * head["deals"])
            values = array("H")
            values.frombytes(f.read())
        if len(values) != 6 * head["deals"]:
            raise ValueError(f"Deal pool file is incomplete: {path}")
        return cls(cards, values, head["samples"], head["seed"])

    def cuts(self) -> dict:
        """The 999 permille points of hand strength per street: sort all strengths on that street, and exactly
        i/1000 of the hands lie to the left of point i."""
        streets = []
        for street in range(3):
            ordered = sorted(self.values[street::6]) + sorted(self.values[street + 3::6])
            ordered.sort()
            streets.append([ordered[len(ordered) * i // 1000] for i in range(1, 1000)])
        return {"deals": self.n, "samples": self.samples, "seed": self.seed, "streets": streets}

    def table(self, buckets: "Buckets") -> bytes:
        """The table used for training, 17 bytes per deal: 9 cards, both players' preflop classes, the small
        blind's buckets on three streets, the big blind's buckets on three streets."""
        out = bytearray()
        cards, values = self.cards, self.values
        bounds = buckets.bounds
        for i in range(self.n):
            deal = cards[9 * i:9 * i + 9]
            out += deal
            out.append(INDEX[hand_class(deal[0], deal[1])])
            out.append(INDEX[hand_class(deal[2], deal[3])])
            for j in range(6):
                out.append(bisect_right(bounds[j % 3], values[6 * i + j]))
        return bytes(out)


def default_pool_path() -> Path:
    root = Path(__file__).resolve().parents[3]  # repo root
    return (root if (root / "pyproject.toml").exists() else Path.cwd()) / "data" / "deal_pool.bin"


# ---- buckets ----

def load_cuts(path: Path = CUTS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Buckets:
    """Turn hand strength into a bucket. k buckets of equal size: cut lines sit at 1/k, 2/k, ... of the permille points."""

    def __init__(self, k: int = 10, cuts: dict | None = None):
        if not 1 <= k <= 250:
            raise ValueError("Number of buckets must be between 1 and 250")
        cuts = cuts or load_cuts()
        self.k = k
        self.samples = cuts["samples"]
        self.bounds = [[street[round(i * 1000 / k) - 1] for i in range(1, k)] for street in cuts["streets"]]

    def of(self, street: int, value: int) -> int:
        """street 1 flop, 2 turn, 3 river; value is the hand strength in units of 1/10000."""
        return bisect_right(self.bounds[street - 1], value)

    def bucket(self, hole, board) -> int:
        """Work out the bucket of a hand on the spot (buckets only exist after the flop). Used when playing."""
        return self.of(len(board) - 2, round(10000 * strength(hole, board, self.samples)))

    def span(self, street: int, b: int) -> tuple[float, float]:
        """The hand strength range of bucket b."""
        bounds = self.bounds[street - 1]
        return (bounds[b - 1] / 10000 if b else 0.0, bounds[b] / 10000 if b < self.k - 1 else 1.0)

    def pack(self, deal) -> bytes:
        """Turn a freshly dealt hand into one row of Pool.table (strengths computed on the spot, slow)."""
        values = strengths(deal, self.samples)
        row = [*deal, INDEX[hand_class(deal[0], deal[1])], INDEX[hand_class(deal[2], deal[3])]]
        return bytes(row + [self.of(j % 3 + 1, v) for j, v in enumerate(values)])


class Abstracted(HeadsUp):
    """Scaled-down heads-up hold'em + card abstraction. Infosets: preflop `AKs:actions`, after the flop `b<bucket>:actions`.

    The "cards" in the state are 17 bytes (see Pool.table): the buckets are already in there, training just looks
    them up. With a deal pool, deals are drawn from it; without one they are dealt and computed on the spot
    (a few ms per hand, only good for demos and play).
    """

    def __init__(self, rules: Rules = Rules(), k: int = 10, pool: Pool | None = None, cuts: dict | None = None):
        super().__init__(rules)
        self.buckets = Buckets(k, cuts)
        self.k = k
        self.title += f", {k} buckets per street after the flop"
        self._rows = pool.table(self.buckets) if pool else None
        self._n = pool.n if pool else 0
        self._pre = [name + ":" for name in CLASSES]
        self._post = [f"b{b}:" for b in range(k)]

    def draw(self, s, rng: random.Random):
        if self._rows is None:
            return self.buckets.pack(rng.sample(_DECK, 9))
        i = 17 * rng.randrange(self._n)
        return self._rows[i:i + 17]

    def infoset(self, s) -> str:
        deal, node = s
        if node.street == 0:
            return self._pre[deal[9 + node.player]] + node.history
        return self._post[deal[10 + 3 * node.player + node.street]] + node.history

    def infoset_count(self) -> int:
        """Total number of infosets: preflop each betting state × 169 classes, after the flop each × k buckets."""
        d = Tree(self.rules).count()["decisions"]
        return d[0] * 169 + sum(d[1:]) * self.k


# ---- for people to read ----

def _show(cs) -> str:
    return " ".join(pretty(c) for c in cs)


def show_summary(k: int, pool: Pool | None, say, cuts: dict | None = None) -> None:
    cuts = cuts or load_cuts()
    buckets = Buckets(k, cuts)
    say(f"After the flop each street has {k} buckets of equal size. Hand strength = equity against a random opponent.")
    say(f"Cut lines come from {cuts['deals']:,} random deals ({2 * cuts['deals']:,} hand strengths per street).")
    say()
    say(f"  {'Bucket':<8}" + "".join(f"{name + ' strength':>19}" for name in STREETS))
    for b in range(k):
        cells = []
        for street in (1, 2, 3):
            lo, hi = buckets.span(street, b)
            cells.append(f"{lo:>9.0%} - {hi:<4.0%}")
        say(f"  b{b:<7}" + "".join(f"{c:>19}" for c in cells))
    if pool:
        say()
        say("Two hands picked at random from each bucket (flop): hole cards on the left, board on the right")
        rng = random.Random(4)
        found: dict[int, list[str]] = {b: [] for b in range(k)}
        for _ in range(40 * k):
            i = rng.randrange(pool.n)
            b = buckets.of(1, pool.values[6 * i])
            if len(found[b]) < 2:
                deal = pool.cards[9 * i:9 * i + 9]
                found[b].append(f"{_show(deal[0:2])} | {_show(deal[4:7])}  {pool.values[6 * i] / 100:.0f}%")
        for b in range(k):
            say(f"  b{b:<7}" + "      ".join(f"{text:<28}" for text in found[b]))
    say()
    rules = Rules()
    d = Tree(rules).count()["decisions"]
    from .game import CARD_STATES, _big
    exact = sum(n * c for n, c in zip(d, CARD_STATES))
    say(f"Infosets (betting scheme {rules.sizes}/{rules.cap}):")
    say(f"  {'No merging':<26}{_big(exact)}")
    for kk in sorted({10, 20, 50, k}):
        mark = "   ← now" if kk == k else ""
        say(f"  {kk:>3} buckets per street    {_big(d[0] * 169 + sum(d[1:]) * kk)}{mark}")


def show_hand(hole_text: str, board_text: str, k: int, say, cuts: dict | None = None) -> None:
    hole, board = parse_cards(hole_text), parse_cards(board_text)
    if len(hole) != 2 or len(board) not in (3, 4, 5) or len(set(hole + board)) != len(hole + board):
        raise ValueError("Need 2 hole cards and 3-5 board cards, with no card repeated")
    buckets = Buckets(k, cuts)
    say(f"Hole cards {_show(hole)} (preflop class {hand_class(*hole)}), board {_show(board)}")
    for shown in range(3, len(board) + 1):
        value = strength(hole, board[:shown], buckets.samples)
        b = buckets.of(shown - 2, round(10000 * value))
        lo, hi = buckets.span(shown - 2, b)
        say(f"  {STREETS[shown - 3]:<5} {_show(board[:shown]):<16} strength {value:6.1%}   "
            f"bucket {b} (of {k}, range {lo:.0%}-{hi:.0%})")


def try_training(k: int, pool: Pool, seconds: float, seed: int, say, cuts: dict | None = None,
                 hands: int = 20000) -> dict:
    """Trial-train briefly on a tiny betting scheme: are the infosets filled in, do the buckets learn sensible strategies."""
    import time

    from ..toy.mccfr import MCCFR

    rules = Rules(sizes="p", cap=1)
    game = Abstracted(rules, k, pool, cuts)
    say(f"Trial training: {game.title}")
    say(f"{game.infoset_count():,} infosets in total. Training for {seconds:g} s...")
    solver = MCCFR(game, seed=seed)
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        solver.run(200)
    spent = time.perf_counter() - started
    learned = solver.average()
    say(f"  {solver.iterations:,} iterations ({solver.iterations / spent:,.0f} per second), "
        f"{len(learned):,} infosets reached ({len(learned) / game.infoset_count():.0%})")
    say()
    say("River, checked all the way, pot 2 bb. The learned strategy (one row per bucket):")
    say(f"  {'Bucket':<9}{'BB acts first: how often it bets':<34}{'SB facing a pot bet: how often it calls'}")
    bet, call = [], []
    for b in range(k):
        first = learned.get(f"b{b}:cx/xx/xx/", {})
        facing = learned.get(f"b{b}:cx/xx/xx/p", {})
        bet.append(1 - first.get("x", 1.0))
        call.append(1 - facing.get("f", 1.0))
        say(f"  b{b:<6}{bet[-1]:>10.0%}  {'█' * round(20 * bet[-1]):<22}{call[-1]:>10.0%}  {'█' * round(20 * call[-1])}")

    rng = random.Random(seed + 1)
    total = 0.0
    for i in range(hands):
        seat = i % 2  # take turns in the small blind and the big blind
        total += play_hand(game, (learned, None) if seat == 0 else (None, learned), rng)[seat]
    say()
    say(f"{hands:,} hands against a random opponent (taking turns in both seats): "
        f"wins {total / hands:+.2f} bb per hand on average.")
    return {"iterations": solver.iterations, "seen": len(learned), "total": game.infoset_count(),
            "bet": bet, "call": call, "edge": total / hands}


def play_hand(game: HeadsUp, by_seat, rng: random.Random, deal=None) -> tuple[float, float]:
    """Two strategies play one hand, one per seat. If a strategy is None, or has never seen an infoset,
    it picks at random among the available actions.

    The number for each action in a strategy is a weight; they need not add up to 1. deal sets which deal
    to play (one is drawn if not given).
    """
    s = game.next(game.root(), game.draw(game.root(), rng) if deal is None else deal)
    while not game.is_over(s):
        strategy = by_seat[s[1].player]
        probs = strategy.get(game.infoset(s)) if strategy else None
        if probs:
            a = rng.choices(list(probs), weights=list(probs.values()))[0]
        else:
            a = rng.choice(game.actions(s))
        s = game.next(s, a)
    return game.payoff(s)


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="buckets", description="Card abstraction: bucket by hand strength after the flop")
    parser.add_argument("-k", "--k", type=int, default=10, help="buckets per street after the flop (default 10)")
    parser.add_argument("--hand", nargs=2, metavar=("HOLE", "BOARD"),
                        help='hand strength and bucket of one hand, e.g. --hand "As Kd" "Ah 7c 2d"')
    parser.add_argument("--build", type=int, nargs="?", const=400_000, metavar="DEALS",
                        help="deal a new pool and set new cut lines (default 400,000 deals)")
    parser.add_argument("--try", dest="seconds", type=float, nargs="?", const=30.0, metavar="SECONDS",
                        help="trial-train on a small betting scheme (default 30 seconds)")
    parser.add_argument("--pool", type=Path, help="deal pool file (default data/deal_pool.bin)")
    parser.add_argument("--cuts", type=Path, default=CUTS_FILE, help="cut lines file (default: the one shipped in the package)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    path = args.pool or default_pool_path()
    try:
        if args.build:
            say(f"Dealing {args.build:,} deals and working out both players' hand strength on three streets for each:")
            pool = Pool.build(args.build, seed=args.seed, say=say)
            pool.save(path)
            with open(args.cuts, "w", encoding="utf-8") as f:
                json.dump(pool.cuts(), f, separators=(",", ":"))
            say(f"Deal pool saved to {path}, cut lines saved to {args.cuts}")
            return
        cuts = load_cuts(args.cuts)
        if args.hand:
            show_hand(args.hand[0], args.hand[1], args.k, say, cuts)
            return
        pool = Pool.load(path) if path.exists() else None
        if args.seconds is not None:
            if pool is None:
                parser.error(f"No deal pool ({path}). Run buckets --build first")
            try_training(args.k, pool, args.seconds, args.seed, say, cuts)
        else:
            show_summary(args.k, pool, say, cuts)
            if pool is None:
                say()
                say(f"(No deal pool at {path}, so no sample hands. Run buckets --build to create one.)")
    except ValueError as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
