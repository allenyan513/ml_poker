"""Ring arena: several bots share one table (six seats by default) on the real Phase 1 engine, to see who wins there.

The heads-up arena (arena.py) says who beats whom one on one. A full table is a different game: pots have several
players, position matters more, and a style that loses heads-up can do well when others pay it off. This is the
yardstick for that.

Card luck is pushed down the same way as heads-up, with duplicate deals: the cards of a deal stay with the seats, and
the deal is played once per seat with the players moved one seat round each time. So every player holds every hand of
that deal, in that position, exactly once; what is left is mostly the difference in play. All stacks start again at
100 bb every hand.

Two ways to fill the table:

    uv run ring                                  # random tables: each deal seats six different players from the pool
    uv run ring --pool clone:pro,clone:maniac,t,l,c,clone:rock,clone:station
    uv run ring --table clone:maniac,clone:pro*5 # one fixed table: a maniac among five solid pros
    uv run ring --seats 3 --deals 2000           # smaller table, fewer deals

Results are in bb/100 with the standard error after ±. With random tables a player's number is its average over the
tables it happened to sit at, so it depends on the pool: it says how the players rank among each other, not how good
any of them is in absolute terms.
"""

from __future__ import annotations

import math
import random

from .arena import BB, SB, STACK, make_bot
from .arena import label as arena_label
from .game import Game

POOL = ("clone:pro", "clone:rock", "clone:gambler", "clone:maniac", "clone:station", "t", "l", "c")  # the web cast
HEADS_UP_ONLY = ("bp", "net")   # trained for two players: at a bigger table they would only ever fall back
RULE_BOTS = {"t": "Tight bot", "l": "Loose bot", "c": "Passive bot"}   # the web names: "Calling station" is also a clone


def label(spec: str) -> str:
    return RULE_BOTS.get(spec) or arena_label(spec)


def play(bots, holes, board, button: int = 0) -> tuple[int, ...]:
    """Play one hand: bots[seat], holes[seat]; returns how many chips each seat won."""
    n = len(bots)
    game = Game([str(i) for i in range(n)], stack=STACK, sb=SB, bb=BB, button=button)
    game.start_hand(holes={i: list(holes[i]) for i in range(n)}, board=list(board))
    while not game.hand_over:
        seat = game.to_act
        game.apply(bots[seat].act(game.view(seat)))
    return game.result.deltas


def deal(bots, rng) -> list[float]:
    """One duplicate deal: the same cards played len(bots) times, the players moving one seat round each time.
    Returns each player's mean win per hand, in big blinds (they add up to zero)."""
    n = len(bots)
    cards = rng.sample(range(52), 2 * n + 5)
    holes, board = [cards[2 * i:2 * i + 2] for i in range(n)], cards[2 * n:]
    won = [0] * n
    for turn in range(n):
        seated = [bots[(seat - turn) % n] for seat in range(n)]     # player i sits in seat (i + turn) % n
        deltas = play(seated, holes, board)
        for seat in range(n):
            won[(seat - turn) % n] += deltas[seat]
    return [w / n / BB for w in won]


def _chunk(args) -> dict[str, list[float]]:
    pool, table, seats, seed, deals = args
    rng = random.Random(seed)
    if table:                                         # a fixed table: one bot object per seat, also for repeated players
        fixed = [make_bot(spec, rng.random()) for spec in table]
    else:
        made = {spec: make_bot(spec, rng.random()) for spec in pool}
    results: dict[str, list[float]] = {}
    for _ in range(deals):
        specs = list(table) if table else rng.sample(pool, seats)
        bots = fixed if table else [made[spec] for spec in specs]
        order = list(range(len(specs)))
        rng.shuffle(order)                            # who sits next to whom changes from deal to deal
        won = deal([bots[i] for i in order], rng)
        sums: dict[str, list[float]] = {}
        for i, w in zip(order, won):
            sums.setdefault(specs[i], []).append(w)
        for spec, ws in sums.items():                 # several seats of the same player count as one number per deal
            results.setdefault(spec, []).append(sum(ws) / len(ws))
    return results


def session(pool=POOL, table=None, seats: int = 6, deals: int = 2000, seed: int = 1, workers: int | None = None) -> dict:
    """Play `deals` duplicate deals (each one played once per seat). With `table` every deal seats exactly those
    players; otherwise each deal seats `seats` different players drawn from `pool`.
    Returns {spec: {"mean": bb per hand, "se": standard error, "deals": how many deals it sat in}}."""
    pool, table = tuple(pool), tuple(table) if table else None
    if not table and len(pool) < seats:
        raise ValueError(f"The pool has {len(pool)} players, a table needs {seats}")
    if not 2 <= (len(table) if table else seats) <= 9:
        raise ValueError("A table has 2 to 9 seats")
    jobs = [(pool, table, seats, seed * 1_000_003 + i, min(50, deals - start))
            for i, start in enumerate(range(0, deals, 50))]
    if workers == 1 or len(jobs) == 1:
        parts = [_chunk(job) for job in jobs]
    else:
        from multiprocessing import Pool as Processes
        with Processes(workers) as procs:
            parts = procs.map(_chunk, jobs, chunksize=1)
    out = {}
    for spec in dict.fromkeys(table or pool):
        rs = [r for part in parts for r in part.get(spec, ())]
        if not rs:
            continue
        mean = sum(rs) / len(rs)
        spread = sum((r - mean) ** 2 for r in rs) / max(1, len(rs) - 1)
        out[spec] = {"mean": mean, "se": math.sqrt(spread / len(rs)), "deals": len(rs)}
    return out


def parse_table(text: str) -> list[str]:
    """'clone:maniac,clone:pro*5' -> one maniac and five solid pros."""
    table = []
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        spec, _, times = part.partition("*")
        if times and not times.isdigit():
            raise ValueError(f"Not a number of seats: {part}")
        table += [spec] * (int(times) if times else 1)
    return table


def main(argv=None, out=None) -> None:
    import argparse
    import sys
    import time

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="ring", description="Several bots share one table on the real engine")
    parser.add_argument("--pool", default=",".join(POOL), help="players to draw each table from, comma-separated (default: the eight web characters)")
    parser.add_argument("--table", help="one fixed table instead, e.g. clone:maniac,clone:pro*5")
    parser.add_argument("--seats", type=int, default=6, help="players per table when drawing from the pool (default 6)")
    parser.add_argument("--deals", type=int, default=2000, help="duplicate deals, each played once per seat (default 2,000)")
    parser.add_argument("--workers", type=int, help="number of processes (default: one per core)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        table = parse_table(args.table) if args.table else None
        pool = [p.strip() for p in args.pool.split(",") if p.strip()]
        for spec in table or pool:
            if spec.split(":")[0] in HEADS_UP_ONLY:
                raise ValueError(f"{label(spec)} only knows heads-up play: use the arena for it")
            make_bot(spec, 0)
        seats = len(table) if table else args.seats
        started = time.perf_counter()
        results = session(pool, table, args.seats, args.deals, args.seed, args.workers)
    except (ValueError, FileNotFoundError) as err:
        parser.error(str(err))
    if table:
        say(f"One table of {seats}: {', '.join(label(s) for s in table)}.")
    else:
        say(f"Random tables: each deal seats {seats} different players out of {len(pool)}.")
    say(f"{args.deals:,} duplicate deals × {seats} passes (the players move one seat round each pass), every hand starts again at 100 bb."
        f"   ({time.perf_counter() - started:.0f} s)")
    say()
    say(f"  {'Player':<18}{'bb/100 won':>12}{'':10}{'Hands':>10}")
    for spec, r in sorted(results.items(), key=lambda item: -item[1]["mean"]):
        say(f"  {label(spec):<18}{100 * r['mean']:>+12.1f} ±{100 * r['se']:<7.1f}{r['deals'] * seats:>10,}")


if __name__ == "__main__":
    main()
