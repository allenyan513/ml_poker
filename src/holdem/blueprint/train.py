"""Training: run sampled CFR on the scaled-down hold'em with "betting abstraction + card abstraction", and save
the learned strategy as a table (the blueprint).

The trainer is toy/mccfr.py, not a line changed. This file handles what goes on around the trainer:

- Train by time, saving the strategy as it stands (a snapshot) at 15 s, 30 s, 1 min, 2 min, ... (doubling each time).
- With every snapshot, also save the full training state (the regret table), so training can resume later.
- The yardstick. The exploitability used in the toy games has to walk the whole tree, which is too big here,
  so do it another way: **freeze** the blueprint, train a separate opponent built to beat it (Exploiter),
  and see how much that opponent wins per hand on average. The closer the blueprint is to equilibrium, the less
  its exploiter can win. This number means "can be beaten for at least this much": an exploiter that has not
  trained long enough underestimates it, but every snapshot gives its exploiter the same number of iterations,
  so they can be compared with each other.

All files live under data/blueprints/<scheme>/ (not in git):
strategy.json.gz the latest strategy, snapshots/ every snapshot, checkpoint.pkl the training state,
curve.json the measured curve.

    uv run blueprint                     # how far training has got, and the learned strategy
    uv run blueprint --train 16          # train 16 more minutes (resumes from the training state; --fresh starts over)
    uv run blueprint --curve             # train an exploiter for every snapshot, draw the training curve
    uv run blueprint --sizes p --cap 3   # another betting scheme (-k changes the buckets), each scheme saved separately
"""

from __future__ import annotations

import gzip
import json
import math
import pickle
import random
import time
from pathlib import Path

from .abstraction import Abstracted, Pool, default_pool_path, play_hand
from .betting import ACTION_NAMES, Rules
from .game import describe_rules
from ..preflop import CLASSES
from ..toy.cfr import regret_matching
from ..toy.mccfr import MCCFR

MARKS = tuple(15 * 2 ** i for i in range(20))  # seconds of training at which to save a snapshot: 15, 30, 60, 120, ...


def tag(rules: Rules, k: int) -> str:
    return f"{rules.sizes or 'a'}{rules.cap}-k{k}"


def default_dir(rules: Rules, k: int) -> Path:
    return default_pool_path().parent / "blueprints" / tag(rules, k)


# ---- saving the strategy to a file ----

def pack(strategy: dict) -> dict:
    """Probabilities become whole numbers of permille, zeros are dropped: a small file, and usable as weights when read back."""
    out = {}
    for key, probs in strategy.items():
        row = {a: round(1000 * p) for a, p in probs.items()}
        out[key] = {a: v for a, v in row.items() if v} or {max(probs, key=probs.get): 1000}
    return out


def save_strategy(path: Path, meta: dict, strategy: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
        json.dump({"meta": meta, "strategy": pack(strategy)}, f, separators=(",", ":"))


def load_strategy(path: Path) -> tuple[dict, dict]:
    """Returns (meta, strategy). Strategy: infoset -> {action: weight}, weights in permille."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data["meta"], data["strategy"]


# ---- training ----

def total_regret(solver: MCCFR) -> float:
    """The regret of the most-regretted action at every infoset, added up, then divided by the number of
    iterations. It goes down if training is converging."""
    return sum(max(0.0, max(r.values())) for r in solver.regret.values()) / max(1, solver.iterations)


class Trainer:
    def __init__(self, game: Abstracted, folder: Path, seed: int = 1):
        self.game, self.folder = game, folder
        self.solver = MCCFR(game, seed=seed)
        self.elapsed = 0.0  # total seconds trained (time spent saving not counted)
        self.history: list[list] = []  # [iterations, seconds, infosets reached, regret]

    def meta(self) -> dict:
        rules = self.game.rules
        return {"sizes": rules.sizes, "cap": rules.cap, "stack": rules.stack, "sb": rules.sb, "bb": rules.bb,
                "k": self.game.k, "iterations": self.solver.iterations, "seconds": round(self.elapsed, 1),
                "seen": len(self.solver.regret), "infosets": self.game.infoset_count(), "history": self.history}

    def resume(self) -> bool:
        path = self.folder / "checkpoint.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            saved = pickle.load(f)
        solver = self.solver
        solver.regret, solver.total = saved["regret"], saved["total"]
        solver.iterations, solver.nodes = saved["iterations"], saved["nodes"]
        solver.rng.setstate(saved["rng"])
        self.elapsed, self.history = saved["elapsed"], saved["history"]
        return True

    def snapshot(self) -> None:
        """Save the current strategy (snapshot + latest), then the training state."""
        solver = self.solver
        self.history.append([solver.iterations, round(self.elapsed, 1), len(solver.regret),
                             round(total_regret(solver), 3)])
        meta, learned = self.meta(), solver.average()
        save_strategy(self.folder / "snapshots" / f"{solver.iterations:010d}.json.gz", meta, learned)
        save_strategy(self.folder / "strategy.json.gz", meta, learned)
        with open(self.folder / "checkpoint.pkl", "wb") as f:
            pickle.dump({"regret": solver.regret, "total": solver.total, "iterations": solver.iterations,
                         "nodes": solver.nodes, "rng": solver.rng.getstate(), "elapsed": self.elapsed,
                         "history": self.history}, f, protocol=pickle.HIGHEST_PROTOCOL)

    def train(self, seconds: float, say=None, marks=MARKS) -> None:
        """Train for seconds more. Save a snapshot at each time in marks, and once more at the end."""
        solver = self.solver
        stop = self.elapsed + seconds
        pending = [m for m in marks if self.elapsed < m < stop] + [stop]
        if say:
            say(f"  {'Trained':>10}{'Iterations':>14}{'Infosets reached':>19}{'Regret':>12}")
        for mark in pending:
            started = time.perf_counter()
            base = self.elapsed
            while self.elapsed < mark:
                solver.run(50)
                self.elapsed = base + time.perf_counter() - started
            self.snapshot()
            if say:
                n, secs, seen, regret = self.history[-1]
                say(f"  {_clock(secs):>10}{n:>14,}{seen:>12,} ({seen / self.game.infoset_count():>4.0%}){regret:>12,.1f}")


def _clock(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


# ---- the yardstick: an opponent built to beat it ----

class Exploiter:
    """An opponent built to beat one fixed strategy, frozen. Differs from sampled CFR in one thing only:
    the other side does not learn, it always plays frozen."""

    def __init__(self, game, frozen: dict, seed: int | None = None):
        self.game, self.frozen = game, frozen
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[str, float]] = {}
        self.iterations = 0

    def run(self, iterations: int) -> None:
        game, rng = self.game, self.rng
        root = game.root()
        for _ in range(iterations):
            for me in (0, 1):  # train once in each seat
                self._walk(game.next(root, game.draw(root, rng)), me)
            self.iterations += 1

    def _walk(self, s, me: int) -> float:
        game = self.game
        if game.is_over(s):
            return game.payoff(s)[me]
        key = game.infoset(s)
        if game.player(s) != me:  # the exploited side: sample an action from the fixed strategy
            probs = self.frozen.get(key)
            if probs:
                a = self.rng.choices(list(probs), weights=list(probs.values()))[0]
            else:
                a = self.rng.choice(game.actions(s))
            return self._walk(game.next(s, a), me)
        regret = self.regret.get(key)
        if regret is None:
            regret = self.regret[key] = {a: 0.0 for a in game.actions(s)}
        probs = regret_matching(regret)
        gain = {a: self._walk(game.next(s, a), me) for a in probs}
        node = sum(pr * gain[a] for a, pr in probs.items())
        for a in probs:
            regret[a] += gain[a] - node
        return node

    def strategy(self) -> dict:
        """The strategy after training: at each infoset, only the action with the highest accumulated regret."""
        return {key: {max(r, key=r.get): 1} for key, r in self.regret.items()}


def duel(game, a: dict | None, b: dict | None, deals: int, rng: random.Random) -> tuple[float, float]:
    """a against b. Each deal is played twice with seats swapped, to cancel out card luck.
    Returns how many bb a wins per hand on average, and the standard error of that number."""
    root = game.root()
    total = squares = 0.0
    for _ in range(deals):
        deal = game.draw(root, rng)
        won = (play_hand(game, (a, b), rng, deal)[0] + play_hand(game, (b, a), rng, deal)[1]) / 2
        total += won
        squares += won * won
    mean = total / deals
    return mean, math.sqrt(max(0.0, squares / deals - mean * mean) / deals)


def exploit(game, frozen: dict, iterations: int, deals: int, seed: int = 1) -> tuple[float, float]:
    """Train an exploiter against frozen; return how many bb it wins per hand on average (and the standard error)."""
    rival = Exploiter(game, frozen, seed)
    rival.run(iterations)
    return duel(game, rival.strategy(), frozen, deals, random.Random(seed + 1))


def _curve_job(args) -> tuple[int, float, float, float]:
    sizes, cap, k, pool_path, path, iterations, deals, seed = args
    game = Abstracted(Rules(sizes=sizes, cap=cap), k, Pool.load(Path(pool_path)))
    if path is None:  # a random opponent, as a reference
        return 0, 0.0, *exploit(game, {}, iterations, deals, seed)
    meta, frozen = load_strategy(Path(path))
    return meta["iterations"], meta["seconds"], *exploit(game, frozen, iterations, deals, seed)


def curve(rules: Rules, k: int, folder: Path, pool_path: Path, iterations: int, deals: int,
          workers: int | None = None, say=None) -> list[list]:
    """Train one exploiter per snapshot (same number of iterations each); results go into curve.json."""
    paths = [None] + sorted((folder / "snapshots").glob("*.json.gz"))
    jobs = [(rules.sizes, rules.cap, k, str(pool_path), p and str(p), iterations, deals, 1) for p in paths]
    if workers == 1:
        rows = [_curve_job(job) for job in jobs]
    else:
        from multiprocessing import Pool as Processes
        with Processes(workers) as procs:
            rows = procs.map(_curve_job, jobs, chunksize=1)
    rows = [list(row) for row in sorted(rows)]
    with open(folder / "curve.json", "w", encoding="utf-8") as f:
        json.dump({"iterations": iterations, "deals": deals, "rows": rows}, f)
    if say:
        show_curve(folder, say)
    return rows


# ---- for people to read ----

def show_curve(folder: Path, say) -> None:
    path = folder / "curve.json"
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    say(f"Training curve: freeze each snapshot, train an exploiter against it ({data['iterations']:,} iterations), "
        f"then play {2 * data['deals']:,} hands and see how many bb per hand the exploiter wins. Less is better.")
    say()
    say(f"  {'Blueprint trained':<20}{'Iterations':>14}{'Exploited for':>16}")
    top = max(row[2] for row in data["rows"])
    for n, secs, gain, se in data["rows"]:
        label = "Untrained (random)" if n == 0 else _clock(secs)
        bar = "█" * max(0, round(40 * math.log10(max(gain, 0.01) / 0.01) / math.log10(max(top, 0.02) / 0.01)))
        note = " (this exploiter finds no leak any more)" if gain < 2 * se else ""
        say(f"  {label:<20}{n:>14,}{gain:>10.2f} ±{se:.2f}  {bar}{note}")
    say()
    say("  (Bars are on a log scale: one cell shorter is about 15% less. ± is the error from card luck.)")
    say("  (The number, in bb per hand, means \"can be beaten for at least this much\". Near 0 means an exploiter")
    say("    trained for this many iterations can no longer measure it, not that there are no leaks;")
    say("    to measure more finely, give the exploiter more iterations with --curve.)")


def _share(strategy: dict, key: str, actions: str) -> float | None:
    probs = strategy.get(key)
    if not probs:
        return None
    return sum(v for a, v in probs.items() if a in actions) / sum(probs.values())


def _preflop_grid(strategy: dict, history: str, actions: str) -> list[list[float]]:
    ranks = "AKQJT98765432"
    cells = [[0.0] * 13 for _ in range(13)]
    for name in CLASSES:
        hi, lo = ranks.index(name[0]), ranks.index(name[1])
        r, c = (hi, lo) if name.endswith("s") or hi == lo else (lo, hi)  # suited in the upper right, offsuit in the lower left
        cells[r][c] = _share(strategy, f"{name}:{history}", actions) or 0.0
    return cells


def show(rules: Rules, k: int, folder: Path, say) -> None:
    from ..toy.play import _grid

    path = folder / "strategy.json.gz"
    if not path.exists():
        say(f"This scheme has not been trained yet ({folder}). Run blueprint --train MINUTES first")
        return
    meta, strategy = load_strategy(path)
    say(f"Blueprint: {describe_rules(rules)}; {k} buckets per street after the flop")
    say(f"Trained for {_clock(meta['seconds'])}, {meta['iterations']:,} iterations; "
        f"{meta['infosets']:,} infosets, {meta['seen']:,} reached ({meta['seen'] / meta['infosets']:.0%})")
    say()
    say(f"  {'Trained':>10}{'Iterations':>14}{'Infosets reached':>19}{'Regret':>12}")
    for n, secs, seen, regret in meta["history"]:
        say(f"  {_clock(secs):>10}{n:>14,}{seen:>12,} ({seen / meta['infosets']:>4.0%}){regret:>12,.1f}")
    say()
    show_curve(folder, say)
    raises = "".join(a for a in "thqpda" if a in rules.sizes or a == "a")
    say()
    say("Preflop: each cell is how often this hand class takes the action (%), · is never. "
        "Pairs on the diagonal, suited upper right, offsuit lower left.")
    for history, actions, title in (("", raises, "Small blind's first action: raise (incl. all-in)"),
                                    ("", "f", "Small blind's first action: fold"),
                                    ("p", raises, "Big blind facing a small blind raise to 3 bb: re-raise (incl. all-in)"),
                                    ("p", "f", "Big blind facing a small blind raise to 3 bb: fold")):
        if history and "p" not in rules.sizes:
            continue
        say()
        say(f"  {title}")
        _grid(say, _preflop_grid(strategy, history, actions))
    line = "pc/xx/xx/" if "p" in rules.sizes else "cx/xx/xx/"
    say()
    say(f"River, action string {line} (flop and turn checked through), one row per bucket:")
    say(f"  {'Bucket':<7}{'BB acts first: bets':<24}{'SB facing the largest non-all-in bet: calls or raises'}")
    big = [a for a in "dpqht" if a in rules.sizes]
    for b in range(k):
        bet = _share(strategy, f"b{b}:{line}", raises)
        call = _share(strategy, f"b{b}:{line}{big[0]}", "c" + raises) if big else None
        cells = [f"{'not reached' if v is None else f'{v:>4.0%}  ' + '█' * round(16 * v):<24}" for v in (bet, call)]
        say(f"  b{b:<6}{cells[0]}{cells[1]}")


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="blueprint", description="Train the blueprint strategy")
    parser.add_argument("--sizes", default="hp", help="bet sizes (default hp)")
    parser.add_argument("--cap", type=int, default=3, help="max sized bets / raises per street (default 3)")
    parser.add_argument("-k", "--k", type=int, default=10, help="buckets per street after the flop (default 10)")
    parser.add_argument("--train", type=float, metavar="MINUTES", help="train this many more minutes")
    parser.add_argument("--fresh", action="store_true", help="do not resume the last training state, start over "
                                                             "(deletes this scheme's existing snapshots)")
    parser.add_argument("--curve", type=int, nargs="?", const=200_000, metavar="ITERATIONS",
                        help="train an exploiter for every snapshot (default 200,000 iterations each), "
                             "draw the training curve")
    parser.add_argument("--deals", type=int, default=100_000, help="deals to play when measuring (each played twice, default 100,000)")
    parser.add_argument("--pool", type=Path, help="deal pool file (default data/deal_pool.bin)")
    parser.add_argument("--dir", type=Path, help="directory to save in (default data/blueprints/<scheme>)")
    parser.add_argument("--workers", type=int, help="processes to use when measuring (default: one per core)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    folder = args.dir or default_dir(rules, args.k)
    pool_path = args.pool or default_pool_path()
    if args.train is None and args.curve is None:
        show(rules, args.k, folder, say)
        return
    if not pool_path.exists():
        parser.error(f"No deal pool ({pool_path}). Run buckets --build first")
    if args.train is not None:
        game = Abstracted(rules, args.k, Pool.load(pool_path))
        trainer = Trainer(game, folder, args.seed)
        if args.fresh and folder.exists():
            for old in [*folder.glob("snapshots/*.json.gz"), *folder.glob("*.json*"), *folder.glob("*.pkl")]:
                old.unlink()
        resumed = not args.fresh and trainer.resume()
        say(f"{game.title}")
        say(f"{game.infoset_count():,} infosets. " + (f"Resuming (already trained {_clock(trainer.elapsed)}, "
                                                      f"{trainer.solver.iterations:,} iterations)." if resumed
                                                      else "Starting from scratch."))
        trainer.train(60 * args.train, say)
        say(f"Saved to {folder}")
    if args.curve is not None:
        if not (folder / "snapshots").exists():
            parser.error(f"No snapshots yet ({folder}). Run blueprint --train MINUTES first")
        curve(rules, args.k, folder, pool_path, args.curve, args.deals, args.workers, say)


if __name__ == "__main__":
    main()
