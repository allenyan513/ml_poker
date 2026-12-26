"""Arena: two bots play many heads-up hands on the real Phase 1 engine, to see who wins and whether the win is significant.

To push card luck down it uses "duplicate deals": every hand is played twice, the second time with hole cards and seats swapped.
Good and bad cards, first and second to act, each side gets them once, so what is left is mostly the difference in strategy. Both stacks reset to 100 bb at the start of every hand.

Results are in bb/100 (big blinds won per 100 hands), and the ± after them is the standard error. Only a mean more than 2 errors away from zero counts as more than luck (95% confidence).

    uv run arena                       # blueprint vs the three rule-based bots, 20,000 hands each (every hand played twice)
    uv run arena --hero bp:p3-k10      # use another blueprint (a directory name under data/blueprints/)
    uv run arena --hero t --vs c,l     # rule-based bots can play each other too
    uv run arena --deals 2000          # play fewer hands, faster
    uv run --group ml arena --hero net --vs c,t,l,bp   # the Phase 4 network (needs PyTorch; deep arena works too)
"""

from __future__ import annotations

import math
import random

from .agent import BlueprintBot, blueprint_path
from .blueprint import load_strategy
from .bots import STYLES, Bot, RandomBot
from .clone import PERSONAS
from .game import Game

STACK, SB, BB = 200, 1, 2
_LOADED: dict = {}  # each process reads a blueprint file only once


def label(spec: str) -> str:
    if spec in STYLES:
        return STYLES[spec].name
    if spec == "random":
        return "Random"
    if spec == "net" or spec.startswith("net:"):
        return "Network" + (f" ({spec[4:]})" if spec[4:] else "")
    if spec.startswith("clone:") and spec[6:] in PERSONAS:
        return PERSONAS[spec[6:]].name
    if spec == "clone" or spec.startswith("clone:"):
        return "Pro clone" if spec == "clone" else f"Clone ({spec[6:]})"
    return "Blueprint" + (f" ({spec[3:]})" if spec.startswith("bp:") else "")


def make_bot(spec: str, seed: int):
    """c / t / l are the three rule-based bots, random plays at random, bp is the default blueprint, bp:NAME is a named blueprint;
    net is the network shipped with the code, net:NAME is one you trained yourself (data/models/<NAME>/);
    clone is the shipped pro clone, clone:WHO one you trained yourself (data/models/clone-<WHO>.pt)."""
    if spec in STYLES:
        return Bot(spec, seed=seed)
    if spec == "random":
        return RandomBot(seed=seed)
    if spec == "bp" or spec.startswith("bp:"):
        path = blueprint_path(spec[3:] or None)
        if path not in _LOADED:
            if not path.exists():
                raise FileNotFoundError(f"No blueprint file: {path}")
            _LOADED[path] = load_strategy(path)
        meta, strategy = _LOADED[path]
        return BlueprintBot(strategy, meta, seed)
    if spec == "net" or spec.startswith("net:"):
        from .deep.agent import NetBot, policy_path   # load PyTorch only when it is used: the other bots don't need it
        return NetBot.load(policy_path(spec[4:] or None), seed)
    if spec == "clone":
        from .clone import CloneBot                  # Phase 5: the shipped pro clone, plain Python
        return CloneBot.load(seed)
    if spec.startswith("clone:") and spec[6:] in PERSONAS:
        from .clone import CloneBot                  # the shipped clone leaning toward one character (clone.PERSONAS)
        return CloneBot.load(seed, persona=spec[6:])
    if spec.startswith("clone:"):
        from .deep.clone import CloneBot             # one you trained yourself (data/models/clone-<WHO>.pt), needs PyTorch
        return CloneBot.load(spec[6:], seed)
    raise ValueError(f"Unknown bot: {spec} (choose from c, t, l, random, bp, bp:NAME, net, net:NAME, clone, clone:WHO)")


def play(bots, holes, board, button: int) -> tuple[int, int]:
    """Play one hand: bots[seat], holes[seat]; returns how many chips each of the two seats won."""
    game = Game(["A", "B"], stack=STACK, sb=SB, bb=BB, button=button)
    game.start_hand(holes={0: list(holes[0]), 1: list(holes[1])}, board=list(board))
    while not game.hand_over:
        seat = game.to_act
        game.apply(bots[seat].act(game.view(seat)))
    return game.result.deltas


def _chunk(args) -> tuple[list[float], dict]:
    hero, villain, seed, deals = args
    rng = random.Random(seed)
    bots = (make_bot(hero, rng.random()), make_bot(villain, rng.random()))
    results = []
    for _ in range(deals):
        cards = rng.sample(range(52), 9)
        mine, theirs, board = cards[0:2], cards[2:4], cards[4:]
        first = play(bots, (mine, theirs), board, button=0)[0]
        second = play(bots, (theirs, mine), board, button=1)[0]   # play it again with hole cards and seats swapped
        results.append((first + second) / 2 / BB)
    return results, getattr(bots[0], "counts", {})


def match(hero: str, villain: str, deals: int, seed: int = 1, workers: int | None = None) -> dict:
    """hero plays deals hands against villain (each hand twice). Returns hero's mean win per hand in big blinds, the standard error, etc."""
    jobs = [(hero, villain, seed * 1_000_003 + i, min(250, deals - start))
            for i, start in enumerate(range(0, deals, 250))]
    if workers == 1 or len(jobs) == 1:
        parts = [_chunk(job) for job in jobs]
    else:
        from multiprocessing import Pool as Processes
        with Processes(workers) as procs:
            parts = procs.map(_chunk, jobs, chunksize=1)
    results = [r for part, _ in parts for r in part]
    counts: dict = {}
    for _, c in parts:
        for name, v in c.items():
            counts[name] = counts.get(name, 0) + v
    mean = sum(results) / len(results)
    spread = sum((r - mean) ** 2 for r in results) / max(1, len(results) - 1)
    return {"hero": hero, "villain": villain, "deals": len(results), "mean": mean,
            "se": math.sqrt(spread / len(results)), "counts": counts}


def verdict(mean: float, se: float) -> str:
    if se == 0 or abs(mean) < 2 * se:
        return "can't tell who wins (the gap is within the error)"
    return ("wins" if mean > 0 else "loses") + (", very significant" if abs(mean) > 4 * se else ", significant")


def main(argv=None, out=None, hero: str = "bp", vs: str = "c,t,l") -> None:
    import argparse
    import sys
    import time

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="arena", description="Two bots play heads-up on the real engine")
    parser.add_argument("--hero", default=hero,
                        help=f"the hero (default {hero}): bp blueprint, bp:NAME, net network (needs PyTorch), net:NAME, c, t, l, random")
    parser.add_argument("--vs", default=vs, help=f"opponents, comma-separated (default {vs})")
    parser.add_argument("--deals", type=int, default=20_000, help="hands per opponent, each played twice (default 20,000)")
    parser.add_argument("--workers", type=int, help="number of processes (default: one per core)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    villains = [v for v in args.vs.split(",") if v]
    try:
        for spec in [args.hero, *villains]:
            make_bot(spec, 0)
    except (ValueError, FileNotFoundError) as err:
        parser.error(str(err))
    except ImportError:
        parser.error("the network needs PyTorch: use uv run --group ml arena ... (or pnpm poker:deep arena ...)")
    say(f"{label(args.hero)} vs {len(villains)} opponent{'s' if len(villains) > 1 else ''}, {args.deals:,} hands each × 2 passes (hole cards and seats swapped), every hand starts again at 100 bb.")
    say()
    say(f"  {'Opponent':<18}{'bb/100 won':>12}{'':10}{'Verdict'}")
    for villain in villains:
        started = time.perf_counter()
        r = match(args.hero, villain, args.deals, args.seed, args.workers)
        say(f"  {label(villain):<18}{100 * r['mean']:>+12.1f} ±{100 * r['se']:<6.1f}  {verdict(r['mean'], r['se'])}"
            f"   ({time.perf_counter() - started:.0f} s)")
        c = r["counts"]
        if c.get("decisions") and args.hero.startswith("net"):   # the network has an answer for every hand, it can only leave the betting tree
            say(f"  {'':<18}  {label(args.hero)} acted {c['decisions']:,} times, {c['off_tree'] / c['decisions']:.1%} of them "
                f"left the betting tree it knows (falling back to cautious play)")
        elif c.get("decisions"):
            say(f"  {'':<18}  {label(args.hero)} acted {c['decisions']:,} times, {c['off_tree'] / c['decisions']:.1%} of them left the blueprint, "
                f"{c['unseen'] / c['decisions']:.1%} were infosets the blueprint has never seen")


if __name__ == "__main__":
    main()
