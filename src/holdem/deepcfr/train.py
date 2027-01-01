"""Phase 4, step 5: a proper training run on hold'em. Cards are not bucketed; betting still uses the few fixed sizes.

Nothing new in the algorithm: DeepCFR from cfr.py (batched asking), the encoder from game.py and the network from nets/reader.py (card-reading half pre-trained and frozen).
What this file adds are the three things "training for long" needs:

    Train by time, resumable    the training state (three sample pools, regret networks, random-number state) lives in checkpoint.pkl,
                            and the next run continues from where it stopped.
    Models save and load     the average-strategy network is saved as policy.pt (it carries its betting scheme and network size; loading needs no other file);
                            a snapshot is kept at 30 seconds, 1 minute, 2 minutes... of training.
    Progress is measurable   the curve: every snapshot plays tens of thousands of hands against random play and the tabular AI.
                            Plus a stricter yardstick: train an exploiter against it and see how much it wins per hand.

Files all live under data/models/deepcfr/<betting scheme>-deep/ (not in git).

    uv run --group ml deep train              # see how far training got: training table, curve, preflop strategy
    uv run --group ml deep train 16           # train 16 more minutes (resuming; add --fresh to start over)
    uv run --group ml deep train --curve      # every snapshot plays 20,000 hands each against random play and the tabular AI
    uv run --group ml deep train --exploit    # train an exploiter against it; the tabular AI is measured the same way
"""

from __future__ import annotations

import json
import os
import pickle
import random
import time
from pathlib import Path

import torch

from ..blueprint.betting import Rules
from ..blueprint.train import _clock
from ..blueprint.game import describe_rules
from ..preflop import CLASSES
from ..toy.cfr import regret_matching
from .cfr import DeepCFR, parameters
from ..nets.reader import load_reader, reader_path
from .game import NetPlayer, StateEncoder, blueprint_for, duel, raw_cards, raw_game, table_player, trainable

MARKS = (30, 60, 120, 240, 480, 960, 1920, 3840, 7680, 15360)   # a snapshot is kept at each of these training seconds

# Traversals per player per iteration, from-scratch steps per regret-network training; policy-network steps and samples per step; max samples kept per pool.
# The policy network sees far more samples per step than the regret network (512): measurements show it only learns accurately that way (numbers in docs/phase-4-deep-cfr.md)
SETTINGS = {"traversals": 10_000, "steps": 2000, "policy_steps": 20_000, "policy_batch": 4096,
            "capacity": 1_000_000}


def tag(rules: Rules) -> str:
    return f"{rules.sizes}{rules.cap}-deep"


def default_dir(rules: Rules, folder: Path | None = None) -> Path:
    from ..nets.strength import default_dir as models
    return (folder or models()) / "deepcfr" / tag(rules)


# ---- Models: save and load ----

def _write(path: Path, save) -> None:
    """Write to a temp file alongside, then rename: if interrupted halfway, the original file is still there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp)
    os.replace(tmp, path)


def _dump(thing, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(thing, f, protocol=pickle.HIGHEST_PROTOCOL)


def save_policy(path: Path, meta: dict, policy) -> None:
    _write(path, lambda tmp: torch.save({"meta": meta, "state": policy.state_dict()}, tmp))


def load_policy(path: Path) -> tuple[dict, NetPlayer]:
    """Load a saved policy network; returns (meta, a NetPlayer ready for the table). Network size and betting scheme are all in the file."""
    saved = torch.load(path, weights_only=True)
    meta = saved["meta"]
    encoder = StateEncoder(Rules(sizes=meta["sizes"], cap=meta["cap"]), width=meta["width"], dim=meta["dim"])
    policy = encoder.network(len(encoder.actions))
    policy.load_state_dict(saved["state"])
    return meta, NetPlayer(policy, encoder)


# ---- Training ----

class Trainer:
    """Train by time; can stop at any moment and resume next time."""

    def __init__(self, rules: Rules, folder: Path, reader: dict | None, seed: int = 1, **settings):
        self.rules, self.folder = rules, folder
        self.encoder = StateEncoder(rules, reader=reader)
        self._build(seed, {**SETTINGS, **settings})
        self.elapsed = 0.0   # seconds trained: sampling and regret-network training only, not snapshots
        self.history: list[list] = []   # one row per snapshot: iterations, seconds, regret samples, policy samples

    def _build(self, seed: int, settings: dict) -> None:
        self.seed, self.settings = seed, settings
        self.solver = DeepCFR(raw_game(self.rules), encoder=self.encoder, traversals=settings["traversals"],
                              steps=settings["steps"], capacity=settings["capacity"], seed=seed, batched=True)

    def meta(self) -> dict:
        solver = self.solver
        return {"sizes": self.rules.sizes, "cap": self.rules.cap, "width": self.encoder.hidden,
                "dim": self.encoder.dim, "actions": list(self.encoder.actions), "seed": self.seed,
                "iterations": solver.iterations, "walks": solver.iterations * solver.traversals,
                "seconds": round(self.elapsed, 1), "settings": self.settings, "history": self.history}

    def resume(self) -> bool:
        """If a previous training state exists, load it and return True. Settings (traversals per iteration etc.) follow the previous run."""
        path = self.folder / "checkpoint.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            saved = pickle.load(f)
        if (saved["seed"], saved["settings"]) != (self.seed, self.settings):
            self._build(saved["seed"], saved["settings"])
        self.solver.restore(saved["solver"])
        self.elapsed, self.history = saved["elapsed"], saved["history"]
        return True

    def snapshot(self) -> float:
        """Keep a snapshot: train the policy network (average strategy over all iterations), save the model, then save the training state. Returns the seconds spent."""
        started = time.perf_counter()
        solver = self.solver
        policy = solver.average_net(self.settings["policy_steps"], self.settings["policy_batch"])
        self.history.append([solver.iterations, round(self.elapsed, 1),
                             solver.regrets[0].seen + solver.regrets[1].seen, solver.played.seen])
        meta = self.meta()
        save_policy(self.folder / "snapshots" / f"{solver.iterations:06d}.pt", meta, policy)
        save_policy(self.folder / "policy.pt", meta, policy)
        state = {"solver": solver.state(), "elapsed": self.elapsed, "history": self.history,
                 "settings": self.settings, "seed": self.seed}
        _write(self.folder / "checkpoint.pkl", lambda tmp: _dump(state, tmp))
        _write(self.folder / "training.json",
               lambda tmp: tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"))
        return time.perf_counter() - started

    def train(self, seconds: float, say=None, marks=MARKS) -> None:
        """Train for seconds more seconds. A snapshot is kept at each time point in marks, and one at the end."""
        solver = self.solver
        stop = self.elapsed + seconds
        pending = [m for m in marks if self.elapsed < m < stop] + [stop]
        if say:
            say(HEAD)
        for mark in pending:
            while self.elapsed < mark:
                started = time.perf_counter()
                solver.step()
                self.elapsed += time.perf_counter() - started
            if self.history and self.history[-1][0] == solver.iterations:
                continue   # not one iteration since the last snapshot (two time points too close); no need for another
            spent = self.snapshot()
            if say:
                say(_row(self.history[-1], solver.traversals) + f"    (snapshot took {spent:.0f} s)")


HEAD = f"  {'Trained':>9}{'Iter':>10}{'Traversals':>14}{'Regret samples':>16}{'Policy samples':>16}"


def _row(line, traversals: int) -> str:
    n, secs, regrets, played = line
    return f"  {_clock(secs):>9}{n:>10,}{n * traversals:>14,}{regrets:>16,}{played:>16,}"


# ---- Yardstick 1: every snapshot plays random play and the tabular AI ----

def _arena(rules: Rules, pool_path: Path):
    """The table for the matches: deals carry buckets, so the tabular AI and the exploiter can look them up; the network only sees real cards."""
    from ..blueprint.abstraction import Abstracted, Pool
    return Abstracted(rules, 10, Pool.load(Path(pool_path)))


def _curve_job(args) -> list:
    sizes, cap, pool_path, path, deals, seed = args
    torch.set_num_threads(1)
    rules = Rules(sizes=sizes, cap=cap)
    arena, found = _arena(rules, pool_path), blueprint_for(rules)
    meta, player = load_policy(Path(path))
    row = [meta["iterations"], meta["seconds"], *duel(arena, player, None, deals, random.Random(seed + 1))]
    if found:
        row += duel(arena, player, table_player(found[1]), deals, random.Random(seed + 2))
    return row


def _map(job, jobs: list, workers: int | None) -> list:
    """A few unrelated jobs, spread over several processes at once (workers=1 does them in this process)."""
    if workers == 1 or len(jobs) < 2:
        return [job(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(len(jobs), workers or max(1, (os.cpu_count() or 2) - 2))) as pool:
        return pool.map(job, jobs)


def curve(rules: Rules, folder: Path, pool_path: Path, deals: int, seed: int = 1, workers: int | None = None,
          say=None) -> dict:
    """Every snapshot plays deals hands (each deal twice with seats swapped). The result is saved to curve.json."""
    paths = sorted((folder / "snapshots").glob("*.pt"))
    if say:
        say(f"{len(paths)} snapshots, each playing {deals:,} hands against random play and against the tabular AI (each deal twice with seats swapped)...")
    rows = _map(_curve_job, [(rules.sizes, rules.cap, str(pool_path), str(p), deals, seed) for p in paths], workers)
    result = {"deals": deals, "rows": rows}
    _write(folder / "curve.json", lambda tmp: tmp.write_text(json.dumps(result, indent=1), encoding="utf-8"))
    return result


def show_curve(folder: Path, say) -> None:
    path = folder / "curve.json"
    if not path.exists():
        say("The curve has not been measured yet. Run: pnpm poker:deep train --curve")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    rows = saved["rows"]
    rival = any(len(row) > 4 for row in rows)
    say(f"Curve: every snapshot plays {saved['deals']:,} hands; average bb won per hand (± is one standard error).")
    say(f"  {'Trained':>9}{'Iter':>10}    {'vs random':<19}" + ("vs tabular AI" if rival else ""))
    for row in rows:
        n, secs, easy, easy_error = row[:4]
        line = f"  {_clock(secs):>9}{n:>10,}    {f'{easy:+.2f} ±{easy_error:.2f}':<19}"
        if len(row) > 4:
            line += f"{row[4]:+.2f} ±{row[5]:.2f}  " + "█" * max(0, round(-20 * row[4]))
        say(line)
    if rival:
        say("  (Negative against the tabular AI = loses this much to it per hand; a shorter bar is better.)")


# ---- Yardstick 2: train an exploiter against it ----

class Exploiter:
    """An exploiter of one fixed strategy, the same method as the class of the same name in blueprint.py: the opponent does not learn, and we compute regrets as usual.

    The only difference is that the exploited side is now a strategy that can sit at a table (the kind play uses: given a state, return action probabilities), so a network can be exploited too.
    The exploiter itself sees bucketed cards and learns with a table, so it finds only part of the leaks: what it measures is a lower bound.
    """

    def __init__(self, game, frozen, seed: int | None = None):
        self.game, self.frozen = game, frozen
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[str, float]] = {}
        self.iterations = 0

    def run(self, iterations: int) -> None:
        game, rng = self.game, self.rng
        root = game.root()
        for _ in range(iterations):
            for me in (0, 1):
                self._walk(game.next(root, game.draw(root, rng)), me)
            self.iterations += 1

    def _walk(self, s, me: int) -> float:
        game = self.game
        if game.is_over(s):
            return game.payoff(s)[me]
        if game.player(s) != me:   # the exploited side: sample an action from its fixed strategy
            probs = self.frozen(game, s) if self.frozen else None
            if probs:
                a = self.rng.choices(list(probs), weights=list(probs.values()))[0]
            else:
                a = self.rng.choice(game.actions(s))
            return self._walk(game.next(s, a), me)
        key = game.infoset(s)
        regret = self.regret.get(key)
        if regret is None:
            regret = self.regret[key] = {a: 0.0 for a in game.actions(s)}
        probs = regret_matching(regret)
        gain = {a: self._walk(game.next(s, a), me) for a in probs}
        node = sum(pr * gain[a] for a, pr in probs.items())
        for a in probs:
            regret[a] += gain[a] - node
        return node

    def player(self):
        """The strategy after training: at every infoset, play only the action with the highest accumulated regret."""
        return table_player({key: {max(r, key=r.get): 1} for key, r in self.regret.items()})


def _exploit_job(args) -> tuple[float, float]:
    sizes, cap, pool_path, who, iterations, deals, seed = args
    torch.set_num_threads(1)
    rules = Rules(sizes=sizes, cap=cap)
    arena = _arena(rules, pool_path)
    if who == "random":
        frozen = None
    elif who == "table":
        frozen = table_player(blueprint_for(rules)[1])
    else:
        frozen = load_policy(Path(who))[1]
    rival = Exploiter(arena, frozen, seed)
    rival.run(iterations)
    return duel(arena, rival.player(), frozen, deals, random.Random(seed + 1))


def exploit(rules: Rules, folder: Path, pool_path: Path, iterations: int, deals: int, seed: int = 1,
            workers: int | None = None, say=None) -> dict:
    """Train an exploiter against the latest model; with the same method and iterations, also train one each against the tabular AI and random play, as references."""
    meta = torch.load(folder / "policy.pt", weights_only=True)["meta"]
    names = [("Network (real cards)", str(folder / "policy.pt"))]
    if blueprint_for(rules):
        names.append(("Tabular AI (10 card buckets)", "table"))
    names.append(("Random", "random"))
    if say:
        say(f"Training each exploiter for {iterations:,} iterations (it sees 10-bucket cards and learns with a table), then playing {deals:,} hands each...")
    results = _map(_exploit_job, [(rules.sizes, rules.cap, str(pool_path), who, iterations, deals, seed)
                                  for _, who in names], workers)
    result = {"iterations": iterations, "deals": deals, "model": [meta["iterations"], meta["seconds"]],
              "rows": [[name, *found] for (name, _), found in zip(names, results)]}
    _write(folder / "exploit.json",
           lambda tmp: tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"))
    return result


def show_exploit(folder: Path, say) -> None:
    from ..toy.play import _pad

    path = folder / "exploit.json"
    if not path.exists():
        say("No exploiter has been trained against it yet. Run: pnpm poker:deep train --exploit")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    say(f"Exploited: after {saved['iterations']:,} iterations of training, the average bb per hand the exploiter wins from it"
        f" (measured on the model trained for {_clock(saved['model'][1])}; lower is better).")
    for name, mean, error in saved["rows"]:
        say(f"  {_pad(name, 32)}{mean:+.2f} ±{error:.2f}")


# ---- See what it learned ----

def spot(player: NetPlayer, key: str) -> dict[str, float]:
    """Each action's probability at infoset key (real cards + action string)."""
    encoder = player.encoder
    acts = encoder.tree.expand(encoder.tree.at(key.partition(":")[2])).actions
    with torch.no_grad():
        out = player.policy(torch.from_numpy(encoder.encode(key))[None])[0]
    return dict(zip(acts, torch.softmax(out[[player.slot[a] for a in acts]], 0).tolist()))


def preflop_grid(player: NetPlayer, history: str, actions: str) -> list[list[float]]:
    """The 13×13 starting-hand chart: pick one concrete hand per class (two spades for suited, a spade with a heart otherwise) and ask the network."""
    ranks = "AKQJT98765432"
    cells = [[0.0] * 13 for _ in range(13)]
    for name in CLASSES:
        hi, lo = ranks.index(name[0]), ranks.index(name[1])
        r, c = (hi, lo) if name.endswith("s") or hi == lo else (lo, hi)   # suited top right, offsuit bottom left
        first, second = 4 * (12 - hi), 4 * (12 - lo) + (0 if name.endswith("s") else 1)
        probs = spot(player, raw_cards((first, second), ()) + ":" + history)
        cells[r][c] = sum(v for a, v in probs.items() if a in actions)
    return cells


def show(rules: Rules, folder: Path, say) -> None:
    from ..toy.play import _grid

    path = folder / "policy.pt"
    if not path.exists():
        say(f"This scheme has not been trained yet ({folder}). Run first: pnpm poker:deep train MINUTES")
        return
    meta, player = load_policy(path)
    say(f"Model: {describe_rules(rules)}; cards are not bucketed, the network reads the cards directly.")
    say(f"Trained for {_clock(meta['seconds'])}, {meta['iterations']:,} iterations, "
        f"{meta['settings']['traversals']:,} traversals per player per iteration; network of {parameters(player.policy):,} parameters.")
    say()
    say(HEAD)
    for line in meta["history"]:
        say(_row(line, meta["settings"]["traversals"]))
    say()
    show_curve(folder, say)
    say()
    show_exploit(folder, say)
    raises = "".join(a for a in "thqpda" if a in rules.sizes or a == "a")
    say()
    say("Preflop: each cell is how often this hand class takes the action (%), · means never. Pairs on the diagonal, suited top right, offsuit bottom left.")
    for history, actions, title in (("", raises, "Small blind's first action: raise (incl. all-in)"), ("", "f", "Small blind's first action: fold"),
                                    ("p", raises, "Big blind facing the small blind's raise to 3 bb: re-raise (incl. all-in)"),
                                    ("p", "f", "Big blind facing the small blind's raise to 3 bb: fold")):
        if history and "p" not in rules.sizes:
            continue
        say()
        say(f"  {title}")
        _grid(say, preflop_grid(player, history, actions))


# ---- Command line ----

def main(argv=None, out=None) -> None:
    import argparse
    import shutil
    import sys

    from ..blueprint.abstraction import default_pool_path

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep train", description="A proper Deep CFR training run on hold'em (cards not bucketed): save models, measure the curve")
    parser.add_argument("minutes", nargs="?", type=float, metavar="MINUTES", help="train this many more minutes (resuming); omit to just show results")
    parser.add_argument("--fresh", action="store_true", help="throw away earlier training and start over")
    parser.add_argument("--curve", nargs="?", const=20_000, type=int, metavar="HANDS",
                        help="hands every snapshot plays against random play and against the tabular AI (default 20,000)")
    parser.add_argument("--exploit", nargs="?", const=100_000, type=int, metavar="ITERATIONS",
                        help="train an exploiter against the latest model (default 100,000 iterations) and see how much it wins per hand")
    parser.add_argument("--deals", type=int, default=20_000, metavar="HANDS", help="hands played after --exploit training (default 20,000)")
    parser.add_argument("--sizes", default="p", help="allowed bet sizes (default p, same as the shipped tabular AI)")
    parser.add_argument("--cap", type=int, default=3, help="max sized bets / raises per street (default 3)")
    parser.add_argument("--traversals", type=int, metavar="N", help=f"traversals per player per iteration (default {SETTINGS['traversals']})")
    parser.add_argument("--steps", type=int, metavar="STEPS", help=f"from-scratch steps per regret-network training (default {SETTINGS['steps']})")
    parser.add_argument("--policy-steps", type=int, metavar="STEPS", help=f"policy-network steps per snapshot (default {SETTINGS['policy_steps']})")
    parser.add_argument("--policy-batch", type=int, metavar="N", help=f"samples per policy-network step (default {SETTINGS['policy_batch']})")
    parser.add_argument("--capacity", type=int, metavar="N", help=f"max samples kept per sample pool (default {SETTINGS['capacity']})")
    parser.add_argument("--workers", type=int, default=None, metavar="N", help="processes used for the curve and for training exploiters")
    parser.add_argument("--pool", type=Path, default=None, help="deal pool file (default data/deal_pool.bin)")
    parser.add_argument("--dir", type=Path, default=None, help="directory models are kept under (default data/models/)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    chosen = {name: value for name in SETTINGS if (value := getattr(args, name)) is not None}
    numbers = [*chosen.values(), *(v for v in (args.curve, args.exploit, args.deals, args.workers) if v is not None)]
    if any(v < 1 for v in numbers) or (args.minutes is not None and args.minutes <= 0):
        parser.error("minutes must be greater than 0; traversals, steps, hands, iterations and workers must each be at least 1")
    torch.set_num_threads(1)   # the network is small; more threads only slow it down
    folder = default_dir(rules, args.dir)
    pool_path = args.pool or default_pool_path()

    if args.minutes is not None:
        reader = load_reader(reader_path(args.dir))
        if reader is None:
            parser.error(f"No pre-trained card reader yet ({reader_path(args.dir)}). Run first: pnpm poker:deep holdem --reader")
        if args.fresh and folder.exists():
            shutil.rmtree(folder)
        trainer = Trainer(rules, folder, reader, args.seed, **chosen)
        resumed = trainer.resume()
        blank = trainer.solver._blank()
        say(f"Training run: {trainer.solver.game.title}.")
        say(f"Network: {parameters(blank):,} parameters; the card reader is pre-trained and frozen, {trainable(blank):,} to train.")
        s = trainer.settings
        say(f"Each iteration: {s['traversals']:,} traversals per player, regret network trained from scratch for {s['steps']:,} steps; "
            f"at a snapshot the policy network trains {s['policy_steps']:,} steps of {s['policy_batch']:,} samples each.")
        say((f"Resuming (already trained {_clock(trainer.elapsed)}, {trainer.solver.iterations} iterations)" if resumed
             else "Starting from scratch") + f"; training {args.minutes:g} more minutes this time.")
        say()
        trainer.train(60 * args.minutes, say)
        say()
        say(f"Model saved to {folder / 'policy.pt'}")
        say("Measure the curve: pnpm poker:deep train --curve      See what it learned: pnpm poker:deep train")
        return
    if not (folder / "policy.pt").exists():
        say(f"This scheme has not been trained yet ({folder}). Run first: pnpm poker:deep train MINUTES")
        return
    if args.curve is not None or args.exploit is not None:
        if not pool_path.exists():
            parser.error(f"No deal pool: {pool_path} (run pnpm poker:buckets --build 400000 first)")
        if args.curve is not None:
            curve(rules, folder, pool_path, args.curve, args.seed, args.workers, say)
            show_curve(folder, say)
        if args.exploit is not None:
            exploit(rules, folder, pool_path, args.exploit, args.deals, args.seed, args.workers, say)
            show_exploit(folder, say)
        return
    show(rules, folder, say)


if __name__ == "__main__":
    main()
