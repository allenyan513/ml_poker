"""A minimal Deep CFR: the regret table becomes a neural network. Kuhn and Leduc first, because exploitability can be measured there.

Compared with toy/mccfr.py, the sampling is exactly the same (sample one deal, sample one opponent action,
try every action of your own), and so is the regret maths. The only thing that changes is where regrets are kept:

    Table version: one cell per infoset; each computed regret is added to it. With too many infosets to store (hold'em) it stops working.
    Network version: a computed regret does not go into a table; it becomes a sample (infoset -> regret of each action)
            in a sample pool. After each iteration a network is trained to fit the pool. Next iteration asks the network for regrets.

What the network learns is "the average regret of each action at this infoset", which is the table's number
divided by the iteration count; regret matching only looks at ratios, so the result is the same. The gain is
that a network generalises: for an infoset it has never seen, if it resembles ones it has seen, it still gives sensible regrets.

What we want in the end is the average strategy over all iterations (as in the table version). Same recipe:
each iteration's strategy is also stored as samples in another pool, and after training a "policy network" is trained to fit it.

In line with the paper (Brown et al., 2019): external sampling, reservoir sample pools, samples weighted by iteration (later iterations count more),
regret network trained from scratch every iteration, the highest-regret action when nothing is regretted. Depends only on the toy/base.py interface.

The last two, plus a learning rate that shrinks step by step, were measured to be necessary (numbers in docs/phase-4-deep-cfr.md). All three tackle one problem:
the network's regrets have errors, and near the optimum every action's regret is close to 0, so a tiny error changes the strategy.

    uv run --group ml deep kuhn --train         # train and save the strategy
    uv run --group ml deep leduc --train 300    # choose the number of iterations
    uv run --group ml deep leduc                # see what it learned, next to the table version
    uv run --group ml deep pushfold --train     # step 3: push/fold, the network reads the two real cards (see pushfold.py)
    uv run --group ml deep holdem --speed       # step 4: how hold'em infosets are fed to the network, and speed (see game.py)
    uv run --group ml deep train 16             # step 5: a proper 16-minute training run on hold'em (see train.py)
    uv run --group ml deep arena                # step 6: the network at the real table, vs rule-based bots and the tabular AI (see bot.py)
    uv run --group ml deep play                 # step 6: play the network heads-up yourself
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch
from torch import nn

from ..toy.base import CHANCE, Strategy, draw, infosets, sample


SWEEP = 1000  # at most this many traversals per batch when batching (more only uses more memory)


class KeyEncoder:
    """Infoset name -> one row of 0/1 for the network to read.

    The name is "cards:actions", e.g. Leduc's "KQ:bc/x". Split it by position: what the 1st card is, what the
    2nd card is, what the 1st action is... Each position has a group of cells; the cell for its character is set to 1.
    Two infosets with the same cards, or the same first few actions, share part of their input. That is how the network generalises.
    """

    def __init__(self, game):
        sets = infosets(game)
        self.keys = sorted(sets)
        self.actions = tuple(sorted({a for _, acts in sets.values() for a in acts}))  # which action each output cell is
        self.slots: dict[tuple[int, int, str], int] = {}  # (card or action, position, character) -> cell index
        for key in self.keys:
            for slot in self._parts(key):
                self.slots.setdefault(slot, len(self.slots))
        self.width = len(self.slots)
        self._rows: dict[str, np.ndarray] = {}

    @staticmethod
    def _parts(key: str):
        seen, _, history = key.partition(":")
        return [(0, i, ch) for i, ch in enumerate(seen)] + [(1, i, ch) for i, ch in enumerate(history)]

    def encode(self, key: str) -> np.ndarray:
        row = self._rows.get(key)
        if row is None:
            row = self._rows[key] = np.zeros(self.width, dtype=np.float32)
            for slot in self._parts(key):
                row[self.slots[slot]] = 1.0
        return row


class Memory:
    """Sample pool. Each sample: one input row, a target value per action, which actions are legal, and the iteration it came from.

    Once full, a new sample replaces a random old one (reservoir sampling): however many samples have been
    seen in total, what stays in the pool is always a fair sample of them, from early and late iterations alike.
    """

    def __init__(self, capacity: int, width: int, actions: int, rng: random.Random):
        self.x = np.zeros((capacity, width), dtype=np.float32)
        self.y = np.zeros((capacity, actions), dtype=np.float32)
        self.legal = np.zeros((capacity, actions), dtype=np.float32)
        self.t = np.zeros(capacity, dtype=np.float32)
        self.size = 0  # how many are in the pool now
        self.seen = 0  # how many have been seen in total
        self.rng = rng

    def add(self, x, slots, values, t: int) -> None:
        self.seen += 1
        if self.size < len(self.t):
            i = self.size
            self.size += 1
        else:
            i = self.rng.randrange(self.seen)
            if i >= len(self.t):
                return  # this new sample was not picked; it does not enter the pool
            self.y[i] = 0.0
            self.legal[i] = 0.0
        self.x[i] = x
        self.y[i, slots] = values
        self.legal[i, slots] = 1.0
        self.t[i] = t

    def state(self) -> dict:
        """For saving: only the filled part is stored."""
        n = self.size
        return {"x": self.x[:n].copy(), "y": self.y[:n].copy(), "legal": self.legal[:n].copy(),
                "t": self.t[:n].copy(), "seen": self.seen}

    def restore(self, state: dict) -> None:
        n = self.size = len(state["t"])
        self.x[:n], self.y[:n], self.legal[:n], self.t[:n] = state["x"], state["y"], state["legal"], state["t"]
        self.seen = state["seen"]


def network(inputs: int, outputs: int, width: int = 64) -> nn.Module:
    """Takes an infoset, outputs one number per action. Two hidden layers."""
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, outputs))


def match(regret) -> list[float]:
    """Regrets -> strategy: look only at positive regrets and split in proportion. Differs from the table version's regret matching in one last rule:

    when nothing is regretted, the table version plays uniformly; here only the highest-regret action is played (as in the paper).
    Why: the network's output always has a little error. Near 0, a regret of -0.01 or +0.01 makes no real difference,
    yet the "play uniformly" rule would give completely different strategies; with "play the highest", small errors cause only small changes.
    """
    positive = [r if r > 0 else 0.0 for r in regret]
    total = sum(positive)
    if total > 0:
        return [r / total for r in positive]
    best = max(range(len(regret)), key=regret.__getitem__)
    return [1.0 if i == best else 0.0 for i in range(len(regret))]


def fit(net, memory: Memory, steps: int, batch: int, lr: float, generator, strategy: bool = False):
    """Train the network net to fit the sample pool; this is the training loop from step 1.

    With strategy=True it learns a strategy: the output goes through softmax, so the action probabilities sum to 1.
    The learning rate falls linearly from lr to near 0: big steps and fast learning at first, small steps and a steady finish.
    Regret samples are very noisy; with steps that stay big, the network would wobble along with the last few batches.
    """
    n = memory.size
    x, y = torch.from_numpy(memory.x[:n]), torch.from_numpy(memory.y[:n])
    legal = torch.from_numpy(memory.legal[:n])
    weight = torch.from_numpy(memory.t[:n])
    weight = weight / weight.mean()  # a sample from iteration t has weight t: later iterations count more
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)  # frozen parts are not trained
    slower = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.02, steps)
    net.train()
    for _ in range(steps):
        pick = torch.randint(0, n, (batch,), generator=generator)
        out = net(x[pick])
        if strategy:
            out = torch.softmax(out.masked_fill(legal[pick] == 0, -1e9), dim=1)
        miss = (out - y[pick]) * legal[pick]             # illegal actions do not count
        loss = (weight[pick] * (miss ** 2).sum(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        slower.step()
    return net.eval()


class DeepCFR:
    def __init__(self, game, encoder=None, traversals: int = 300, width: int = 64, steps: int = 1000,
                 batch: int = 512, lr: float = 3e-3, capacity: int = 200_000, seed: int | None = None,
                 batched: bool = False):
        self.game = game
        self.encoder = encoder or KeyEncoder(game)
        self.traversals = traversals  # traversals per iteration, per player
        self.batched = batched        # True: many traversals walk together and ask the network in batches (see _sweep)
        self.width, self.steps, self.batch, self.lr = width, steps, batch, lr
        self.rng = random.Random(seed)
        self.generator = torch.Generator()
        if seed is not None:
            torch.manual_seed(seed)
            self.generator.manual_seed(seed)
        self.slot = {a: i for i, a in enumerate(self.encoder.actions)}
        size = self.encoder.width, len(self.slot)
        self.regrets = [Memory(capacity, *size, self.rng) for _ in (0, 1)]  # regret sample pools, one per player
        self.played = Memory(capacity, *size, self.rng)                     # sample pool of each iteration's strategy
        self.nets: list[nn.Module | None] = [None, None]                    # regret networks. None = not trained yet, play uniformly
        self.iterations = 0
        self.nodes = 0
        self.clock = [0.0, 0.0]  # where the time goes: seconds spent on traversals, seconds training regret networks
        self._now: dict[str, list[float]] = {}  # this iteration's strategy per infoset (no need to ask again while the network is unchanged)

    def step(self) -> None:
        """One iteration: each player takes a turn as the learner, runs many traversals, then retrains their own regret network."""
        t = self.iterations + 1
        for me in (0, 1):
            started = time.perf_counter()
            if self.batched:
                for start in range(0, self.traversals, SWEEP):
                    self._sweep(me, t, min(SWEEP, self.traversals - start))
            else:
                for _ in range(self.traversals):
                    self._walk(self.game.root(), me, t)
            walked = time.perf_counter()
            # Every iteration trains a brand-new network (as in the paper) instead of continuing from the last one:
            # that way each iteration's errors are unrelated and average out; continuing would carry the same bias along
            self.nets[me] = fit(self._blank(), self.regrets[me], self.steps, self.batch, self.lr, self.generator)
            self._now = {}
            self.clock[0] += walked - started
            self.clock[1] += time.perf_counter() - walked
        self.iterations = t

    def state(self) -> dict:
        """Training state: three sample pools, two regret networks, the random-number state. Once saved, training can resume exactly (see restore)."""
        return {"iterations": self.iterations, "nodes": self.nodes, "clock": list(self.clock),
                "regrets": [m.state() for m in self.regrets], "played": self.played.state(),
                "nets": [None if net is None else net.state_dict() for net in self.nets],
                "rng": self.rng.getstate(), "generator": self.generator.get_state(), "torch": torch.get_rng_state()}

    def restore(self, state: dict) -> None:
        self.iterations, self.nodes, self.clock = state["iterations"], state["nodes"], list(state["clock"])
        for memory, saved in zip((*self.regrets, self.played), (*state["regrets"], state["played"])):
            memory.restore(saved)
        for p, weights in enumerate(state["nets"]):
            self.nets[p] = None
            if weights is not None:
                self.nets[p] = self._blank().eval()
                self.nets[p].load_state_dict(weights)
        self.rng.setstate(state["rng"])
        self.generator.set_state(state["generator"])
        torch.set_rng_state(state["torch"])
        self._now = {}

    def _blank(self):
        """A brand-new network. The encoder may bring its own (e.g. one that turns cards into vectors); otherwise a plain two-layer network."""
        if hasattr(self.encoder, "network"):
            return self.encoder.network(len(self.slot), self.width)
        return network(self.encoder.width, len(self.slot), self.width)

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def current(self, p: int, key: str, acts) -> list[float]:
        """This iteration's strategy at infoset key: ask the regret network, then do regret matching."""
        probs = self._now.get(key)
        if probs is None:
            net = self.nets[p]
            if net is None:
                probs = [1 / len(acts)] * len(acts)
            else:
                with torch.no_grad():
                    out = net(torch.from_numpy(self.encoder.encode(key))[None])[0].tolist()
                probs = match([out[self.slot[a]] for a in acts])
            self._now[key] = probs
        return probs

    def _walk(self, s, me: int, t: int) -> float:
        """The same walk as _walk in toy/mccfr.py. The only differences are the two places that store samples."""
        game = self.game
        self.nodes += 1
        if game.is_over(s):
            return game.payoff(s)[me]
        p = game.player(s)
        if p == CHANCE:  # deal: sample just one
            return self._walk(game.next(s, draw(game, s, self.rng)), me, t)

        key = game.infoset(s)
        acts = game.actions(s)
        probs = self.current(p, key, acts)
        slots = [self.slot[a] for a in acts]

        if p != me:  # opponent: store this iteration's strategy as a sample, then sample just one action
            self.played.add(self.encoder.encode(key), slots, probs, t)
            return self._walk(game.next(s, sample(list(zip(acts, probs)), self.rng)), me, t)

        # Self: walk every action, compute regrets, store them as a sample (the table version does regret[a] += ... here)
        gain = [self._walk(game.next(s, a), me, t) for a in acts]
        node = sum(pr * g for pr, g in zip(probs, gain))
        self.regrets[me].add(self.encoder.encode(key), slots, [g - node for g in gain], t)
        return node

    def _sweep(self, me: int, t: int, count: int) -> None:
        """count traversals walked together. The result is the same as running _walk count times; only the way the network is asked differs.

        _walk asks the network separately at every infoset, tens of microseconds each time, dozens of times slower than a table lookup.
        A network computes 1000 rows hardly slower than 1 row, so here we go down level by level:
        all opponent-to-act states on one level are gathered into a batch, the network is asked once, each samples an action, then the next level.
        At our own infosets the strategy is only needed at the end, to compute regrets, so they are all asked in one batch after the walk.

        Places waiting for a value are tracked as (which of our infosets, which of its actions): opponent states are
        just passed through, handing that destination on to the sampled successor; at a terminal, the payoff is filled in there.
        """
        game, rng, encode = self.game, self.rng, self.encoder.encode
        root = game.root()
        frontier = [(root, -1, 0)] * count          # (state, which infoset the value goes back to, which of its actions)
        rows, slots, gains, back = [], [], [], []   # our infosets: input row, legal actions, payoff per action, where our own value goes back to
        while frontier:
            waiting, following = [], []
            for s, parent, pos in frontier:
                self.nodes += 1
                while game.player(s) == CHANCE and not game.is_over(s):   # deal: sample just one
                    s = game.next(s, draw(game, s, rng))
                    self.nodes += 1
                if game.is_over(s):
                    if parent >= 0:
                        gains[parent][pos] = game.payoff(s)[me]
                elif game.player(s) == me:           # self: every action must be walked
                    acts = game.actions(s)
                    rows.append(encode(game.infoset(s)))
                    slots.append([self.slot[a] for a in acts])
                    gains.append([0.0] * len(acts))
                    back.append((parent, pos))
                    here = len(rows) - 1
                    following.extend((game.next(s, a), here, i) for i, a in enumerate(acts))
                else:                                # opponent: gather for now
                    waiting.append((s, parent, pos))
            if waiting:
                keys = [encode(game.infoset(s)) for s, _, _ in waiting]
                acts = [game.actions(s) for s, _, _ in waiting]
                asked = [[self.slot[a] for a in group] for group in acts]
                for (s, parent, pos), x, group, where, probs in zip(waiting, keys, acts, asked,
                                                                    self._ask(1 - me, keys, asked)):
                    self.played.add(x, where, probs, t)
                    following.append((game.next(s, sample(list(zip(group, probs)), rng)), parent, pos))
            frontier = following
        if not rows:
            return
        # Back up: infosets reached later sit later in the list, so go in reverse; each one's value is computed, then handed to its parent
        for i, probs in zip(range(len(rows) - 1, -1, -1), reversed(self._ask(me, rows, slots))):
            node = sum(pr * g for pr, g in zip(probs, gains[i]))
            self.regrets[me].add(rows[i], slots[i], [g - node for g in gains[i]], t)
            parent, pos = back[i]
            if parent >= 0:
                gains[parent][pos] = node

    def _ask(self, p: int, rows, slots) -> list[list[float]]:
        """This iteration's strategy at a batch of infosets: ask the regret network once, then do regret matching for each."""
        net = self.nets[p]
        if net is None:
            return [[1 / len(where)] * len(where) for where in slots]
        with torch.no_grad():
            out = net(torch.from_numpy(np.stack(rows))).tolist()
        return [match([row[i] for i in where]) for row, where in zip(out, slots)]

    def average_net(self, steps: int | None = None, batch: int | None = None):
        """The average strategy over all iterations, as a network: train the policy network to fit the strategy sample pool.

        Trained only once, at the end, so it trains longer (10x the regret network's steps by default); batch is samples per step.
        """
        self.policy = fit(self._blank(), self.played, steps or 10 * self.steps, batch or self.batch, self.lr,
                          self.generator, strategy=True)
        return self.policy

    def average(self, steps: int | None = None) -> Strategy:
        """The average strategy written out as a strategy table: ask about every infoset. Only for small games whose infosets can be listed."""
        sets = infosets(self.game)
        return self.ask(self.average_net(steps), {key: acts for key, (_, acts) in sets.items()})

    def ask(self, policy, spots: dict[str, tuple[str, ...]]) -> Strategy:
        """Ask the policy network about a batch of infosets (name -> legal actions)."""
        keys = list(spots)
        with torch.no_grad():
            out = policy(torch.from_numpy(np.stack([self.encoder.encode(k) for k in keys])))
        strategy = {}
        for key, row in zip(keys, out):
            acts = spots[key]
            probs = torch.softmax(row[[self.slot[a] for a in acts]], dim=0).tolist()
            strategy[key] = dict(zip(acts, probs))
        return strategy


# ---- Command line ----

def checkpoints(total: int) -> list[int]:
    """Which iterations to pause at mid-training for a measurement: 10, 30, 100, 300... and the last one."""
    marks, n = [], 10
    while n < total:
        marks.append(n)
        if 3 * n < total:
            marks.append(3 * n)
        n *= 10
    return marks + [total]


def parameters(net) -> int:
    return sum(p.numel() for p in net.parameters())


def train(game, iterations: int, path, say, seed=None, **settings) -> dict:
    import json
    import time

    from ..toy.base import expected_value, uniform
    from ..toy.exploit import exploitability
    from ..toy.mccfr import MCCFR
    from ..toy.play import _pad

    solver = DeepCFR(game, seed=seed, **settings)
    encoder = solver.encoder
    cells = sum(len(acts) for _, acts in infosets(game).values())
    size = parameters(network(encoder.width, len(encoder.actions), solver.width))
    say(f"Training {game.title} with Deep CFR: {iterations} iterations. Each iteration, both players run {solver.traversals} traversals, "
        "store the computed regrets in a sample pool, then train the regret network.")
    say(f"Network: input of {encoder.width} 0/1 cells, output of {len(encoder.actions)} actions, {size} parameters. "
        f"This game has {len(encoder.keys)} infosets; the table version only stores {cells} numbers.")
    say(f"Exploitability: the closer to 0 the better; random play is {exploitability(game, uniform(game)):.3f}; {game.value_note}.")
    say()
    say(f"  {_pad('Iter', 8)}{_pad('Time', 12)}{_pad('Regret samples', 16)}{_pad('Exploitability', 16)}First player avg per hand")
    spent = 0.0  # training time only; excludes mid-run policy-network training and exploitability measurements
    history = []
    for mark in checkpoints(iterations):
        started = time.perf_counter()
        solver.run(mark - solver.iterations)
        spent += time.perf_counter() - started
        avg = solver.average()
        history.append([mark, exploitability(game, avg), expected_value(game, avg)[0], spent])
        say(f"  {mark:<8}{_pad(f'{spent:.1f} s', 12)}{solver.regrets[0].seen + solver.regrets[1].seen:<16}"
            f"{history[-1][1]:<16.5f}{history[-1][2]:+.5f}")

    # For comparison: tabular sampled CFR with the same number of traversals
    walks = iterations * solver.traversals
    started = time.perf_counter()
    table = MCCFR(game, seed)
    table.run(walks)
    table_seconds = time.perf_counter() - started
    table_cost = exploitability(game, {**uniform(game), **table.average()})
    saved = {"game": game.name, "algo": "deep", "iterations": iterations, "traversals": solver.traversals,
             "steps": solver.steps,
             "exploitability": history[-1][1], "history": history, "seconds": spent, "parameters": size,
             "table": {"walks": walks, "exploitability": table_cost, "seconds": table_seconds}, "strategy": avg}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    say()
    say(f"For comparison: tabular sampled CFR with the same {walks} traversals: exploitability {table_cost:.5f}, in {table_seconds:.1f} s.")
    say(f"Training took {spent:.1f} s. The learned strategy was saved to {path}")
    say(f"See what it learned: pnpm poker:deep {game.name}    Play a game against it: pnpm poker:{game.name} --opponent cfr --algo deep")
    return saved


def show(game, saved: dict, say, everything: bool = False) -> None:
    from ..toy import play
    from ..toy.base import uniform
    from ..toy.exploit import exploitability

    table = saved["table"]
    say(f"Deep CFR next to the table version on {game.title} (lower exploitability is better):")
    say()
    pad = play._pad
    walks = f"{saved['iterations']} iterations × {saved['traversals']} traversals per player"
    say(f"  {pad('', 22)}{pad('Training', 46)}{pad('Exploitability', 16)}Time")
    say(f"  {pad('Random', 22)}{pad('', 46)}{exploitability(game, uniform(game)):<16.4f}")
    say(f"  {pad('Deep CFR (network)', 22)}{pad(walks, 46)}{saved['exploitability']:<16.4f}{saved['seconds']:.0f} s")
    same = f"the same {table['walks']} traversals"
    say(f"  {pad('Sampled CFR (table)', 22)}{pad(same, 46)}{table['exploitability']:<16.4f}{table['seconds']:.1f} s")
    say(f"  The network has {saved['parameters']} parameters; the table version only stores "
        f"{sum(len(probs) for probs in saved['strategy'].values())} numbers.")
    say()
    say("On small games the network version is slower and less accurate than the table: this step only confirms that replacing the table with a network works.")
    say("A network pays off when the table no longer fits; that comes in the later steps.")
    say()
    play.show(game, saved, say, everything)


def main(argv=None, out=None) -> None:
    import argparse
    import json
    import sys
    from pathlib import Path

    from ..toy import play

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["pushfold"]:  # step 3: the network reads the two real cards; has its own set of options
        from . import pushfold
        return pushfold.main(argv[1:], out)
    if argv[:1] == ["holdem"]:    # step 4: how hold'em infosets are fed to the network, and speed
        from . import game as holdem
        return holdem.main(argv[1:], out)
    if argv[:1] == ["train"]:     # step 5: a proper training run on hold'em, saving models and drawing curves
        from . import train as formal
        return formal.main(argv[1:], out)
    if argv[:1] == ["arena"]:     # step 6: the network at the real table, against rule-based bots and the tabular AI
        from .. import arena
        return arena.main(argv[1:], out, hero="net", vs="c,t,l,bp")
    if argv[:1] == ["play"]:      # step 6: play the network heads-up yourself
        from .. import cli
        return cli.main(["--bots", "n", *argv[1:]], out=out)
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep", description="A minimal Deep CFR: a neural network replaces the regret table on small games. "
                                     "Also: deep pushfold (push/fold, the network reads the two real cards), deep holdem "
                                     "(how hold'em infosets are fed to the network, and speed), deep train (a proper training run on hold'em), "
                                     "deep arena (the network plays at the real table) and deep play (you against the network heads-up); "
                                     "each has its own --help")
    parser.add_argument("game", nargs="?", default="kuhn", choices=("kuhn", "leduc"))
    parser.add_argument("--train", nargs="?", const=0, type=int, metavar="ITERATIONS", help="train and save the strategy")
    parser.add_argument("--traversals", type=int, metavar="N", help="traversals per iteration, per player")
    parser.add_argument("--steps", type=int, metavar="STEPS", help="steps per regret-network training (more is more accurate and slower)")
    parser.add_argument("--all", action="store_true", help="list everything even when there are many infosets")
    parser.add_argument("--strategy-file", help="where the strategy is saved (default data/strategies/<game>-deep.json)")
    parser.add_argument("--seed", type=int, help="fix the random seed")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    game = play.GAMES[args.game]()
    path = Path(args.strategy_file) if args.strategy_file else play._default_dir() / f"{game.name}-deep.json"
    defaults = DEFAULTS[game.name]
    if args.train is not None:
        if args.train < 0 or any(v is not None and v < 1 for v in (args.traversals, args.steps)):
            parser.error("iterations, traversals and training steps must each be at least 1")
        torch.set_num_threads(1)  # the network is tiny; more threads only slow it down
        train(game, args.train or defaults["iterations"], path, say, args.seed,
              traversals=args.traversals or defaults["traversals"], steps=args.steps or defaults["steps"])
        return
    if not path.exists():
        parser.error(f"No trained strategy yet ({path}). Run first: pnpm poker:deep {game.name} --train")
    show(game, json.loads(path.read_text(encoding="utf-8")), say, args.all)


# Default training size per game: iterations, traversals per player per iteration, steps per regret-network training
DEFAULTS = {"kuhn": {"iterations": 300, "traversals": 100, "steps": 300},
            "leduc": {"iterations": 300, "traversals": 300, "steps": 1000}}

if __name__ == "__main__":
    main()
