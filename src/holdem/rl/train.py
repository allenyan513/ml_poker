"""Reinforcement learning on the table environment (holdem/env.py), built one step at a time.

Step 2, the policy. A policy is the thing that looks at a state and picks an action. Here it is a neural network,
the same one as the Pro AI (HoldemNet): state in, one score per action cell out; the scores of the legal cells become
probabilities, and the action is drawn from them.

Step 3, experience. collect() lets the policy play hands and writes down every decision it made: what it saw, what
it was allowed to do, what it did, and how the hand ended. That record is all a learning rule gets to look at.

Step 7, PPO. The plain rule may use a batch once: after one change the network is no longer the one that played
those hands. PPO reuses the batch for many small updates and stays honest by a limit: no action's probability may be
credited beyond 20% above or below what it was when the hands were played. It also pays a small bonus for staying
undecided (entropy), so the network does not stop trying things too early.

Step 6, speed. Training opponents are the Pro AI computed with PyTorch (fast_pros) instead of plain Python, and
Collector plays the hands on every core: 165 -> 5,700 hands a second.

Step 5, the critic. A second network that does not play: it looks at a state and guesses how the hand will end
on average from there ("this spot is worth +3 bb"). The learning rule then asks "did the hand end better than the
critic expected from this spot" instead of "better than the average hand", so being dealt good or bad cards no longer
counts for or against the action.

Step 4, the first learning rule: the plain policy gradient (REINFORCE). After a batch of hands, make every action
that was followed by a better-than-average result a little more likely, and every action followed by a worse one a
little less likely. One small change to the network per batch, then play again with the changed network.

    uv run --group ml python -m holdem.rl.train              # step 2: a fresh network and a copy of the Pro AI against Pro AIs
    uv run --group ml python -m holdem.rl.train collect      # step 3: what one batch of experience looks like
    uv run --group ml python -m holdem.rl.train learn fresh  # step 4: a blank network learning against Pro AIs
    uv run --group ml python -m holdem.rl.train learn pro    # step 4: the same rule starting from the Pro AI
    uv run --group ml python -m holdem.rl.train critic       # step 5: what the critic learns and how much luck it removes
    uv run --group ml python -m holdem.rl.train learn fresh critic     # step 5: step 4's runs with the critic
    uv run --group ml python -m holdem.rl.train learn pro big          # step 6: 40,000 hands per batch on every core
    uv run --group ml python -m holdem.rl.train learn pro big ppo      # step 7: the same with PPO
    uv run --group ml python -m holdem.rl.train probe v1 probe-v1-a 1  # keep a student that studied only v1, to seat it later as rl:probe-v1-a
    uv run --group ml python -m holdem.rl.train depths pro v1          # the same models at 15, 40, 100, 250 big blinds and at mixed stacks
    uv run --group ml python -m holdem.rl.train rounds v1 3            # three rounds of train, save, probe; the pool grows by two each round
    uv run --group ml python -m holdem.rl.train long v8 4              # rounds measured with the panel as they go; `curve` prints the points
    uv run --group ml python -m holdem.rl.train report pro v1          # the two numbers a model is judged by: exam and probe
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing
import os
import re
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from ..bots import Bot
from ..clone.bot import NUMBERS, OUTPUTS, allowed, encode, realize
from .env import Table, pros
from .notes import PROFILE
from ..clone.train import CloneBot, load, model_path
from ..nets.reader import HoldemNet, load_reader, sized
from ..nets.strength import default_dir as models_dir


class Policy:
    """A network that plays: probs(states, masks) for a batch of decisions, act(state, mask) for one at the table."""

    record: dict = {}                    # how a saved policy was made (see save); empty for one never saved

    def __init__(self, net: nn.Module, seed: int | None = None):
        self.net = net
        self.dice = torch.Generator().manual_seed(seed if seed is not None else random.randrange(2 ** 31))

    @classmethod
    def fresh(cls, seed: int = 1, width: int = 128, dim: int = 32) -> "Policy":
        """A network with random weights: it has the Pro AI's shape and knows nothing."""
        torch.manual_seed(seed)
        return cls(HoldemNet(OUTPUTS, NUMBERS, width, dim), seed)

    @classmethod
    def from_pro(cls, seed: int = 1, path: Path | None = None) -> "Policy":
        """A copy of the trained Pro AI's network (data/models/clone/pros.pt) as the starting point."""
        path = path or model_path("pros")
        if not path.exists():
            raise FileNotFoundError(f"No model file: {path}. Train it first (5 seconds): pnpm poker:clone --train")
        return cls(copy.deepcopy(load(path)[1]), seed)

    def save(self, name: str, record: dict | None = None, overwrite: bool = False, folder: Path | None = None) -> Path:
        """Write the network to data/models/rl/<name>.pt (self-contained), with its record: where it came from, what it
        trained against, how it scored. A name is used once: saving over a model needs overwrite=True."""
        path = (folder or models_dir()) / "rl" / f"{name}.pt"
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists already. Pick another name; a trained model is not overwritten silently.")
        path.parent.mkdir(parents=True, exist_ok=True)
        net = self.net
        self.record = dict(record or self.record)
        torch.save({**net.size, "inputs": net.inputs, "state": net.state_dict(), "record": self.record}, path)
        return path

    @classmethod
    def load(cls, name: str, seed: int | None = None, folder: Path | None = None) -> "Policy":
        path = (folder or models_dir()) / "rl" / f"{name}.pt"
        if not path.exists():
            raise FileNotFoundError(f"No model file: {path}. Train it first: python -m holdem.rl.train learn pro big ppo")
        saved = torch.load(path, weights_only=True)
        net = HoldemNet(OUTPUTS, saved.get("inputs", NUMBERS), **sized(saved))
        net.load_state_dict(saved["state"])
        policy = cls(net.eval(), seed)
        policy.record = saved.get("record", {})
        return policy

    @property
    def profiled(self) -> bool:
        """Does the network read the notebook's numbers after the usual ones (see widen)?"""
        return self.net.inputs > NUMBERS

    def widen(self) -> "Policy":
        """The same policy with PROFILE more inputs for what the notebook says about the opponents (notes.profile).
        The new inputs start with weight zero, so it plays exactly as before until training moves them."""
        old = self.net
        net = HoldemNet(OUTPUTS, NUMBERS + PROFILE, **old.size)
        state = old.state_dict()
        first = state["bets.0.weight"]
        state["bets.0.weight"] = torch.cat([first, torch.zeros(first.shape[0], PROFILE)], 1)
        net.load_state_dict(state)
        self.net = net.eval()
        return self

    def probs(self, states: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """One row of action probabilities per state. Illegal cells get 0. Gradients flow, so this is what learns later."""
        scores = self.net(states).masked_fill(~masks, -1e9)
        return torch.softmax(scores, 1)

    def act(self, state: list[float], mask: list[bool]) -> int:
        """Pick one action for one state: draw it from the probabilities (not always the likeliest one)."""
        with torch.no_grad():
            p = self.probs(torch.tensor([state], dtype=torch.float32), torch.tensor([mask]))[0]
        return int(torch.multinomial(p, 1, generator=self.dice))


class RLBot:
    """A trained policy at a real table: the same act(view) as every other bot, so the arenas can seat it."""

    name = "RL"
    _loaded: dict = {}

    def __init__(self, policy: Policy, seed=None):
        self.policy, self.rng = policy, random.Random(seed)

    @classmethod
    def load(cls, name: str, seed=None) -> "RLBot":
        if name not in cls._loaded:
            torch.set_num_threads(1)
            cls._loaded[name] = Policy.load(name).net
        return cls(Policy(cls._loaded[name], random.Random(seed).randrange(2 ** 31)), seed)

    def act(self, view):
        state = encode(view)
        if self.policy.profiled:             # as a bot it keeps no notebook yet: it plays as if it knew nobody
            state += [0.0] * PROFILE
        return realize(view, self.policy.act(state, allowed(view)), self.rng)


def fast_pros(rng: random.Random):
    """The Pro AI as an opponent, computed with PyTorch: the same probabilities as env.pros (the shipped plain-Python
    one), about twelve times faster per decision. Training uses this one."""
    return CloneBot.load("pros", rng.random())


def models(folder: Path | None = None) -> dict:
    """Every saved policy: {name: record}, the numbered line (v1, v2 ...) first and in order."""
    found = {}
    for path in ((folder or models_dir()) / "rl").glob("*.pt"):
        found[path.stem] = torch.load(path, weights_only=True).get("record", {})
    numbered = lambda name: (0, int(name[1:])) if re.fullmatch(r"v\d+", name) else (1, 0)
    return dict(sorted(found.items(), key=lambda kv: (numbered(kv[0]), kv[0])))


def next_version(folder: Path | None = None) -> str:
    """The next free name of the numbered line: v1, v2 ..."""
    taken = [int(name[1:]) for name in models(folder) if re.fullmatch(r"v\d+", name)]
    return f"v{max(taken, default=0) + 1}"


def show_models(say=print, folder: Path | None = None) -> None:
    for name, record in models(folder).items():
        if not record:
            say(f"{name:14s} (no record: saved before models carried one)")
            continue
        say(f"{name:14s} from {record.get('parent', '?'):10s} against {record.get('opponents', '?'):16s} "
            f"{record.get('batches', '?')} x {record.get('hands', '?'):,} hands, {record.get('rule', '?')}, {record.get('date', '?')}")
        if record.get("exam"):
            say(" " * 15 + "  ".join(f"{k}: {won:+.0f} ±{se:.0f}" for k, (won, se) in record["exam"].items()))
        if record.get("note"):
            say(" " * 15 + record["note"])


def tights(rng: random.Random):
    return Bot("t", seed=rng.random())


def looses(rng: random.Random):
    return Bot("l", seed=rng.random())


def passives(rng: random.Random):
    return Bot("c", seed=rng.random())


def mixed(rng: random.Random):
    """Every seat on its own: a Pro AI two times in five, otherwise one of the three rule bots. So the learner meets
    tables of every make-up: all professionals, all callers, and everything between."""
    return rng.choice((fast_pros, fast_pros, tights, looses, passives))(rng)


class Seats:
    """Who sits in the opponents' seats, written as text so it can go into a model's record and to worker processes:
    Seats("pro,pro,t,l,c") draws each seat on its own from that list (the same as `mixed`); Seats("rl:v1") seats copies
    of a saved policy. Kinds: pro, t, l, c, rl:<name>. Several lists joined by `|` are groups: a seat first draws a
    group, then a kind from it, so Seats("t,l,c|rl:v1,rl:v2,rl:v3") gives half the seats to bots however many
    versions there are. Every bot it makes carries its `kind`. With `weights` ({kind: weight}, see Needs) the groups
    are ignored and a seat draws a kind by its weight."""

    def __init__(self, spec: str):
        self.spec, self.groups = spec, tuple(tuple(group.split(",")) for group in spec.split("|"))
        self.kinds = tuple(dict.fromkeys(kind for group in self.groups for kind in group))     # each kind once, in order
        self.weights = None
        for kind in self.kinds:
            if kind not in MAKERS and not kind.startswith(("rl:", "clone:")):
                raise ValueError(f"Unknown opponent {kind!r}: use pro, t, l, c, rl:<name> or clone:<who>.")

    def __call__(self, rng: random.Random):
        if self.weights:
            kind = rng.choices(self.kinds, [self.weights[k] for k in self.kinds])[0]
        else:
            kind = rng.choice(rng.choice(self.groups))
        if kind.startswith("rl:"):
            bot = RLBot.load(kind[3:], rng.random())
        elif kind.startswith("clone:"):                  # another trained clone, e.g. clone:pluribus
            bot = CloneBot.load(kind[6:], rng.random())
        else:
            bot = MAKERS[kind](rng)
        bot.kind = kind
        return bot


class Needs:
    """Seats by need: the more the learner wins from a kind of opponent, the fewer seats that kind gets.
    scores[kind] = bb/100 the learner won in the hands where that kind sat at the table (every kind at the table is
    credited with the whole hand: rough, but it costs no extra hands), averaged over batches with `keep`.
    A kind's weight is 1 while the learner does not win from it and halves with every `half` bb/100 it wins, never
    below `floor`, so that nobody leaves the table for good."""

    def __init__(self, kinds, floor: float = 0.05, half: float = 100.0, keep: float = 0.5):
        self.scores, self.floor, self.half, self.keep = {kind: None for kind in kinds}, floor, half, keep

    def weights(self) -> dict:
        return {kind: max(self.floor, 0.5 ** (max(0.0, score or 0.0) / self.half)) for kind, score in self.scores.items()}

    def see(self, batch: "Batch") -> None:
        total, count = defaultdict(float), defaultdict(int)
        for kinds, reward in zip(batch.seated, batch.rewards.tolist()):
            for kind in set(kinds):
                total[kind] += reward
                count[kind] += 1
        for kind in self.scores:
            if count[kind]:
                new, old = 100 * total[kind] / count[kind], self.scores[kind]
                self.scores[kind] = new if old is None else self.keep * old + (1 - self.keep) * new


MAKERS = {"pro": fast_pros, "t": tights, "l": looses, "c": passives}
MIXED = "pro,pro,t,l,c"

EXAM = (("Pro AIs", fast_pros), ("Tight bots", tights), ("Loose bots", looses), ("Passive bots", passives))


def exam(policy: Policy, hands: int = 30_000, seed: int = 7, workers: int | None = None, session: int | None = None) -> dict:
    """The learner alone among each kind of opponent, tables of 2 to 9. Returns {name: (bb/100, standard error)}."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    return {name: evaluate(policy, hands, seed, opponents, workers=workers, session=session) for name, opponents in EXAM}


# The ruler: eight groups of saved opponents that never change. The last two never sit at a training table.
PANEL = (("Pro AIs", "pro"), ("Tight bots", "t"), ("Loose bots", "l"), ("Passive bots", "c"), ("v1", "rl:v1"),
         ("Probe A", "rl:probe-v1-a"), ("Probe B *", "rl:probe-v1-b"), ("Unseen *", "clone:pluribus,rl:v1-vs-v1"))
HELD_OUT = ("rl:probe-v1-b", "clone:pluribus", "rl:v1-vs-v1")


def panel(policy: Policy, hands: int = 100_000, seed: int = 11, stacks=(10, 300), workers: int | None = None) -> dict:
    """The learner alone among each group of PANEL: tables of 2 to 9, every stack 10 to 300 big blinds, always the
    same deals. Returns {group: (bb/100, standard error)}; a model's score is its worst group (see grade)."""
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else workers
    session = 100 if policy.profiled else None            # a network that reads the notebook needs one to be kept
    return {name: evaluate(policy, hands, seed, Seats(spec), workers=workers, stacks=stacks, session=session)
            for name, spec in PANEL}


def grade(result: dict) -> tuple[str, float]:
    """(the worst group, what the model won there): the one number a model is judged by."""
    worst = min(result, key=lambda name: result[name][0])
    return worst, result[worst][0]


def show_panel(names: list[str]) -> None:
    """panel NAME ...: every model at the eight groups (pro = the Pro AI). * = never seen in training."""
    print(f"{'model':12s}" + "".join(f"{name:>14s}" for name, _ in PANEL) + f"{'score':>8s}  worst group", flush=True)
    for name in names:
        result = panel(Policy.from_pro() if name == "pro" else Policy.load(name, seed=1))
        worst, score = grade(result)
        print(f"{name:12s}" + "".join(f"{won:+9.0f} ±{se:<3.0f}" for won, se in result.values()) + f"{score:+8.0f}  {worst}", flush=True)


def show_exam(say, title: str, result: dict) -> None:
    worst = min(result, key=lambda k: result[k][0])
    say(f"{title:28s}" + "".join(f"{name}: {won:+6.0f} ±{se:<4.0f}" for name, (won, se) in result.items()) + f" worst: {worst}")


@dataclass
class Batch:
    """The decisions of many hands, one row per decision. `hand` says which hand a row belongs to."""
    states: torch.Tensor      # what the learner saw             (decisions, 7 + NUMBERS)
    masks: torch.Tensor       # which cells were legal           (decisions, OUTPUTS)
    actions: torch.Tensor     # the cell it picked               (decisions,)
    returns: torch.Tensor     # big blinds its hand ended with   (decisions,): the same number on every row of a hand
    hand: torch.Tensor        # index of the hand                (decisions,)
    rewards: torch.Tensor     # one number per hand              (hands,)
    seated: list = field(default_factory=list)     # per hand: the kinds of the opponents at the table (None = unnamed)


def collect(policy: Policy, env: Table, hands: int) -> Batch:
    """Play `hands` hands with the policy as it is now and keep every decision."""
    policy.net.eval()
    states, masks, actions, returns, index, rewards, seated = [], [], [], [], [], [], []
    for h in range(hands):
        state, mask = env.reset()
        seated.append(tuple(getattr(bot, "kind", None) for bot in env.bots[1:]))
        done, steps = False, 0
        while not done:
            cell = policy.act(state, mask)
            states.append(state), masks.append(mask), actions.append(cell), index.append(h)
            state, mask, reward, done = env.step(cell)
            steps += 1
        returns += [reward] * steps          # the hand's result is credited to every decision made in it
        rewards.append(reward)
    return Batch(torch.tensor(states, dtype=torch.float32), torch.tensor(masks), torch.tensor(actions),
                 torch.tensor(returns), torch.tensor(index), torch.tensor(rewards), seated)


class Critic:
    """A network that guesses, from a state, the big blinds the hand will end with. It never picks an action."""

    def __init__(self, seed: int = 1, lr: float = 1e-3):
        torch.manual_seed(seed)
        self.net = HoldemNet(1, NUMBERS, reader=load_reader())    # same shape as the policy, one output; card reading pre-trained
        self.optimizer = torch.optim.Adam([w for w in self.net.parameters() if w.requires_grad], lr=lr)
        self.dice = torch.Generator().manual_seed(seed)

    def value(self, states: torch.Tensor) -> torch.Tensor:
        """One guess per state, in big blinds."""
        with torch.no_grad():
            return self.net(states)[:, 0]

    def fit(self, batch: Batch, steps: int = 30, size: int = 512) -> float:
        """Move the guesses toward how the hands of this batch really ended (ordinary supervised learning). Returns the last loss."""
        n = len(batch.returns)
        for _ in range(steps):
            rows = torch.randint(n, (min(size, n),), generator=self.dice)
            loss = nn.functional.smooth_l1_loss(self.net(batch.states[rows])[:, 0], batch.returns[rows])   # like squared error, calmer on -100 hands
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return float(loss.detach())


def reinforce(policy: Policy, batch: Batch, optimizer: torch.optim.Optimizer, critic: Critic | None = None) -> float:
    """One policy-gradient update from one batch. Returns the loss (only useful to see that it runs)."""
    if critic:
        better = batch.returns - critic.value(batch.states)       # how much better than the critic expected from that very spot
    else:
        better = batch.returns - batch.returns.mean()             # how much better than this batch's average the hand ended
    better = better / (better.std() + 1e-8)                       # same scale every batch, so one learning rate fits
    probs = policy.probs(batch.states, batch.masks)
    chosen = probs[torch.arange(len(batch.actions)), batch.actions]      # the probability it gave to what it actually did
    loss = -(torch.log(chosen) * better).mean()                   # raise log-probability where `better` > 0, lower it where < 0
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def ppo(policy: Policy, batch: Batch, optimizer: torch.optim.Optimizer, critic: Critic | None = None,
        epochs: int = 4, size: int = 4096, clip: float = 0.2, entropy: float = 0.01) -> float:
    """Proximal policy optimization on one batch: `epochs` passes in pieces of `size` decisions.
    Returns how far the policy moved: the mean change of the taken actions' probabilities, as a ratio minus 1."""
    n = len(batch.actions)
    rows = torch.arange(n)
    better = batch.returns - (critic.value(batch.states) if critic else batch.returns.mean())
    better = better / (better.std() + 1e-8)
    with torch.no_grad():
        old = policy.probs(batch.states, batch.masks)[rows, batch.actions]     # the probabilities the hands were played with
    for _ in range(epochs):
        for piece in torch.randperm(n, generator=policy.dice).split(size):
            probs = policy.probs(batch.states[piece], batch.masks[piece])
            ratio = probs[torch.arange(len(piece)), batch.actions[piece]] / old[piece]     # 1.0 = unchanged since the hands were played
            gain = ratio * better[piece]                                       # the plain rule, written with the ratio
            capped = ratio.clamp(1 - clip, 1 + clip) * better[piece]          # the same, but the ratio counts for at most ±20%
            spread = -(probs * torch.log(probs + 1e-9)).sum(1)                # entropy: high when undecided, 0 when certain
            loss = -torch.min(gain, capped).mean() - entropy * spread.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        new = policy.probs(batch.states, batch.masks)[rows, batch.actions]
    return float((new / old - 1).abs().mean())


def train(policy: Policy, iterations: int = 30, hands: int = 2000, lr: float = 1e-3, seed: int = 1, opponents=fast_pros, say=print,
          critic: Critic | None = None, warmup: int = 5, workers: int = 0, rule=reinforce, stacks=None,
          needs: Needs | None = None, session: int | None = None) -> list[float]:
    """collect -> rule (reinforce or ppo), `iterations` times. Returns the bb/100 of each batch as it was played (the training curve).
    With a critic: it first watches `warmup` batches without the policy changing, then judges every batch before learning from it.
    workers: how many processes play the hands (0 = this one). stacks: as in Table (None = 100 big blinds each).
    needs: a Needs for a Seats table; after every batch the seats are shared out anew by how the learner did.
    session: as in Table, hands the same players stay together; a widened policy (Policy.widen) then also gets the
    notebook's numbers on its opponents."""
    collector = Collector(opponents, seed=seed, workers=workers, stacks=stacks, session=session,
                          profiled=policy.profiled) if workers else None
    env = None if workers else Table(opponents, seed=seed, stacks=stacks, session=session, profiled=policy.profiled)

    def play() -> Batch:
        weights = needs.weights() if needs else None
        if collector:
            batch = collector.collect(policy, hands, weights)
        else:
            opponents.weights = weights if needs else getattr(opponents, "weights", None)
            batch = collect(policy, env, hands)
        if needs:
            needs.see(batch)
        return batch

    try:
        return _train(policy, play, iterations, lr, say, critic, warmup, rule)
    finally:
        if collector:
            collector.close()


def _train(policy, play, iterations, lr, say, critic, warmup, rule) -> list[float]:
    optimizer = torch.optim.Adam([w for w in policy.net.parameters() if w.requires_grad], lr=lr)
    curve = []
    for _ in range(warmup if critic else 0):
        critic.fit(play(), steps=150)
    for it in range(1, iterations + 1):
        batch = play()
        rule(policy, batch, optimizer, critic)
        if critic:
            critic.fit(batch)                # after judging: the critic never grades hands it has already studied
        curve.append(100 * float(batch.rewards.mean()))
        folds = float((batch.actions == 0).float().mean())
        say(f"  batch {it:3d}: {curve[-1]:+7.0f} bb/100 while playing   folds {100 * folds:3.0f}% of its decisions")
    return curve


def _join(parts: list[Batch]) -> Batch:
    """Several batches as one; hand numbers keep counting up."""
    hand, start = [], 0
    for b in parts:
        hand.append(b.hand + start)
        start += len(b.rewards)
    return Batch(*(torch.cat([getattr(b, name) for b in parts]) for name in ("states", "masks", "actions", "returns")),
                 torch.cat(hand), torch.cat([b.rewards for b in parts]), [kinds for b in parts for kinds in b.seated])


_WORKER: dict = {}


def _start(*table) -> None:
    """Runs once in every worker process: it remembers how its tables are made (opponents, sizes, stacks, session, profiled)."""
    torch.set_num_threads(1)
    _WORKER["table"] = table


def _work(job) -> Batch:
    """One share of a batch. The table and the dice are made from the job's own seed, so the hands do not depend on
    which process happens to play them: the same collector asked the same thing deals the same cards."""
    net, hands, weights, seed = job
    opponents, sizes, stacks, session, profiled = _WORKER["table"]
    if weights:
        opponents.weights = weights
    return collect(Policy(net, seed), Table(opponents, sizes, seed, stacks, session, profiled), hands)


class Collector:
    """collect() on several cores: every worker process plays its share of the hands with a copy of the network."""

    def __init__(self, opponents=fast_pros, sizes=(2, 9), seed: int = 1, workers: int | None = None, stacks=None,
                 session: int | None = None, profiled: bool = False):
        self.workers, self.seed, self.calls = workers or max(1, (os.cpu_count() or 2) - 1), seed, 0
        self.pool = multiprocessing.get_context("spawn").Pool(self.workers, _start, (opponents, sizes, stacks, session, profiled))

    def collect(self, policy: Policy, hands: int, weights: dict | None = None) -> Batch:
        """weights: seat weights for a Seats table (see Needs); None leaves the table as it is."""
        share = -(-hands // self.workers)
        self.calls += 1                      # every call and every share has its own seed: new hands each batch
        seeds = [(self.seed * 1_000_003 + self.calls) * 1000 + piece for piece in range(self.workers)]
        return _join(self.pool.map(_work, [(policy.net, share, weights, seed) for seed in seeds], chunksize=1))

    def close(self) -> None:
        self.pool.terminate()


def evaluate(policy: Policy, hands: int = 4000, seed: int = 1, opponents=pros, sizes=(2, 9), workers: int = 0,
             stacks=None, session: int | None = None) -> tuple[float, float]:
    """Play `hands` hands in the environment. Returns (bb/100 won, standard error). workers: processes (0 = this one).
    stacks: (fewest, most) big blinds per player, as in Table; None = 100 each. session: as in Table."""
    if workers:
        collector = Collector(opponents, sizes, seed, workers, stacks, session, policy.profiled)
        try:
            rewards = collector.collect(policy, hands).rewards
        finally:
            collector.close()
    else:
        rewards = collect(policy, Table(opponents, sizes, seed, stacks, session, policy.profiled), hands).rewards
    return 100 * float(rewards.mean()), 100 * float(rewards.std()) / math.sqrt(len(rewards))


CELLS = ("fold", "check/call", "raise <0.3 pot", "raise 0.3-0.45", "raise 0.45-0.6", "raise 0.6-0.8", "raise 0.8-1.1",
         "raise 1.1-1.6", "raise 1.6-2.5", "raise 2.5-4", "all-in")


def show_batch(hands: int = 2000) -> None:
    batch = collect(Policy.from_pro(seed=1), Table(pros, seed=1), hands)
    n = len(batch.actions)
    print(f"{hands:,} hands -> {n:,} decisions ({n / hands:.1f} per hand)")
    print("\nthe first three hands, one line per decision:")
    for row in range(n):
        if batch.hand[row] > 2:
            break
        cards = [int(c) for c in batch.states[row, :7] if c < 52]
        print(f"  hand {int(batch.hand[row]) + 1}  cards seen {len(cards)}  legal cells {int(batch.masks[row].sum()):2d}  "
              f"picked {CELLS[int(batch.actions[row])]:15s} hand ended {float(batch.returns[row]):+6.1f} bb")
    r = batch.rewards
    print(f"\nhow the {hands:,} hands ended, in big blinds:")
    print(f"  average {float(r.mean()):+.2f}   typical swing (standard deviation) {float(r.std()):.1f}")
    for name, lo, hi in (("lost 20 or more", -1e9, -20), ("lost 2 to 20", -20, -2), ("lost up to 2", -2, -1e-9), ("exactly 0", -1e-9, 1e-9),
                         ("won up to 2", 1e-9, 2), ("won 2 to 20", 2, 20), ("won 20 or more", 20, 1e9)):
        share = float(((r > lo) & (r <= hi)).float().mean())
        print(f"  {name:16s} {100 * share:5.1f}%  {'#' * round(60 * share)}")


def show_critic(hands: int = 2000, batches: int = 6) -> None:
    policy, env, critic = Policy.from_pro(seed=1), Table(pros, seed=1), Critic()
    exam = collect(policy, Table(pros, seed=77), 2 * hands)            # hands the critic never studies

    def left() -> float:
        return float(((exam.returns - critic.value(exam.states)) ** 2).mean())

    plain = float(((exam.returns - exam.returns.mean()) ** 2).mean())
    print(f"noise per decision when every hand is compared with the average hand: {plain:.0f} (squared bb)")
    for b in range(1, batches + 1):
        critic.fit(collect(policy, env, hands), steps=150)
        print(f"  after {b * hands:6,} hands studied: {left():.0f} left when compared with the critic's guess ({100 * (1 - left() / plain):+.0f}%)")
    print("\nwhat it guesses for a few spots of the exam (the hand's real result next to it):")
    guess = critic.value(exam.states)
    for row in torch.argsort(guess)[[0, 1, len(guess) // 4, len(guess) // 2, 3 * len(guess) // 4, -2, -1]]:
        cards = " ".join(_card(int(c)) for c in exam.states[row, :7] if c < 52)
        print(f"  {cards:22s} guess {float(guess[row]):+6.1f} bb   this hand ended {float(exam.returns[row]):+6.1f}")


def _card(c: int) -> str:
    from ..cards import code
    return code(c)


DEPTHS = (("15 bb", (15, 15)), ("40 bb", (40, 40)), ("100 bb", (100, 100)), ("250 bb", (250, 250)), ("10 to 300, each player", (10, 300)))


def depths(names: list[str], hands: int = 60_000) -> None:
    """depths NAME ...: what each model wins at mixed tables when the stacks are not the 100 big blinds it trained with."""
    workers = max(1, (os.cpu_count() or 2) - 1)
    for name in names:
        policy = Policy.from_pro() if name == "pro" else Policy.load(name, seed=1)
        for label, stacks in DEPTHS:
            won, se = evaluate(policy, hands, seed=7, opponents=Seats(MIXED), workers=workers, stacks=stacks)
            print(f"{name:10s} {label:24s} {won:+6.0f} ±{se:.0f} bb/100", flush=True)


def show_notes(spec: str = "pro,t,l,c,rl:v1,rl:probe-v1-a", hands: int = 100, sessions: int = 40, me: str = "v1") -> None:
    """notes [HANDS]: what the notebook says about each kind of opponent after a session of HANDS hands at a table of
    six, over many sessions: the average page of a kind, and how far single pages lie from it (standard deviation)."""
    policy, env = Policy.load(me, seed=1), Table(Seats(spec), sizes=(6, 6), seed=1, session=hands)
    pages = defaultdict(list)
    for _ in range(sessions):
        collect(policy, env, hands)
        for bot, page in zip(env.bots[1:], env.notes.pages[1:]):
            pages[bot.kind].append(page.rates())
        env.left = 0                                   # next hand: a new table
    print(f"after {hands} hands at one table ({sessions} tables of six, rl:{me} in the learner's seat); average page ± spread of single pages")
    print(f"{'kind':18s}{'players':>8s}" + "".join(f"{name:>14s}" for name in ("vpip", "pfr", "folds to bet", "big bets")))
    for kind in Seats(spec).kinds:
        line = f"{kind:18s}{len(pages[kind]):8d}"
        for key in ("vpip", "pfr", "folds", "big"):
            values = [100 * rates[key] for rates in pages[kind]]
            mean = sum(values) / len(values)
            line += f"{mean:8.0f}% ±{math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)):<3.0f}"
        print(line, flush=True)


def probe(target: str, seed: int = 1, batches: int = 30, hands: int = 40_000, test: int = 100_000,
          workers: int | None = None, keep: str | None = None) -> tuple[float, float]:
    """How much can be taken from `target` (pro or a saved model) by someone who studies only it: a blank network is
    trained against nothing but copies of target, then plays fresh hands against them. Returns (bb/100 it wins,
    standard error). The lower, the harder target is to beat; a different seed is a different student.
    keep: save the student under this name, so it can sit at later training tables as rl:<keep>."""
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else workers
    seats = Seats("pro" if target == "pro" else f"rl:{target}")
    student = Policy.fresh(seed=seed)
    train(student, iterations=batches, hands=hands, lr=1e-3, seed=seed, opponents=seats, say=lambda line: None,
          workers=workers, rule=ppo)
    took = evaluate(student, test, seed=99, opponents=seats, workers=workers)
    if keep:
        student.save(keep, {"parent": "fresh", "opponents": seats.spec, "rule": "ppo", "batches": batches, "hands": hands,
                            "lr": 1e-3, "date": time.strftime("%Y-%m-%d"), "against": [round(v, 1) for v in took],
                            "probe of": target})
    return took


def pool(folder: Path | None = None) -> str:
    """The training table of a round, as a Seats spec built from what is saved: half the seats the fixed kinds
    (Pro AI, rule bots), a quarter a past version (v1, v2 ...), a quarter a probe of one of them."""
    saved = models(folder)
    versions = [f"rl:{name}" for name in saved if re.fullmatch(r"v\d+", name)]
    probes = [f"rl:{name}" for name, record in saved.items() if record.get("probe of") and f"rl:{name}" not in HELD_OUT]
    return "|".join([MIXED, MIXED] + [",".join(group) for group in (versions, probes) if group])


def round_(start: str, batches: int = 30, hands: int = 40_000, test: int = 100_000, stacks=(10, 300),
           workers: int | None = None, by_need: bool = True) -> dict:
    """One round of the loop that makes the pool grow: train `start` at the table pool() describes, save it as the
    next version, train a probe against the new version and save that too. Returns the new name and its numbers.
    by_need: share the seats out by Needs after every batch (False: the fixed shares of pool(), as in step 14)."""
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else workers
    spec, name = pool(), next_version()
    policy, seats = Policy.load(start, seed=1), Seats(spec)
    needs = Needs(seats.kinds) if by_need else None
    train(policy, iterations=batches, hands=hands, lr=1e-4, opponents=seats, say=lambda line: None, workers=workers,
          rule=ppo, stacks=stacks, needs=needs)
    scores = {kind: round(score) for kind, score in needs.scores.items() if score is not None} if needs else {}
    tables = exam(policy)
    before = evaluate(policy, test, seed=99, opponents=Seats(f"rl:{start}"), workers=workers)
    policy.save(name, {"parent": start, "opponents": spec, "rule": "ppo", "batches": batches, "hands": hands, "lr": 1e-4,
                       "stacks": "-".join(str(x) for x in stacks), "date": time.strftime("%Y-%m-%d"),
                       "seats": "by need" if needs else "fixed", "scores": scores,
                       "exam": {k: [round(v, 1) for v in pair] for k, pair in tables.items()}})
    took = probe(name, batches=batches, hands=hands, test=test, workers=workers, keep=f"probe-{name}")
    return {"name": name, "parent": start, "exam": tables, "parent takes": before, "probe": took, "table": spec, "scores": scores}


def rounds(start: str, count: int) -> None:
    """rounds START COUNT: COUNT rounds in a row, each starting from the version the one before made."""
    for _ in range(count):
        began = time.time()
        r = round_(start)
        worst = min(r["exam"], key=lambda k: r["exam"][k][0])
        print(f"{r['name']:5s} from {r['parent']:5s} exam: " + "  ".join(f"{t} {won:+.0f} ±{se:.0f}" for t, (won, se) in r["exam"].items()))
        print(f"{'':5s} worst table {r['exam'][worst][0]:+.0f} ({worst})   against {r['parent']}: {r['parent takes'][0]:+.0f} ±{r['parent takes'][1]:.0f}"
              f"   its probe takes {r['probe'][0]:+.0f} ±{r['probe'][1]:.0f}   ({time.time() - began:.0f} s)", flush=True)
        if r["scores"]:
            print(f"{'':5s} won from, last batches: " + "  ".join(f"{kind} {won:+d}" for kind, won in r["scores"].items()), flush=True)
        start = r["name"]


def lineage(name: str, folder: Path | None = None) -> list[str]:
    """A saved model and the saved models it was trained from, oldest first."""
    saved, line = models(folder), []
    while name in saved and name not in line:
        line.insert(0, name)
        name = saved[name].get("parent", "")
    return line


def trained(name: str, folder: Path | None = None) -> int:
    """Hands of reinforcement learning behind a saved model, its ancestors' included."""
    saved = models(folder)
    return sum(saved[n].get("batches", 0) * saved[n].get("hands", 0) for n in lineage(name, folder))


def curve_path(folder: Path | None = None) -> Path:
    return (folder or models_dir()) / "rl" / "curve.json"


def read_curve(folder: Path | None = None) -> list[dict]:
    path = curve_path(folder)
    return json.loads(path.read_text()) if path.exists() else []


def measure(name: str, folder: Path | None = None, ruler=None) -> dict:
    """One point of the strength curve: the panel of a saved model, kept in curve.json (measured once per name)."""
    points = read_curve(folder)
    for point in points:
        if point["name"] == name:
            return point
    result = (ruler or panel)(Policy.load(name, seed=1, folder=folder))
    worst, score = grade(result)
    point = {"name": name, "hands": trained(name, folder), "score": round(score, 1), "worst": worst,
             "groups": {group: [round(v, 1) for v in pair] for group, pair in result.items()}}
    curve_path(folder).write_text(json.dumps(points + [point], indent=1))
    return point


def long(start: str, count: int, say=print) -> None:
    """long START COUNT: the long run. Measure START and its ancestors, then COUNT rounds in a row, each measured
    with the panel as soon as it is saved, so the curve can be read while the run goes on."""
    for name in lineage(start):
        show_point(say, measure(name))
    for _ in range(count):
        began = time.time()
        start = round_(start)["name"]
        show_point(say, measure(start), f"   ({time.time() - began:.0f} s)")


def show_point(say, point: dict, tail: str = "") -> None:
    say(f"{point['name']:6s}{point['hands'] / 1e6:6.1f}M hands  score {point['score']:+5.0f} ({point['worst']})   "
        + "  ".join(f"{won:+.0f}" for won, _ in point["groups"].values()) + tail)


def show_curve(say=print) -> None:
    """curve: every measured point, in order of training hands. Columns after the score: the groups of PANEL."""
    say("groups: " + ", ".join(name for name, _ in PANEL))
    for point in sorted(read_curve(), key=lambda point: point["hands"]):
        show_point(say, point)


def report(target: str, students=(1, 2)) -> dict:
    """The two numbers a model is judged by. exam: what it wins alone at each of the four fixed tables (higher is
    better). probe: what each of several students takes from it (lower is better)."""
    policy = Policy.from_pro() if target == "pro" else Policy.load(target, seed=1)
    return {"exam": exam(policy), "probe": [probe(target, seed) for seed in students]}


def show_report(say, name: str, result: dict) -> None:
    tables = result["exam"]
    worst = min(tables, key=lambda k: tables[k][0])
    took = [won for won, _ in result["probe"]]
    say(f"{name:12s} exam: " + "  ".join(f"{table} {won:+.0f} ±{se:.0f}" for table, (won, se) in tables.items()))
    say(f"{'':12s} worst table: {tables[worst][0]:+.0f} ({worst})    probe takes: "
        + ", ".join(f"{won:+.0f} ±{se:.0f}" for won, se in result["probe"])
        + f"    (students differ by {max(took) - min(took):.0f})")


def reports(names: list[str]) -> None:
    """report NAME ...: the exam and the probe for each model (pro = the Pro AI). About seven minutes per model."""
    for name in names:
        began = time.time()
        show_report(print, name, report(name))
        print(f"{'':12s} ({time.time() - began:.0f} s)", flush=True)


def learn(words: list[str]) -> None:
    """learn START [big] [ppo] [critic] [profile] [vs=SEATS] [stacks=LO-HI] [session=HANDS] [seed=N] [name=NAME]:
    session=100 keeps a table together for 100 hands, and with `profile` the network also reads the notebook on its
    opponents (Policy.widen); START is fresh, pro, pro:<clone file> or a saved model;
    SEATS as in Seats (default: Pro AIs); stacks=10-300 gives every player its own stack in that range of big blinds
    every hand (default: 100 each); with `big` the result is examined at the four tables and saved under NAME (default: the next
    version number) together with its record."""
    start = words[0] if words else "fresh"
    flags = [w for w in words[1:] if "=" not in w]
    given = dict(w.split("=", 1) for w in words[1:] if "=" in w)
    big = "big" in flags                                         # twenty times the hands per batch, on every core
    cores = max(1, (os.cpu_count() or 2) - 1)
    hands, workers, test = (40_000, cores, 100_000) if big else (2000, 0, 4000)
    seed = int(given.get("seed", 1))
    session = int(given["session"]) if "session" in given else None
    if start.startswith("pro:"):                                 # pro:<file>: a clone saved under another name (clone --name)
        policy = Policy.from_pro(seed, model_path(start[4:]))
    else:
        policy = Policy.fresh(seed) if start == "fresh" else Policy.from_pro(seed) if start == "pro" else Policy.load(start, seed=seed)
    if "profile" in flags and not policy.profiled:
        policy.widen()
    lr = 1e-3 if start == "fresh" else 1e-4                      # a trained network is nudged more gently
    spec = given.get("vs", "pro")
    stacks = tuple(float(x) for x in given["stacks"].split("-")) if "stacks" in given else None
    opponents, rule = Seats(spec), ppo if "ppo" in flags else reinforce
    name = given.get("name") or next_version()
    if big and name in models():
        raise SystemExit(f"rl:{name} exists already; pick another name=")
    before = evaluate(policy, test, seed=99, opponents=opponents, workers=workers, stacks=stacks, session=session)
    print(f"start ({start}): {before[0]:+.0f} ±{before[1]:.0f} bb/100 against {spec}")
    began = time.time()
    train(policy, hands=hands, lr=lr, seed=seed, critic=Critic() if "critic" in flags else None, workers=workers, rule=rule,
          opponents=opponents, stacks=stacks, session=session)
    after = evaluate(policy, test, seed=99, opponents=opponents, workers=workers, stacks=stacks, session=session)
    print(f"after 30 batches of {hands:,} hands ({time.time() - began:.0f} s): {after[0]:+.0f} ±{after[1]:.0f} bb/100 (same test tables as the start)")
    if big:
        result = exam(policy, session=session)
        show_exam(print, "exam", result)
        record = {"parent": start, "opponents": spec, "rule": rule.__name__, "batches": 30, "hands": hands, "lr": lr,
                  "session": session, "profile": policy.profiled, "seed": seed,
                  "stacks": given.get("stacks", "100"), "date": time.strftime("%Y-%m-%d"), "against": [round(v, 1) for v in after],
                  "exam": {k: [round(v, 1) for v in pair] for k, pair in result.items()}}
        print(f"saved {policy.save(name, record)}; seat it in the arenas as rl:{name}")


def main() -> None:
    torch.set_num_threads(1)
    if sys.argv[1:] == ["critic"]:
        return show_critic()
    if sys.argv[1:] == ["collect"]:
        return show_batch()
    if sys.argv[1:] == ["models"]:
        return show_models()
    if sys.argv[1:2] == ["panel"]:
        return show_panel(sys.argv[2:] or ["pro"])
    if sys.argv[1:2] == ["notes"]:
        return show_notes(hands=int(sys.argv[2]) if sys.argv[2:] else 100)
    if sys.argv[1:2] == ["learn"]:
        return learn(sys.argv[2:])
    if sys.argv[1:2] == ["probe"]:                 # probe TARGET NAME [SEED]: train a student against TARGET and keep it
        target, name = sys.argv[2:4]
        won, se = probe(target, int(sys.argv[4]) if sys.argv[4:] else 1, keep=name)
        return print(f"rl:{name} takes {won:+.0f} ±{se:.0f} bb/100 from {target}; saved")
    if sys.argv[1:2] == ["rounds"]:
        return rounds(sys.argv[2], int(sys.argv[3]) if sys.argv[3:] else 1)
    if sys.argv[1:2] == ["long"]:
        return long(sys.argv[2], int(sys.argv[3]) if sys.argv[3:] else 1)
    if sys.argv[1:] == ["curve"]:
        return show_curve()
    if sys.argv[1:2] == ["depths"]:
        return depths(sys.argv[2:] or ["pro"])
    if sys.argv[1:2] == ["report"]:
        return reports(sys.argv[2:] or ["pro"])
    for name, policy in (("fresh network (random weights)", Policy.fresh()), ("copy of the Pro AI", Policy.from_pro())):
        won, se = evaluate(policy)
        print(f"{name:32s} {won:+7.0f} ±{se:.0f} bb/100 against Pro AIs, tables of 2 to 9")


if __name__ == "__main__":
    main()
