"""Reinforcement learning on the table environment (holdem/env.py), built one step at a time.

Step 2, the policy. A policy is the thing that looks at a state and picks an action. Here it is a neural network,
the same one as the Pro AI (HoldemNet): state in, one score per action cell out; the scores of the legal cells become
probabilities, and the action is drawn from them.

Step 3, experience. collect() lets the policy play hands and writes down every decision it made: what it saw, what
it was allowed to do, what it did, and how the hand ended. That record is all a learning rule gets to look at.

Step 4, the first learning rule: the plain policy gradient (REINFORCE). After a batch of hands, make every action
that was followed by a better-than-average result a little more likely, and every action followed by a worse one a
little less likely. One small change to the network per batch, then play again with the changed network.

    uv run --group ml python -m holdem.deep.rl              # step 2: a fresh network and a copy of the Pro AI against Pro AIs
    uv run --group ml python -m holdem.deep.rl collect      # step 3: what one batch of experience looks like
    uv run --group ml python -m holdem.deep.rl learn fresh  # step 4: a blank network learning against Pro AIs
    uv run --group ml python -m holdem.deep.rl learn pro    # step 4: the same rule starting from the Pro AI
"""

from __future__ import annotations

import copy
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ..clone import NUMBERS, OUTPUTS
from ..env import Table, pros
from .clone import load, model_path
from .hunl import HoldemNet


class Policy:
    """A network that plays: probs(states, masks) for a batch of decisions, act(state, mask) for one at the table."""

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
        """A copy of the trained Pro AI's network (data/models/clone-pros.pt) as the starting point."""
        path = path or model_path("pros")
        if not path.exists():
            raise FileNotFoundError(f"No model file: {path}. Train it first (5 seconds): pnpm poker:clone --train")
        return cls(copy.deepcopy(load(path)[1]), seed)

    def probs(self, states: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """One row of action probabilities per state. Illegal cells get 0. Gradients flow, so this is what learns later."""
        scores = self.net(states).masked_fill(~masks, -1e9)
        return torch.softmax(scores, 1)

    def act(self, state: list[float], mask: list[bool]) -> int:
        """Pick one action for one state: draw it from the probabilities (not always the likeliest one)."""
        with torch.no_grad():
            p = self.probs(torch.tensor([state], dtype=torch.float32), torch.tensor([mask]))[0]
        return int(torch.multinomial(p, 1, generator=self.dice))


@dataclass
class Batch:
    """The decisions of many hands, one row per decision. `hand` says which hand a row belongs to."""
    states: torch.Tensor      # what the learner saw             (decisions, 7 + NUMBERS)
    masks: torch.Tensor       # which cells were legal           (decisions, OUTPUTS)
    actions: torch.Tensor     # the cell it picked               (decisions,)
    returns: torch.Tensor     # big blinds its hand ended with   (decisions,): the same number on every row of a hand
    hand: torch.Tensor        # index of the hand                (decisions,)
    rewards: torch.Tensor     # one number per hand              (hands,)


def collect(policy: Policy, env: Table, hands: int) -> Batch:
    """Play `hands` hands with the policy as it is now and keep every decision."""
    policy.net.eval()
    states, masks, actions, returns, index, rewards = [], [], [], [], [], []
    for h in range(hands):
        state, mask = env.reset()
        done, steps = False, 0
        while not done:
            cell = policy.act(state, mask)
            states.append(state), masks.append(mask), actions.append(cell), index.append(h)
            state, mask, reward, done = env.step(cell)
            steps += 1
        returns += [reward] * steps          # the hand's result is credited to every decision made in it
        rewards.append(reward)
    return Batch(torch.tensor(states, dtype=torch.float32), torch.tensor(masks), torch.tensor(actions),
                 torch.tensor(returns), torch.tensor(index), torch.tensor(rewards))


def reinforce(policy: Policy, batch: Batch, optimizer: torch.optim.Optimizer) -> float:
    """One policy-gradient update from one batch. Returns the loss (only useful to see that it runs)."""
    better = batch.returns - batch.returns.mean()                 # how much better than this batch's average the hand ended
    better = better / (better.std() + 1e-8)                       # same scale every batch, so one learning rate fits
    probs = policy.probs(batch.states, batch.masks)
    chosen = probs[torch.arange(len(batch.actions)), batch.actions]      # the probability it gave to what it actually did
    loss = -(torch.log(chosen) * better).mean()                   # raise log-probability where `better` > 0, lower it where < 0
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def train(policy: Policy, iterations: int = 30, hands: int = 2000, lr: float = 1e-3, seed: int = 1, opponents=pros, say=print) -> list[float]:
    """collect -> reinforce, `iterations` times. Returns the bb/100 of each batch as it was played (the training curve)."""
    env = Table(opponents, seed=seed)
    optimizer = torch.optim.Adam([w for w in policy.net.parameters() if w.requires_grad], lr=lr)
    curve = []
    for it in range(1, iterations + 1):
        batch = collect(policy, env, hands)
        reinforce(policy, batch, optimizer)
        curve.append(100 * float(batch.rewards.mean()))
        folds = float((batch.actions == 0).float().mean())
        say(f"  batch {it:3d}: {curve[-1]:+7.0f} bb/100 while playing   folds {100 * folds:3.0f}% of its decisions")
    return curve


def evaluate(policy: Policy, hands: int = 4000, seed: int = 1, opponents=pros, sizes=(2, 9)) -> tuple[float, float]:
    """Play `hands` hands in the environment. Returns (bb/100 won, standard error)."""
    policy.net.eval()
    env, rewards = Table(opponents, sizes, seed), []
    for _ in range(hands):
        state, mask = env.reset()
        done = False
        while not done:
            state, mask, reward, done = env.step(policy.act(state, mask))
        rewards.append(reward)
    mean = sum(rewards) / hands
    spread = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (hands - 1))
    return 100 * mean, 100 * spread / math.sqrt(hands)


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


def main() -> None:
    torch.set_num_threads(1)
    if sys.argv[1:] == ["collect"]:
        return show_batch()
    if sys.argv[1:2] == ["learn"]:
        start = sys.argv[2] if len(sys.argv) > 2 else "fresh"
        policy = Policy.from_pro() if start == "pro" else Policy.fresh()
        lr = 1e-4 if start == "pro" else 1e-3                       # a trained network is nudged more gently
        before = evaluate(policy, seed=99)
        print(f"start ({start}): {before[0]:+.0f} ±{before[1]:.0f} bb/100 against Pro AIs")
        train(policy, lr=lr)
        after = evaluate(policy, seed=99)
        print(f"after 30 batches of 2,000 hands: {after[0]:+.0f} ±{after[1]:.0f} bb/100 (same test hands as the start)")
        return
    for name, policy in (("fresh network (random weights)", Policy.fresh()), ("copy of the Pro AI", Policy.from_pro())):
        won, se = evaluate(policy)
        print(f"{name:32s} {won:+7.0f} ±{se:.0f} bb/100 against Pro AIs, tables of 2 to 9")


if __name__ == "__main__":
    main()
