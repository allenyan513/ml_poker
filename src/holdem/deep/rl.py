"""Reinforcement learning on the table environment (holdem/env.py), built one step at a time.

So far: the policy. A policy is the thing that looks at a state and picks an action. Here it is a neural network,
the same one as the Pro AI (HoldemNet): state in, one score per action cell out; the scores of the legal cells become
probabilities, and the action is drawn from them. Nothing learns yet.

    uv run --group ml python -m holdem.deep.rl          # a fresh network and one started from the Pro AI, both against Pro AIs
"""

from __future__ import annotations

import copy
import math
import random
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


def main() -> None:
    torch.set_num_threads(1)
    for name, policy in (("fresh network (random weights)", Policy.fresh()), ("copy of the Pro AI", Policy.from_pro())):
        won, se = evaluate(policy)
        print(f"{name:32s} {won:+7.0f} ±{se:.0f} bb/100 against Pro AIs, tables of 2 to 9")


if __name__ == "__main__":
    main()
