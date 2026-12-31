"""Reinforcement learning, step by step (holdem/deep/rl.py)."""

import pytest

torch = pytest.importorskip("torch")

from holdem.bots import RandomBot  # noqa: E402
from holdem.clone import OUTPUTS  # noqa: E402
from holdem.deep.rl import Policy, evaluate  # noqa: E402
from holdem.env import Table  # noqa: E402


def randoms(rng):
    return RandomBot(seed=rng.random())


def test_a_policy_only_ever_picks_legal_actions():
    policy, env = Policy.fresh(seed=1), Table(randoms, seed=1)
    for _ in range(60):
        state, mask = env.reset()
        done = False
        while not done:
            p = policy.probs(torch.tensor([state], dtype=torch.float32), torch.tensor([mask]))[0]
            assert float(p.sum()) == pytest.approx(1, abs=1e-5)
            assert all(float(p[c]) == 0 for c in range(OUTPUTS) if not mask[c])
            cell = policy.act(state, mask)
            assert mask[cell]
            state, mask, _, done = env.step(cell)


def test_same_seed_same_result():
    a = evaluate(Policy.fresh(seed=2), hands=60, seed=4, opponents=randoms)
    assert a == evaluate(Policy.fresh(seed=2), hands=60, seed=4, opponents=randoms)
