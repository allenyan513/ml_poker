"""Reinforcement learning, step by step (holdem/deep/rl.py)."""

import pytest

torch = pytest.importorskip("torch")

from holdem.bots import RandomBot  # noqa: E402
from holdem.clone import OUTPUTS  # noqa: E402
from holdem.deep.rl import Batch, Policy, collect, evaluate, reinforce  # noqa: E402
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


def test_collect_keeps_every_decision_and_credits_the_hand_result_to_each():
    batch = collect(Policy.fresh(seed=3), Table(randoms, seed=3), hands=80)
    n = len(batch.actions)
    assert len(batch.rewards) == 80 and n >= 80                      # at least one decision per hand
    assert batch.states.shape == (n, batch.states.shape[1]) and batch.masks.shape == (n, OUTPUTS)
    assert bool(batch.masks[torch.arange(n), batch.actions].all())   # every picked cell was legal
    assert torch.equal(batch.returns, batch.rewards[batch.hand])     # each row carries its own hand's result
    assert sorted(set(batch.hand.tolist())) == list(range(80))


def test_reinforce_makes_the_rewarded_action_more_likely():
    """Same state twice: once it folded and lost, once it called and won. After the update calling is likelier."""
    policy = Policy.fresh(seed=1)
    state, mask = Table(randoms, seed=1).reset()
    states, masks = torch.tensor([state, state], dtype=torch.float32), torch.tensor([mask, mask])
    batch = Batch(states, masks, torch.tensor([0, 1]), torch.tensor([-1.0, 1.0]), torch.tensor([0, 1]), torch.tensor([-1.0, 1.0]))
    before = policy.probs(states[:1], masks[:1])[0].detach()
    optimizer = torch.optim.SGD(policy.net.parameters(), lr=0.05)
    for _ in range(5):
        reinforce(policy, batch, optimizer)
    after = policy.probs(states[:1], masks[:1])[0].detach()
    assert after[1] > before[1] and after[0] < before[0]
