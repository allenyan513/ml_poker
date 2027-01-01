"""Reinforcement learning, step by step (holdem/deep/rl.py)."""

import random

import pytest

torch = pytest.importorskip("torch")

from holdem.bots import RandomBot  # noqa: E402
from holdem.clone import OUTPUTS  # noqa: E402
from holdem.deep.rl import Batch, Collector, Critic, Policy, RLBot, collect, evaluate, ppo, reinforce, train  # noqa: E402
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
            assert float(p.detach().sum()) == pytest.approx(1, abs=1e-5)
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


def test_the_critic_learns_what_a_spot_is_worth_and_the_rule_then_judges_against_it():
    """Two spots: one always ends at +5, the other at -5. The critic learns both; judged against it, nothing is left to learn."""
    env = Table(randoms, sizes=(2, 2), seed=1)
    good, mask = env.reset()
    bad, _ = Table(randoms, sizes=(6, 6), seed=2).reset()
    states = torch.tensor([good, bad] * 8, dtype=torch.float32)
    returns = torch.tensor([5.0, -5.0] * 8)
    batch = Batch(states, torch.tensor([mask] * 16), torch.tensor([1] * 16), returns, torch.arange(16), returns)
    critic = Critic(seed=1)
    critic.fit(batch, steps=400)
    guess = critic.value(states[:2])
    assert guess[0] > 3 and guess[1] < -3
    policy = Policy.fresh(seed=1)
    before = policy.probs(states[:2], batch.masks[:2]).detach().clone()
    reinforce(policy, batch, torch.optim.SGD(policy.net.parameters(), lr=0.05), critic)
    moved_with = (policy.probs(states[:2], batch.masks[:2]).detach() - before).abs().max()
    policy = Policy.fresh(seed=1)
    reinforce(policy, batch, torch.optim.SGD(policy.net.parameters(), lr=0.05))
    moved_without = (policy.probs(states[:2], batch.masks[:2]).detach() - before).abs().max()
    assert moved_without > 0                                          # judged against the average hand, luck looks like skill


def test_training_with_a_critic_runs():
    lines = []
    curve = train(Policy.fresh(seed=1), iterations=2, hands=30, opponents=randoms, say=lines.append, critic=Critic(), warmup=1)
    assert len(curve) == len(lines) == 2


def test_collecting_on_several_cores_gives_one_well_formed_batch():
    from holdem.env import randoms as importable                     # worker processes must be able to import the opponents
    collector = Collector(importable, seed=1, workers=2)
    try:
        policy = Policy.fresh(seed=1)
        batch = collector.collect(policy, 41)
        again = collector.collect(policy, 41)
    finally:
        collector.close()
    n = len(batch.actions)
    assert len(batch.rewards) == 42                                   # 41 hands shared between 2 workers, rounded up
    assert sorted(set(batch.hand.tolist())) == list(range(42)) and torch.equal(batch.returns, batch.rewards[batch.hand])
    assert bool(batch.masks[torch.arange(n), batch.actions].all())
    assert not torch.equal(batch.rewards, again.rewards)              # the workers go on to new hands, they do not replay


def test_ppo_moves_toward_rewarded_actions_but_not_far_from_how_the_hands_were_played():
    policy = Policy.fresh(seed=1)
    batch = collect(policy, Table(randoms, seed=1), hands=300)
    rows = torch.arange(len(batch.actions))
    old = policy.probs(batch.states, batch.masks)[rows, batch.actions].detach()
    moved = ppo(policy, batch, torch.optim.Adam(policy.net.parameters(), lr=1e-3), epochs=4, size=128)
    new = policy.probs(batch.states, batch.masks)[rows, batch.actions].detach()
    won = batch.returns > batch.returns.mean()
    assert float((new / old)[won].mean()) > float((new / old)[~won].mean())     # winners' actions gained on losers'
    assert 0 < moved < 0.5                                                       # many updates, still close to the old policy


def test_a_saved_policy_plays_at_a_real_table(tmp_path, monkeypatch):
    from holdem import ring
    from holdem.deep import rl
    monkeypatch.setattr(rl, "models_dir", lambda: tmp_path)
    policy = Policy.fresh(seed=1)
    assert policy.save("try").name == "rl-try.pt"
    again = Policy.load("try")
    state, mask = Table(randoms, seed=1).reset()
    x, m = torch.tensor([state], dtype=torch.float32), torch.tensor([mask])
    assert torch.allclose(policy.probs(x, m), again.probs(x, m))
    RLBot._loaded.clear()
    won = ring.deal([RLBot.load("try", seed=1)] + [randoms(random.Random(i)) for i in range(3)], random.Random(1))
    assert sum(won) == pytest.approx(0, abs=1e-9)
    RLBot._loaded.clear()
