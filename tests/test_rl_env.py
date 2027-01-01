"""The table as a reinforcement-learning environment (holdem/env.py)."""

import random

from holdem.bots import RandomBot
from holdem.clone.bot import NUMBERS, OUTPUTS
from holdem.rl.env import BB, HERO, Table


def randoms(rng):
    return RandomBot(seed=rng.random())


def run(env, rng, hands):
    out = []
    for _ in range(hands):
        state, mask = env.reset()
        done = False
        while not done:
            assert len(state) == 7 + NUMBERS and len(mask) == OUTPUTS and any(mask)
            assert env.game.to_act == HERO                       # the learner is only ever asked at its own turn
            state, mask, reward, done = env.step(rng.choice([c for c in range(OUTPUTS) if mask[c]]))
            assert done or reward == 0.0                         # nothing is paid before the hand ends
        assert state is None and reward == env.game.result.deltas[HERO] / BB
        out.append((env.game.n, reward))
    return out


def test_every_hand_ends_with_a_reward_at_every_table_size():
    played = run(Table(randoms, seed=3), random.Random(3), 300)
    assert {n for n, _ in played} == set(range(2, 10))
    assert all(-100 <= reward <= 800 for _, reward in played)     # at most the own stack lost, at most everyone else's won


def test_same_seed_same_hands():
    assert run(Table(randoms, seed=5), random.Random(5), 40) == run(Table(randoms, seed=5), random.Random(5), 40)


def test_fixed_table_size():
    assert {n for n, _ in run(Table(randoms, sizes=(6, 6), seed=1), random.Random(1), 30)} == {6}
