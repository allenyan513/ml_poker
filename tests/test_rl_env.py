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


def test_stacks_can_be_drawn_per_player_and_hand_and_the_default_is_unchanged():
    from holdem.rl.env import BB, Table, randoms
    plain, again = Table(randoms, seed=3), Table(randoms, seed=3, stacks=None)
    assert [plain.reset() for _ in range(20)] == [again.reset() for _ in range(20)]       # None: the same hands as before
    env, seen, total = Table(randoms, seed=3, stacks=(10, 300)), [], 0.0
    for _ in range(300):
        state, mask = env.reset()
        start = [s + b for s, b in zip(env.game.stacks, env.game.view(0).bets)]
        done = False
        while not done:
            state, mask, reward, done = env.step(next(i for i, ok in enumerate(mask) if ok and i))   # never fold
        seen += [chips / BB for chips in start]
        assert sum(env.game.stacks) == sum(start)                                       # chips are conserved
        assert reward >= -start[0] / BB - 1e-9                                          # it cannot lose more than it had
    assert 10 <= min(seen) < 14 and 220 < max(seen) <= 300
    short = sum(1 for s in seen if s < 55) / len(seen)
    assert 0.4 < short < 0.6                                                             # even on a log scale: half below sqrt(10 * 300)
