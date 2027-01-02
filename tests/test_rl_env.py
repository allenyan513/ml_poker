"""The table as a reinforcement-learning environment (holdem/env.py)."""

import random

import pytest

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


def test_a_session_keeps_the_same_players_and_a_notebook_on_them():
    made = []

    def opponents(rng):
        made.append(RandomBot(seed=rng.random()))
        return made[-1]

    env, rng = Table(opponents, sizes=(4, 4), seed=2, session=5), random.Random(1)
    tables = []
    for hand in range(10):
        _, mask = env.reset()
        tables.append(tuple(map(id, env.bots[1:])))
        done = False
        while not done:
            _, mask, _, done = env.step(rng.choice([c for c in range(OUTPUTS) if mask[c]]))
        if hand == 4:
            first = env.notes
            assert first.pages[1].hands >= 5                    # hands nobody let the learner act in are noted too
    assert len(made) == 6 and len(set(tables[:5])) == 1 and tables[5] != tables[0]     # two tables of three opponents
    assert env.notes is not first and len(env.notes.pages) == 4                        # a new table, a new notebook
    assert Table(opponents, seed=2).notes is None                                      # without sessions: no notebook


def test_a_page_counts_what_the_player_did():
    from holdem.rl.notes import Notes
    notes = Notes(3)                                    # button 0, small blind 1 (1 chip), big blind 2 (2 chips)
    notes.see(((0, 0, "raise", 6), (0, 1, "fold", 1), (0, 2, "call", 6),               # pot 13 before the flop
               (1, 2, "check", 0), (1, 0, "raise", 30), (1, 2, "fold", 0)), button=0, sb=1, bb=2)
    a, b, c = (page.rates() for page in notes.pages)
    assert (a["vpip"], a["pfr"], a["big"]) == (1.0, 1.0, 0.5)           # raised twice; 30 into 13 is larger than the pot
    assert (b["vpip"], b["folds"]) == (0.0, 0.0)                        # folding before the flop is not "folding to a bet"
    assert (c["vpip"], c["pfr"], c["folds"]) == (1.0, 0.0, 1.0)         # called, then folded to the one bet it faced
    notes.see(((0, 0, "fold", 0), (0, 1, "call", 2), (0, 2, "check", 2)), button=0, sb=1, bb=2)
    assert notes.pages[0].rates()["vpip"] == 0.5 and notes.pages[0].hands == 2
    assert notes.pages[2].rates()["vpip"] == 0.5                        # checking the big blind is not putting chips in by choice


def test_a_profiled_table_adds_the_pages_of_the_current_opponents():
    from holdem.rl.notes import PROFILE, Notes, profile
    from types import SimpleNamespace
    with pytest.raises(ValueError):
        Table(randoms, profiled=True)                                   # nobody can be known after one hand
    env, rng = Table(randoms, sizes=(3, 3), seed=4, session=50, profiled=True), random.Random(1)
    rows = []
    for _ in range(30):
        state, mask = env.reset()
        done = False
        while not done:
            rows.append(state)
            state, mask, _, done = env.step(rng.choice([c for c in range(OUTPUTS) if mask[c]]))
    assert all(len(state) == 7 + NUMBERS + PROFILE for state in rows)
    assert rows[0][-1] == 0.0 and rows[-1][-1] > 0.5                    # trust: nothing seen at first, 0.5 after 20 hands

    notes = Notes(3)
    for _ in range(20):
        notes.see(((0, 0, "raise", 6), (0, 1, "fold", 1), (0, 2, "call", 6)), button=0, sb=1, bb=2)
    view = SimpleNamespace(seat=2, in_hand=(True, True, True), history=((0, 0, "raise", 6),))
    assert profile(notes, view) == [1.0, 1.0, 0.0, 0.0, 0.5,  0.0, 0.0, 0.0, 0.0, 0.5]     # the raiser's page, then the other player's
    quiet = SimpleNamespace(seat=2, in_hand=(True, False, True), history=())
    assert profile(notes, quiet) == [0.0] * 5 + [1.0, 1.0, 0.0, 0.0, 0.5]                    # nobody has bet: the first page is empty
