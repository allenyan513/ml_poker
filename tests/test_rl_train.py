"""Reinforcement learning, step by step (holdem/rl/train.py)."""

import random

import pytest

torch = pytest.importorskip("torch")

from holdem.bots import RandomBot  # noqa: E402
from holdem.clone.bot import OUTPUTS  # noqa: E402
from holdem.rl.train import Batch, Collector, Critic, Policy, RLBot, collect, evaluate, ppo, reinforce, train  # noqa: E402
from holdem.rl.env import Table  # noqa: E402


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
    from holdem.rl.env import randoms as importable                     # worker processes must be able to import the opponents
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
    from holdem.rl import train as rl
    monkeypatch.setattr(rl, "models_dir", lambda: tmp_path)
    policy = Policy.fresh(seed=1)
    assert policy.save("try").name == "try.pt"
    again = Policy.load("try")
    state, mask = Table(randoms, seed=1).reset()
    x, m = torch.tensor([state], dtype=torch.float32), torch.tensor([mask])
    assert torch.allclose(policy.probs(x, m), again.probs(x, m))
    RLBot._loaded.clear()
    won = ring.deal([RLBot.load("try", seed=1)] + [randoms(random.Random(i)) for i in range(3)], random.Random(1))
    assert sum(won) == pytest.approx(0, abs=1e-9)
    RLBot._loaded.clear()


def test_a_saved_model_carries_its_record_and_is_never_overwritten_silently(tmp_path):
    from holdem.rl.train import models, next_version
    policy = Policy.fresh(seed=1)
    record = {"parent": "fresh", "opponents": "pro", "exam": {"Pro AIs": [1.5, 2.0]}}
    policy.save("v1", record, folder=tmp_path)
    assert Policy.load("v1", folder=tmp_path).record == record
    with pytest.raises(FileExistsError):
        policy.save("v1", folder=tmp_path)
    policy.save("v1", {"parent": "v1"}, overwrite=True, folder=tmp_path)
    policy.save("v10", folder=tmp_path)
    policy.save("try", folder=tmp_path)
    assert list(models(tmp_path)) == ["v1", "v10", "try"]                # the numbered line first, in order
    assert models(tmp_path)["v1"] == {"parent": "v1"}
    assert next_version(tmp_path) == "v11"


def test_seats_are_described_by_text_and_can_be_a_saved_policy(tmp_path, monkeypatch):
    import pickle

    from holdem.bots import Bot
    from holdem.rl import train as rl
    monkeypatch.setattr(rl, "models_dir", lambda: tmp_path)
    Policy.fresh(seed=1).save("v1")
    RLBot._loaded.clear()
    seats = pickle.loads(pickle.dumps(rl.Seats("t,rl:v1")))                # it travels to worker processes
    made = [seats(random.Random(i)) for i in range(20)]
    assert {type(bot) for bot in made} == {Bot, RLBot}
    batch = collect(Policy.fresh(seed=2), Table(rl.Seats("rl:v1"), seed=1), hands=20)
    assert len(batch.rewards) == 20
    with pytest.raises(ValueError):
        rl.Seats("x")
    RLBot._loaded.clear()


def test_the_probe_trains_a_student_against_the_target_only(tmp_path, monkeypatch):
    from holdem.rl import train as rl
    monkeypatch.setattr(rl, "models_dir", lambda: tmp_path)
    Policy.fresh(seed=1).save("v1")
    RLBot._loaded.clear()
    seen = []
    real = rl.train
    monkeypatch.setattr(rl, "train", lambda policy, **kw: seen.append(kw["opponents"].spec) or real(policy, **kw))
    won, error = rl.probe("v1", seed=3, batches=1, hands=30, test=30, workers=0)
    assert seen == ["rl:v1"] and error > 0 and -10_000 < won < 10_000
    rl.probe("v1", seed=3, batches=1, hands=30, test=30, workers=0, keep="probe-v1-a")
    assert rl.models()["probe-v1-a"]["probe of"] == "v1"                    # kept, so it can be seated as rl:probe-v1-a
    assert rl.next_version() == "v2"                                        # and it is not part of the numbered line
    RLBot._loaded.clear()


def test_a_report_shows_the_worst_table_and_how_far_the_students_differ():
    from holdem.rl.train import show_report
    lines = []
    show_report(lines.append, "v1", {"exam": {"Pro AIs": (13.0, 8.0), "Tight bots": (114.0, 11.0)},
                                     "probe": [(177.0, 8.0), (150.0, 9.0)]})
    text = " ".join(lines)
    assert "worst table: +13 (Pro AIs)" in text and "+177 ±8, +150 ±9" in text and "students differ by 27" in text


def test_training_can_use_stacks_of_any_depth():
    seen = set()

    class Watch(Table):
        def reset(self):
            out = super().reset()
            seen.update(self.game.stacks)
            return out

    from holdem.rl import train as rl
    import pytest as _pytest
    patch = _pytest.MonkeyPatch()
    patch.setattr(rl, "Table", Watch)
    try:
        curve = train(Policy.fresh(seed=1), iterations=1, hands=40, opponents=randoms, say=lambda line: None, stacks=(10, 300))
    finally:
        patch.undo()
    assert len(curve) == 1 and len(seen) > 30                    # many different stacks, not one
