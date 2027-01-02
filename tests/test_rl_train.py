"""Reinforcement learning, step by step (holdem/rl/train.py)."""

import random

import pytest

torch = pytest.importorskip("torch")

from holdem.bots import RandomBot  # noqa: E402
from holdem.clone.bot import OUTPUTS  # noqa: E402
from holdem.rl.train import Batch, Collector, Critic, Policy, RLBot, collect, evaluate, ppo, reinforce, train  # noqa: E402
from holdem.rl.env import Table  # noqa: E402
from holdem.rl import train as rl  # noqa: E402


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


def test_groups_of_seats_keep_their_share_however_long_they_are():
    from holdem.rl import train as rl
    seats = rl.Seats("t|l,c,c,c")
    kinds = [rl.random.Random(i).choice(rl.random.Random(i).choice(seats.groups)) for i in range(400)]
    assert 0.4 < kinds.count("t") / 400 < 0.6                      # one of five kinds, but half the seats
    assert rl.Seats("t,l").groups == (("t", "l"),)                 # the old spelling is one group


def test_a_round_saves_a_version_and_its_probe_and_the_pool_grows(tmp_path, monkeypatch):
    from holdem.rl import train as rl
    monkeypatch.setattr(rl, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(rl, "exam", lambda policy: {"Pro AIs": (1.0, 2.0)})
    Policy.fresh(seed=1).save("v1")
    Policy.fresh(seed=2).save("side")                               # not numbered, not a probe: stays out of the pool
    RLBot._loaded.clear()
    assert rl.pool() == f"{rl.MIXED}|{rl.MIXED}|rl:v1"
    result = rl.round_("v1", batches=1, hands=30, test=30, workers=0)
    assert result["name"] == "v2" and result["table"] == f"{rl.MIXED}|{rl.MIXED}|rl:v1"
    assert rl.models()["v2"]["parent"] == "v1" and rl.models()["probe-v2"]["probe of"] == "v2"
    assert rl.pool() == f"{rl.MIXED}|{rl.MIXED}|rl:v1,rl:v2|rl:probe-v2"
    assert rl.round_("v2", batches=1, hands=30, test=30, workers=0)["name"] == "v3"
    RLBot._loaded.clear()


def test_seats_by_need_give_fewer_seats_to_those_the_learner_wins_from():
    needs = rl.Needs(("t", "l", "c"))
    assert needs.weights() == {"t": 1.0, "l": 1.0, "c": 1.0}                   # nothing seen yet: equal seats
    batch = rl.Batch(*(torch.zeros(0) for _ in range(5)), torch.tensor([2.0, 2.0, -1.0, 9.0]),
                     [("t", "l"), ("t",), ("l", "l"), ("c",)])
    needs.see(batch)
    assert needs.scores == {"t": 200.0, "l": 50.0, "c": 900.0}                 # bb/100 in the hands where that kind sat
    weights = needs.weights()
    assert weights["t"] == 0.25 and weights["c"] == 0.05 and 0.7 < weights["l"] < 0.71     # halves per 100 won; never below the floor
    needs.see(rl.Batch(*(torch.zeros(0) for _ in range(5)), torch.tensor([-3.0]), [("t",)]))
    assert needs.scores["t"] == -50.0 and needs.weights()["t"] == 1.0          # averaged with the batch before; losing = full weight
    assert needs.scores["c"] == 900.0                                          # not seated this batch: unchanged


def test_a_seats_table_follows_the_weights_and_the_batch_says_who_sat():
    seats = rl.Seats("t,l|c")
    seats.weights = {"t": 0.0, "l": 1.0, "c": 3.0}
    rng = random.Random(1)
    drawn = [seats(rng).kind for _ in range(400)]
    assert "t" not in drawn and 250 < drawn.count("c") < 350
    seats, needs = rl.Seats("l,c"), rl.Needs(("l", "c"))
    batch = collect(Policy.fresh(seed=2), Table(seats, seed=1), hands=30)
    assert len(batch.seated) == 30 and all(kind in ("l", "c") for kinds in batch.seated for kind in kinds)
    rl.train(Policy.fresh(seed=2), iterations=2, hands=30, opponents=seats, say=lambda line: None, needs=needs)
    assert set(seats.weights) == {"l", "c"}                                  # the table was given weights
    assert all(score is not None for score in needs.scores.values())


def test_a_larger_network_keeps_its_size_in_the_file(tmp_path):
    from holdem.clone.bot import NUMBERS
    from holdem.nets.reader import HoldemNet, sized
    small, big = HoldemNet(OUTPUTS, NUMBERS), HoldemNet(OUTPUTS, NUMBERS, trunk=64, depth=4)
    assert HoldemNet(OUTPUTS, NUMBERS, **sized({"width": 128, "dim": 32})).size == small.size     # files written before sizes were kept
    assert len(big.both) == 9 and big.both[0].in_features == 128 + 64         # four layers and the output; the reader keeps its width
    policy = Policy(big, seed=1)
    policy.save("big", {}, folder=tmp_path)
    again = Policy.load("big", seed=1, folder=tmp_path)
    assert again.net.size == big.size
    state, mask = Table(rl.Seats("c"), seed=1).reset()
    assert torch.equal(again.probs(torch.tensor([state]), torch.tensor([mask])), policy.probs(torch.tensor([state]), torch.tensor([mask])))


def test_a_widened_policy_plays_the_same_until_it_is_trained(tmp_path):
    from holdem.rl.notes import PROFILE
    env = Table(rl.Seats("l,c"), seed=1, session=20)
    state, mask = env.reset()
    old = Policy.fresh(seed=3)
    before = old.probs(torch.tensor([state]), torch.tensor([mask]))
    new = Policy(old.net, seed=3).widen()
    assert new.profiled and not Policy.fresh().profiled
    wide = torch.tensor([state + [0.7] * PROFILE])                     # whatever the notebook says: the new weights are zero
    assert torch.equal(new.probs(wide, torch.tensor([mask])), before)
    train(new, iterations=2, hands=40, opponents=rl.Seats("l,c"), say=lambda line: None, session=20)
    assert float(new.net.bets[0].weight[:, -PROFILE:].abs().sum()) > 0          # training at a profiled table moved them
    new.save("wide", {}, folder=tmp_path)
    assert Policy.load("wide", folder=tmp_path).profiled
    assert RLBot(new, seed=1).act(env.game.view(0)).kind in ("fold", "check", "call", "raise")     # as a bot: no notebook, zeros


def test_the_same_question_deals_the_same_hands_whatever_process_plays_them():
    from holdem.rl.env import randoms as importable
    policy, batches = Policy.fresh(seed=1), []
    for workers in (2, 2, 3):
        collector = Collector(importable, seed=5, workers=workers)
        try:
            batches.append((collector.collect(policy, 60).rewards, collector.collect(policy, 60).rewards))
        finally:
            collector.close()
    (first, second), (again, _), (other, _) = batches
    assert torch.equal(first, again)                                    # a new collector, new processes: the very same hands
    assert not torch.equal(first, second)                               # the next batch of one collector is new hands
    assert len(other) == 60 and not torch.equal(first, other)           # the number of workers is part of the question


def test_the_panel_grades_by_the_worst_group_and_its_held_out_players_never_train(tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "models_dir", lambda: tmp_path)
    for name, record in (("v1", {}), ("probe-v1-a", {"probe of": "v1"}), ("probe-v1-b", {"probe of": "v1"})):
        Policy.fresh(seed=1).save(name, record)
    assert "rl:probe-v1-a" in rl.pool() and "rl:probe-v1-b" not in rl.pool()
    assert all(kind in {k for _, spec in rl.PANEL for k in rl.Seats(spec).kinds} for kind in rl.HELD_OUT)
    assert rl.grade({"a": (12.0, 3.0), "b": (-40.0, 5.0), "c": (300.0, 9.0)}) == ("b", -40.0)
    assert [name for name, _ in rl.PANEL if name.endswith("*")] == ["Probe B *", "Unseen *"]


def test_a_point_of_the_curve_is_measured_once_and_counts_the_ancestors_hands(tmp_path):
    policy = Policy.fresh(seed=1)
    policy.save("v1", {"parent": "pro", "batches": 30, "hands": 40_000}, folder=tmp_path)
    policy.save("v2", {"parent": "v1", "batches": 30, "hands": 40_000}, folder=tmp_path)
    assert rl.lineage("v2", tmp_path) == ["v1", "v2"]
    assert rl.trained("v2", tmp_path) == 2_400_000
    calls = []

    def ruler(policy):
        calls.append(1)
        return {"Pro AIs": (12.0, 2.0), "v1": (-5.0, 3.0)}

    point = rl.measure("v2", tmp_path, ruler)
    assert (point["score"], point["worst"], point["hands"]) == (-5.0, "v1", 2_400_000)
    assert rl.measure("v2", tmp_path, ruler) == point and len(calls) == 1      # read from curve.json the second time
    assert [p["name"] for p in rl.read_curve(tmp_path)] == ["v2"]
