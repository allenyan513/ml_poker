"""Phase 4, step 6: the network bot. A spot at the real table becomes the infoset the network knows (exactly as in training);
the network's probabilities become legal chip amounts; it cannot see cards it should not; it works in the arena and on the command line. Skipped automatically without PyTorch."""

import io
import random

import pytest

from holdem.blueprint.betting import Rules
from holdem.bots import Bot, RandomBot
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game


@pytest.fixture(scope="module")
def A():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from holdem.deepcfr import bot as module
    return module


class Fixed:
    """A fake network: whatever the infoset, it puts all probability on the first legal action in want; records what it was asked."""

    def __init__(self, rules, *want):
        from holdem.deepcfr.game import StateEncoder
        self.encoder = StateEncoder(rules)
        self.want, self.asked = want, []

    def ask(self, key, acts):
        self.asked.append((key, tuple(acts)))
        pick = next(a for a in self.want if a in acts)
        return {a: float(a == pick) for a in acts}


def table(*actions, button=0, mine="Qs Jd", theirs="7c 4h", board="Qh 8c 3d 2s 2c"):
    g = Game(["bot", "them"], button=button)
    g.start_hand(holes={0: cards(mine), 1: cards(theirs)}, board=cards(board))
    for a in actions:
        g.apply(a)
    return g


def test_key_on_the_real_table_equals_the_training_key(A):
    """Play a hand in the training game, replay the same hand on the real engine: at every infoset, the name the bot builds equals the training one."""
    from holdem.deepcfr.game import raw_game
    rules = Rules(sizes="p", cap=3)
    game, rng = raw_game(rules), random.Random(5)
    bots = [A.NetBot(Fixed(rules, "x", "c")) for _ in (0, 1)]
    checked = 0
    for _ in range(200):
        s = game.next(game.root(), game.draw(game.root(), rng))
        deal = s[0]
        real = Game(["small blind", "big blind"], button=0)
        real.start_hand(holes={0: list(deal[0:2]), 1: list(deal[2:4])}, board=list(deal[4:9]))
        while not game.is_over(s):
            seat = s[1].player
            view = real.view(seat)
            node = bots[seat].locate(view)
            assert node is not None and node.history == s[1].history
            assert bots[seat].key(view, node) == game.infoset(s)
            checked += 1
            a = rng.choice(game.actions(s))
            real.apply({"f": FOLD, "x": CHECK, "c": CALL}.get(a) or RAISE(s[1].amounts[a]))
            s = game.next(s, a)
    assert checked > 500


def test_act_asks_the_network_and_turns_the_answer_into_chips(A):
    rules = Rules(sizes="p", cap=3)
    view = table(RAISE(6), CALL, CHECK, button=0).view(0)          # flop, pot 12, opponent checked, our turn
    net = Fixed(rules, "p")
    assert A.NetBot(net).act(view) == RAISE(12)                    # pot-sized
    assert net.asked == [("QsJdQh8c3d:pc/x", ("x", "p", "a"))]     # higher hole card first, only the 3 visible board cards
    assert A.NetBot(Fixed(rules, "a")).act(view) == RAISE(194)
    assert A.NetBot(Fixed(rules, "x")).act(view) == CHECK
    facing = table(RAISE(200), button=1).view(0)                   # opponent is all-in
    net = Fixed(rules, "f", "c")
    assert A.NetBot(net).act(facing) == FOLD and net.asked == [("QsJd:a", ("f", "c"))]


def test_mixed_answers_are_sampled(A):
    class Half(Fixed):
        def ask(self, key, acts):
            return {a: 0.5 * (a in "xp") for a in acts}

    view = table(RAISE(6), CALL, CHECK, button=0).view(0)
    seen = {A.NetBot(Half(Rules(sizes="p", cap=3)), seed).act(view) for seed in range(30)}
    assert seen == {CHECK, RAISE(12)}


def test_off_tree_falls_back_without_asking(A):
    net = Fixed(Rules(sizes="p", cap=3), "c")
    bot = A.NetBot(net)
    g = table(RAISE(4), RAISE(6), RAISE(8), RAISE(10), CALL, CHECK, button=0)   # 4 raises on one street: over the cap
    assert bot.locate(g.view(0)) is None and bot.act(g.view(0)) == CHECK
    assert bot.counts == {"decisions": 1, "off_tree": 1, "unseen": 0} and net.asked == []


def test_cannot_see_hidden_cards(A):
    """With the opponent's hole cards and the undealt cards swapped out, the decision must be exactly the same."""
    def spot(their_hole, future):
        g = Game(["bot", "them"], button=0)
        g.start_hand(holes={0: cards("Qs Jd"), 1: cards(their_hole)}, board=cards("Qh 8c 3d " + future))
        for a in (CALL, RAISE(6), CALL, RAISE(8)):
            g.apply(a)
        return g.view(0)

    a, b = spot("Ah Ad", "2s 2c"), spot("7c 4h", "Kc Ks")
    assert a == b
    for seed in range(10):
        assert A.NetBot.load(seed=seed).act(a) == A.NetBot.load(seed=seed).act(b)


def test_only_plays_heads_up(A):
    g = Game(["bot", "x", "y"], button=0)
    g.start_hand()
    with pytest.raises(ValueError):
        A.NetBot(Fixed(Rules(sizes="p", cap=3), "c")).act(g.view(g.to_act))


def test_shipped_model_plays_legal_poker(A):
    assert A.policy_path() == A.SHIPPED and A.SHIPPED.exists()
    assert A.policy_path("p3-deep").parts[-4:] == ("models", "deepcfr", "p3-deep", "policy.pt")
    with pytest.raises(FileNotFoundError):
        A.NetBot.load("/nonexistent/policy.pt")
    ai = A.NetBot.load(seed=1)
    assert (ai.rules.sizes, ai.rules.cap, ai.name) == ("p", 3, "p3-deep")
    assert A.NetBot.load(seed=2).player is ai.player                # the model file is read only once per process
    for hand in range(150):                                        # vs rule-based bots and random play: no engine errors, chips conserved
        other = (Bot("l", seed=hand), Bot("t", seed=hand), RandomBot(seed=hand))[hand % 3]
        g = Game(["bot", "them"], button=hand % 2)
        g.start_hand(holes=None)
        while not g.hand_over:
            g.apply((ai if g.to_act == 0 else other).act(g.view(g.to_act)))
        assert sum(g.result.deltas) == 0
    assert ai.counts["decisions"] > 150 and ai.counts["unseen"] == 0   # the network has an answer for any cards


def test_shipped_model_answers_like_the_abstract_player(A):
    """Same infoset: the probabilities the bot gets at the real table are the ones NetPlayer gives on the training side."""
    ai = A.NetBot.load(seed=1)
    view = table(RAISE(6), CALL, CHECK, button=0).view(0)
    probs = ai.probs(view, ai.locate(view))
    assert set(probs) == {"x", "p", "a"} and sum(probs.values()) == pytest.approx(1.0)
    assert probs == ai.player.ask("QsJdQh8c3d:pc/x", ("x", "p", "a"))


def test_arena_knows_the_network(A):
    from holdem.arena import label, make_bot, match
    assert isinstance(make_bot("net", 1), A.NetBot)
    assert (label("net"), label("net:p3-deep")) == ("Network", "Network (p3-deep)")
    with pytest.raises(FileNotFoundError):
        make_bot("net:no-such-model", 1)
    r = match("net", "random", 1500, seed=1, workers=1)
    assert r == match("net", "random", 1500, seed=1, workers=1)     # the result is reproducible
    assert r["mean"] > 2 * r["se"] and r["mean"] > 0.5              # beats random play on the real engine, and not by luck
    c = r["counts"]
    assert c["decisions"] > 3000 and c["unseen"] == 0 and c["off_tree"] < 0.1 * c["decisions"]


def test_cli(A, monkeypatch):
    from holdem import cli
    from holdem.deepcfr.cfr import main
    out = io.StringIO()
    main(["arena", "--vs", "random,bp", "--deals", "30", "--workers", "1"], out)
    text = out.getvalue()
    assert "Network vs 2 opponents" in text and "Random" in text and "Blueprint" in text and "left the betting tree it knows" in text
    called = []
    monkeypatch.setattr(cli, "main", lambda argv, out=None: called.append(argv))
    main(["play", "--seed", "6"], out)                              # deep play is just poker --bots n
    assert called == [["--bots", "n", "--seed", "6"]]


def test_poker_cli_takes_the_network_as_an_opponent(A, tmp_path):
    import json

    from holdem.cli import main
    feed = iter(["c", ""] * 40)
    out = io.StringIO()

    def fake_input(prompt=""):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError

    main(["--bots", "n", "--seed", "6", "--fast", "--log-dir", str(tmp_path)], input_fn=fake_input, out=out)
    text = out.getvalue()
    assert "New game: You vs Bot (Network AI)" in text and "Bot · Network AI" in text and "This game's results" in text
    records = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert records[0]["players"] == ["human", "n"] and all(sum(r["deltas"]) == 0 for r in records)
    with pytest.raises(SystemExit):
        main(["--bots", "tn"], input_fn=fake_input, out=io.StringIO())   # the Network AI only plays heads-up
