"""Blueprint bot: real-table spots map into the blueprint, and blueprint actions turn back into legal chip amounts; it plays cautiously when nothing matches."""

import random

import pytest

from holdem.blueprint.bot import SHIPPED, BlueprintBot, _middle, blueprint_path
from holdem.bots import Bot, RandomBot
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game

META = {"sizes": "hp", "cap": 3, "stack": 200, "sb": 1, "bb": 2, "k": 10}


def bot(strategy=None, seed=1):
    return BlueprintBot(strategy or {}, META, seed)


def table(*actions, button=0, mine="Qs Jd", theirs="7c 4h", board="Qh 8c 3d 2s 2c"):
    """Heads-up, we are seat 0. Applies actions in order and returns the game."""
    g = Game(["bot", "them"], button=button)
    g.start_hand(holes={0: cards(mine), 1: cards(theirs)}, board=cards(board))
    for a in actions:
        g.apply(a)
    return g


def test_border_between_two_sizes():
    assert _middle(0.5, 1.0) == pytest.approx(0.714, abs=0.001)   # between half pot and pot: 0.71 of the pot
    assert 1.0 < _middle(1.0, 49.5) < 3.0                          # between pot and all-in: under 3 pots
    for a, b in ((0.33, 0.5), (0.5, 1.0), (1.0, 2.0)):
        assert a < _middle(a, b) < (a + b) / 2                     # below the midpoint: a big bet is more easily taken for the bigger size


def test_translate_picks_the_nearest_size():
    b = bot()
    root = b.tree.root
    assert [b.translate(root, f, False) for f in (0.1, 0.5, 0.7, 0.75, 1.0, 2.5, 3.5, 40)] == \
        ["h", "h", "h", "p", "p", "p", "a", "a"]
    assert b.translate(root, 0.5, True) == "a"                     # really all-in: all-in whatever the size
    assert b.translate(b.tree.at("a"), 1.0, False) is None         # the blueprint thinks the opponent is all-in, no more raising
    capped = b.tree.at("hhh")                                      # the raise cap for this street is reached: only all-in is left in the blueprint
    assert b.translate(capped, 0.5, False) == "a"


@pytest.mark.parametrize("to,letter", [(4, "h"), (5, "p"), (6, "p"), (13, "p"), (14, "a"), (60, "a")])
def test_locate_follows_the_opponents_raise(to, letter):
    g = table(RAISE(to), button=1)                                 # the opponent is the small blind and opens by raising to `to`; our turn (big blind)
    node = bot().locate(g.view(0))
    assert node.history == letter and node.player == 1


def test_locate_walks_through_streets():
    g = table(RAISE(6), CALL, RAISE(6), button=0)                  # we raise to 6 from the small blind, the opponent calls; on the flop the opponent bets 6 (half pot)
    b = bot()
    node = b.locate(g.view(0))
    assert node.history == "pc/h" and node.player == 0 and node.street == 1
    g = table(CALL, CHECK, CHECK, CHECK, button=1)                 # the opponent limps from the small blind, we check; both check the flop; we act first on the turn
    assert g.to_act == 0 and g.street == 2
    node = b.locate(g.view(0))
    assert node.history == "cx/xx/" and node.player == 1 and node.street == 2


def test_locate_knows_an_all_in():
    g = table(RAISE(200), button=1)
    b = bot()
    node = b.locate(g.view(0))
    assert node.history == "a" and b.tree.expand(node).actions == ("f", "c")


def test_actions_become_legal_chip_amounts():
    b = bot()
    view = table(button=0).view(0)                                 # we are the small blind and act first: pot 3, 1 to call
    assert b.realize("h", view) == RAISE(4)                        # half pot: the pot is 4 after calling, add 2
    assert b.realize("p", view) == RAISE(6)                        # pot: add 4, which makes 3 big blinds
    assert b.realize("a", view) == RAISE(200)
    assert b.realize("c", view) == CALL and b.realize("f", view) == FOLD
    view = table(RAISE(6), CALL, CHECK, button=0).view(0)          # flop, pot 12, the opponent checks
    assert b.realize("h", view) == RAISE(6) and b.realize("p", view) == RAISE(12)
    assert b.realize("x", view) == CHECK and b.realize("f", view) == CHECK   # never fold when the card is free
    view = table(RAISE(200), button=1).view(0)                     # the opponent is all-in: no raise possible
    assert b.realize("p", view) == CALL and b.realize("a", view) == CALL


def test_act_follows_the_table():
    view = table(RAISE(6), CALL, CHECK, button=0).view(0)
    b = bot()
    key = b.key(view, b.locate(view))
    assert key == f"b{b.bucket(view)}:pc/x" and b.bucket(view) >= 7       # top pair: in a high bucket
    assert bot({key: {"p": 1000}}).act(view) == RAISE(12)
    assert bot({key: {"x": 1000}}).act(view) == CHECK
    mixed = {bot({key: {"x": 500, "p": 500}}, seed).act(view) for seed in range(30)}
    assert mixed == {CHECK, RAISE(12)}
    preflop = table(button=0).view(0)
    assert bot({"QJo:": {"a": 1000}}).act(preflop) == RAISE(200)           # preflop looks up by the 169 classes


def test_off_tree_falls_back_to_careful_play():
    b = bot()
    # Four minimum raises back and forth preflop: over the blueprint's cap of 3 per street, so the 4th can only be read as all-in
    g = table(RAISE(4), RAISE(6), RAISE(8), RAISE(10), button=0)
    node = b.locate(g.view(0))
    assert node.history.endswith("a") and b.tree.expand(node).actions == ("f", "c")
    g.apply(CALL)                                                  # we call; the blueprint thinks it is showdown, the real table still has a flop to play
    g.apply(CHECK)
    view = g.view(0)
    assert b.locate(view) is None
    assert b.act(view) == CHECK and b.counts == {"decisions": 1, "off_tree": 1, "unseen": 0}
    g.apply(CHECK)
    g.apply(RAISE(10))                                             # on the turn the opponent bets half pot, we have top pair
    assert b.act(g.view(0)) == CALL
    weak = table(RAISE(4), RAISE(6), RAISE(8), RAISE(10), CALL, RAISE(20), button=0, mine="7s 4d", theirs="Ac Ad")
    assert b.act(weak.view(0)) == FOLD                             # missed everything: fold


def test_unseen_infoset_also_falls_back():
    b = bot({})                                                    # an empty blueprint: it has never seen any infoset
    assert b.act(table(button=0, mine="As Ad").view(0)) == CALL     # AA in the small blind, 1 chip to call: call
    assert b.act(table(RAISE(200), button=1, mine="7s 2d").view(0)) == FOLD
    assert b.counts["unseen"] == 2 and b.counts["off_tree"] == 0


def test_cannot_see_hidden_cards():
    """With the opponent's hole cards and the undealt cards swapped out, the decision must be exactly the same (same rule as for the rule-based bots)."""
    def spot(their_hole, future):
        g = Game(["bot", "them"], button=0)
        g.start_hand(holes={0: cards("Qs Jd"), 1: cards(their_hole)}, board=cards("Qh 8c 3d " + future))
        for a in (CALL, RAISE(6), CALL, RAISE(8)):
            g.apply(a)
        return g.view(0)

    a, b = spot("Ah Ad", "2s 2c"), spot("7c 4h", "Kc Ks")
    assert a == b
    for seed in range(10):
        assert BlueprintBot.load(seed=seed).act(a) == BlueprintBot.load(seed=seed).act(b)


def test_only_plays_heads_up():
    g = Game(["bot", "x", "y"], button=0)
    g.start_hand()
    with pytest.raises(ValueError):
        bot().act(g.view(g.to_act))


def test_shipped_blueprint_plays_legal_poker():
    assert blueprint_path() == SHIPPED and SHIPPED.exists()
    assert blueprint_path("hp3-k10").parts[-3:] == ("blueprints", "hp3-k10", "strategy.json.gz")
    with pytest.raises(FileNotFoundError):
        BlueprintBot.load("/nonexistent/strategy.json.gz")
    ai = BlueprintBot.load(seed=1)
    assert (ai.rules.sizes, ai.rules.cap, ai.buckets.k, ai.name) == ("p", 3, 10, "p3-k10")
    rng = random.Random(2)
    for hand in range(150):                                        # against the rule-based bot and the random one: no engine error, chips are conserved
        other = (Bot("l", seed=hand), Bot("t", seed=hand), RandomBot(seed=hand))[hand % 3]
        g = Game(["bot", "them"], button=hand % 2)
        g.start_hand(holes=None)
        while not g.hand_over:
            g.apply((ai if g.to_act == 0 else other).act(g.view(g.to_act)))
        assert sum(g.result.deltas) == 0
    assert ai.counts["decisions"] > 150 and ai.counts["unseen"] == 0
    assert ai.counts["off_tree"] < 0.1 * ai.counts["decisions"]
