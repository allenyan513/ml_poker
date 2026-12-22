"""蓝图机器人：真牌桌上的局面能对应到蓝图里，蓝图的动作能变回合法的筹码数；对不上时保守地打。"""

import random

import pytest

from holdem.agent import SHIPPED, BlueprintBot, _middle, blueprint_path
from holdem.bots import Bot, RandomBot
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game

META = {"sizes": "hp", "cap": 3, "stack": 200, "sb": 1, "bb": 2, "k": 10}


def bot(strategy=None, seed=1):
    return BlueprintBot(strategy or {}, META, seed)


def table(*actions, button=0, mine="Qs Jd", theirs="7c 4h", board="Qh 8c 3d 2s 2c"):
    """单挑，0 号是我们。按顺序执行 actions，返回牌局。"""
    g = Game(["bot", "them"], button=button)
    g.start_hand(holes={0: cards(mine), 1: cards(theirs)}, board=cards(board))
    for a in actions:
        g.apply(a)
    return g


def test_border_between_two_sizes():
    assert _middle(0.5, 1.0) == pytest.approx(0.714, abs=0.001)   # 半池和满池之间：0.71 个底池
    assert 1.0 < _middle(1.0, 49.5) < 3.0                          # 满池和全下之间：不到 3 个底池
    for a, b in ((0.33, 0.5), (0.5, 1.0), (1.0, 2.0)):
        assert a < _middle(a, b) < (a + b) / 2                     # 比中点偏小：大注更容易被认成大的


def test_translate_picks_the_nearest_size():
    b = bot()
    root = b.tree.root
    assert [b.translate(root, f, False) for f in (0.1, 0.5, 0.7, 0.75, 1.0, 2.5, 3.5, 40)] == \
        ["h", "h", "h", "p", "p", "p", "a", "a"]
    assert b.translate(root, 0.5, True) == "a"                     # 真的全下了：不管多大都是全下
    assert b.translate(b.tree.at("a"), 1.0, False) is None         # 蓝图认为对手已经全下，不能再加注
    capped = b.tree.at("hhh")                                      # 这条街加注次数到上限了：蓝图里只剩全下
    assert b.translate(capped, 0.5, False) == "a"


@pytest.mark.parametrize("to,letter", [(4, "h"), (5, "p"), (6, "p"), (13, "p"), (14, "a"), (60, "a")])
def test_locate_follows_the_opponents_raise(to, letter):
    g = table(RAISE(to), button=1)                                 # 对手是小盲，开局加注到 to；轮到我们（大盲）
    node = bot().locate(g.view(0))
    assert node.history == letter and node.player == 1


def test_locate_walks_through_streets():
    g = table(RAISE(6), CALL, RAISE(6), button=0)                  # 我们小盲加到 6，对手跟；翻牌对手下注 6（半池）
    b = bot()
    node = b.locate(g.view(0))
    assert node.history == "pc/h" and node.player == 0 and node.street == 1
    g = table(CALL, CHECK, CHECK, CHECK, button=1)                 # 对手小盲平跟，我们过牌；翻牌两人都过牌；转牌我们先行动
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
    view = table(button=0).view(0)                                 # 我们是小盲，第一个行动：底池 3，要补 1
    assert b.realize("h", view) == RAISE(4)                        # 半池：补齐后底池 4，加 2
    assert b.realize("p", view) == RAISE(6)                        # 满池：加 4，也就是 3 个大盲
    assert b.realize("a", view) == RAISE(200)
    assert b.realize("c", view) == CALL and b.realize("f", view) == FOLD
    view = table(RAISE(6), CALL, CHECK, button=0).view(0)          # 翻牌，底池 12，对手过牌
    assert b.realize("h", view) == RAISE(6) and b.realize("p", view) == RAISE(12)
    assert b.realize("x", view) == CHECK and b.realize("f", view) == CHECK   # 能免费看牌就不弃
    view = table(RAISE(200), button=1).view(0)                     # 对手全下：加不了注
    assert b.realize("p", view) == CALL and b.realize("a", view) == CALL


def test_act_follows_the_table():
    view = table(RAISE(6), CALL, CHECK, button=0).view(0)
    b = bot()
    key = b.key(view, b.locate(view))
    assert key == f"b{b.bucket(view)}:pc/x" and b.bucket(view) >= 7       # 顶对：在高的档
    assert bot({key: {"p": 1000}}).act(view) == RAISE(12)
    assert bot({key: {"x": 1000}}).act(view) == CHECK
    mixed = {bot({key: {"x": 500, "p": 500}}, seed).act(view) for seed in range(30)}
    assert mixed == {CHECK, RAISE(12)}
    preflop = table(button=0).view(0)
    assert bot({"QJo:": {"a": 1000}}).act(preflop) == RAISE(200)           # 翻前按 169 类查


def test_off_tree_falls_back_to_careful_play():
    b = bot()
    # 翻前互相最小加注 4 次：超过蓝图每条街 3 次的上限，第 4 次只能被当成全下
    g = table(RAISE(4), RAISE(6), RAISE(8), RAISE(10), button=0)
    node = b.locate(g.view(0))
    assert node.history.endswith("a") and b.tree.expand(node).actions == ("f", "c")
    g.apply(CALL)                                                  # 我们跟了；蓝图以为要摊牌了，真牌桌上还要打翻牌
    g.apply(CHECK)
    view = g.view(0)
    assert b.locate(view) is None
    assert b.act(view) == CHECK and b.counts == {"decisions": 1, "off_tree": 1, "unseen": 0}
    g.apply(CHECK)
    g.apply(RAISE(10))                                             # 转牌对手下注半池，我们有顶对
    assert b.act(g.view(0)) == CALL
    weak = table(RAISE(4), RAISE(6), RAISE(8), RAISE(10), CALL, RAISE(20), button=0, mine="7s 4d", theirs="Ac Ad")
    assert b.act(weak.view(0)) == FOLD                             # 什么都没中：弃牌


def test_unseen_infoset_also_falls_back():
    b = bot({})                                                    # 空的蓝图：哪个决策点都没见过
    assert b.act(table(button=0, mine="As Ad").view(0)) == CALL     # 小盲拿 AA，补 1 个筹码：跟
    assert b.act(table(RAISE(200), button=1, mine="7s 2d").view(0)) == FOLD
    assert b.counts["unseen"] == 2 and b.counts["off_tree"] == 0


def test_cannot_see_hidden_cards():
    """对手的底牌和还没发的牌换掉以后，决定必须一模一样（和规则机器人同一条规矩）。"""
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
    for hand in range(150):                                        # 对规则机器人和乱打的：引擎不报错、筹码守恒
        other = (Bot("l", seed=hand), Bot("t", seed=hand), RandomBot(seed=hand))[hand % 3]
        g = Game(["bot", "them"], button=hand % 2)
        g.start_hand(holes=None)
        while not g.hand_over:
            g.apply((ai if g.to_act == 0 else other).act(g.view(g.to_act)))
        assert sum(g.result.deltas) == 0
    assert ai.counts["decisions"] > 150 and ai.counts["unseen"] == 0
    assert ai.counts["off_tree"] < 0.1 * ai.counts["decisions"]
