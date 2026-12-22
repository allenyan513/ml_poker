"""下注抽象：下注树的规则对、数得对，而且每一步都能原样放进第一阶段的真引擎里执行。"""

import random

import pytest

from holdem.betting import SIZES, Rules, Tree, moves, start
from holdem.game import CALL, CHECK, FOLD, RAISE, Game

tree = Tree(Rules())  # 默认：半池、满池、全下，每条街最多加注 3 次，100 个大盲


def test_first_decision():
    root = tree.expand(tree.root)
    assert root.player == 0 and root.put == (1, 2)  # 小盲先行动，盲注已经放好
    assert root.actions == ("f", "c", "h", "p", "a")
    # 满池加注 = 先补齐大盲（底池变 4），再加 4：加到 6，也就是 3 个大盲。半池正好是最小加注
    assert root.amounts == {"f": 1, "c": 2, "h": 4, "p": 6, "a": 200}


def test_limp_gives_the_big_blind_an_option():
    node = tree.at("c")
    assert node.player == 1 and node.over == 0
    assert tree.expand(node).actions == ("x", "h", "p", "a")
    flop = tree.at("cx")
    assert flop.history == "cx/" and flop.street == 1 and flop.player == 1  # 翻牌后大盲先行动


def test_streets_and_sizes():
    flop = tree.expand(tree.at("pc"))
    assert flop.history == "pc/" and flop.put == (6, 6) and flop.player == 1
    assert flop.amounts == {"x": 0, "h": 6, "p": 12, "a": 194}
    node = tree.expand(tree.at("pcxp"))  # 大盲过牌，小盲下注满池 12；大盲加注满池 = 补 12 后底池 36，再加 36
    assert node.player == 1 and node.amounts["p"] == 48
    river = tree.at("cxxxxx")
    assert river.street == 3 and river.history == "cx/xx/xx/"
    assert tree.at("cxxxxxxx").over == 2  # 河牌两人都过牌：摊牌


def test_cap_limits_sized_raises_but_not_all_in():
    node = tree.expand(tree.at("hhh"))  # 翻前已经三次带尺寸的加注
    assert node.actions == ("f", "c", "a")
    assert tree.expand(tree.at("hhhc")).actions == ("x", "h", "p", "a")  # 新的一条街重新计数


def test_all_in_and_fold_end_the_hand():
    node = tree.expand(tree.at("a"))
    assert node.actions == ("f", "c")  # 面对全下不能再加注
    called = tree.at("ac")
    assert called.over == 2 and called.put == (200, 200)
    folded = tree.at("pf")
    assert folded.over == 1 and folded.folder == 1 and folded.put == (6, 2)


def test_sizes_are_legal_and_distinct():
    rng = random.Random(1)
    big = Tree(Rules(sizes="thqpd", cap=4))
    for _ in range(300):
        node = big.root
        while not node.over:
            big.expand(node)
            raises = [node.amounts[a] for a in node.actions if a in SIZES or a == "a"]
            assert raises == sorted(set(raises))  # 没有重复的数额，越大的尺寸数额越大
            node = node.children[rng.choice(node.actions)]


def brute_force(rules: Rules) -> dict:
    """老老实实把每个点都走一遍。"""
    decisions, folds, showdowns = [0, 0, 0, 0], 0, 0
    stack = [start(rules)]
    while stack:
        st = stack.pop()
        if st[9] == 1:
            folds += 1
        elif st[9] == 2:
            showdowns += 1
        else:
            decisions[st[0]] += 1
            stack.extend(nxt for _, _, nxt in moves(rules, st))
    return {"decisions": tuple(decisions), "folds": folds, "showdowns": showdowns,
            "total": sum(decisions) + folds + showdowns}


@pytest.mark.parametrize("sizes,cap", [("", 0), ("p", 3), ("hp", 2), ("hp", 3)])
def test_count_matches_brute_force(sizes, cap):
    rules = Rules(sizes=sizes, cap=cap)
    assert Tree(rules).count() == brute_force(rules)


def test_known_sizes():
    assert Tree(Rules()).count()["decisions"] == (60, 1028, 6924, 28980)
    assert sum(Tree(Rules(sizes="", cap=0)).count()["decisions"]) == 16
    small, large = Tree(Rules(sizes="p")).count(), Tree(Rules(sizes="thqpd")).count()
    assert sum(small["decisions"]) < 36992 < sum(large["decisions"])


def test_unknown_size_is_rejected():
    with pytest.raises(ValueError):
        Rules(sizes="hz")


@pytest.mark.parametrize("rules", [
    Rules(),
    Rules(sizes="thqpd", cap=2),
    Rules(sizes="", cap=0),
    Rules(sizes="hp", cap=3, stack=40),               # 20 个大盲
    Rules(sizes="tp", cap=4, stack=31),               # 筹码是奇数
    Rules(sizes="hpd", cap=3, stack=20000, sb=50, bb=100),
])
def test_every_abstract_hand_replays_in_the_real_engine(rules):
    """随机走 300 手缩小版的牌，一步步放进真引擎：轮到的人一样、动作都合法、最后的输赢一样。"""
    rng = random.Random(7)
    small = Tree(rules)
    for hand in range(300):
        deal = rng.sample(range(52), 9)
        real = Game(["小盲", "大盲"], stack=rules.stack, sb=rules.sb, bb=rules.bb, button=0)
        real.start_hand(holes={0: deal[0:2], 1: deal[2:4]}, board=deal[4:])
        node = small.root
        while not node.over:
            small.expand(node)
            assert not real.hand_over and real.to_act == node.player
            legal = real.legal()
            assert ("f" in node.actions) == legal.fold and ("x" in node.actions) == legal.check
            a = rng.choice(node.actions)
            if a == "f":
                real.apply(FOLD)
            elif a == "x":
                real.apply(CHECK)
            elif a == "c":
                real.apply(CALL)
            else:
                assert legal.raise_min <= node.amounts[a] <= legal.raise_max
                assert (a == "a") == (node.amounts[a] == legal.raise_max)
                real.apply(RAISE(node.amounts[a]))  # 不合法的话引擎会抛 IllegalAction
            node = node.children[a]
        assert real.hand_over
        if node.over == 1:
            lost = node.put[node.folder]
            expected = (-lost, lost) if node.folder == 0 else (lost, -lost)
            assert real.result.deltas == expected and not real.result.showdown
        else:
            assert real.result.showdown and node.put[0] == node.put[1]
            assert sorted(map(abs, real.result.deltas)) in ([0, 0], [node.put[0]] * 2)
