"""缩小版的单挑无限注德州：真的牌、真的比牌器，下注只能用 betting.py 里那几种尺寸。

按 toy/base.py 的同一个接口写，所以抽样 CFR 不用改就能在上面跑。和小游戏的两点不同：

- 发牌的可能性多到列不出来，所以只提供 draw()（直接抽一种），没有 chance() 的完整列表。
  这意味着走遍整棵树的东西（原版 CFR、可剥削度）在这里用不了，只能抽样。
- 一开始就把 9 张牌（两人各 2 张 + 5 张公共牌）发好放进状态里，公共牌打到哪条街才“翻开”几张。
  这样牌局中途不用再发牌，决策点里只放当时看得到的牌。

状态 = (9 张牌, 下注树上的点)。输赢的单位是大盲。

这一步（第三阶段第 3 步）只做了下注的抽象。牌还没有抽象：决策点里写的是具体的每一张牌，
所以决策点多到天文数字，训练不出东西。第 4 步用 cards= 这个参数把相近的牌并成一类。

    uv run tree                    # 几种下注方案各有多大
    uv run tree --hand             # 按默认方案随机走一手，每一步是多少筹码
    uv run tree --speed            # 抽样 CFR 在各方案上每轮走多少局面、每秒多少轮
"""

from __future__ import annotations

import random

from .betting import ACTION_NAMES, SIZES, STREET_NAMES, Rules, Tree, moves, start
from .cards import code, evaluate, pretty
from .preflop import hand_class
from .toy.base import CHANCE

SHOWN = (0, 3, 4, 5)  # 每条街翻开几张公共牌
_DECK = list(range(52))


def exact_cards(hole: tuple[int, int], board: tuple[int, ...]) -> str:
    """不做任何抽象：把看得到的每一张牌都写进决策点。翻前用 169 类（不丢信息）。"""
    if not board:
        return hand_class(*hole)
    mine = "".join(code(c) for c in sorted(hole, reverse=True))
    flop = "".join(code(c) for c in sorted(board[:3], reverse=True))
    return mine + "|" + flop + "".join(code(c) for c in board[3:])


class HeadsUp:
    name = "hunl"
    action_names = ACTION_NAMES

    def __init__(self, rules: Rules = Rules(), cards=exact_cards):
        self.rules = rules
        self.tree = Tree(rules)
        self._judged, self._winner = None, 0
        self.cards = cards  # (底牌, 看得到的公共牌) -> 写进决策点的字符串；第 4 步在这里换成分档
        self.title = f"单挑无限注德州（{rules.stack // rules.bb} 个大盲，下注方案 {describe_rules(rules)}）"

    def root(self):
        return (None, self.tree.root)

    def is_over(self, s) -> bool:
        return s[1].over != 0

    def player(self, s) -> int:
        return CHANCE if s[0] is None else s[1].player

    def chance(self, s):
        raise TypeError("发牌的可能性太多，列不出来；这个游戏只能抽样（draw）")

    def draw(self, s, rng: random.Random):
        """发牌：小盲 2 张、大盲 2 张、公共牌 5 张，一次发好。"""
        return tuple(rng.sample(_DECK, 9))

    def actions(self, s) -> tuple[str, ...]:
        return self.tree.expand(s[1]).actions

    def next(self, s, a):
        if s[0] is None:
            return (a, s[1])
        return (s[0], self.tree.expand(s[1]).children[a])

    def payoff(self, s) -> tuple[float, float]:
        deal, node = s
        bb = self.rules.bb
        if node.over == 1:  # 有人弃牌：输掉已经放进去的
            lost = node.put[node.folder] / bb
            return (-lost, lost) if node.folder == 0 else (lost, -lost)
        if deal is not self._judged:  # 同一手牌会走到很多个摊牌的结局：比一次牌就够了
            board = list(deal[4:9])
            mine, theirs = evaluate(list(deal[0:2]) + board), evaluate(list(deal[2:4]) + board)
            self._judged, self._winner = deal, (mine > theirs) - (mine < theirs)
        won = self._winner * node.put[0] / bb  # 摊牌时两人投入相同
        return (won, -won)

    def infoset(self, s) -> str:
        """当前玩家看得到的：自己的底牌、已经翻开的公共牌、所有动作。"""
        deal, node = s
        p = node.player
        return self.cards(deal[2 * p:2 * p + 2], deal[4:4 + SHOWN[node.street]]) + ":" + node.history

    # ---- 给人看的 ----

    def hand(self, s, player: int) -> str:
        return " ".join(pretty(c) for c in s[0][2 * player:2 * player + 2])

    def board(self, s) -> str:
        return " ".join(pretty(c) for c in s[0][4:4 + SHOWN[s[1].street]])


def describe_rules(rules: Rules) -> str:
    names = [ACTION_NAMES[n] for n in rules.sizes] + ["全下"]
    return "、".join(names) + (f"，每条街最多加注 {rules.cap} 次" if rules.sizes else "")


# 不做牌的抽象时，每条街一个玩家能看到多少种不同的牌：自己 2 张 × 公共牌
# 翻前 169 类；翻牌 1326 × C(50,3)；转牌再 × 47；河牌再 × 46（公共牌的先后顺序不同算不同）
CARD_STATES = (169, 1326 * 19600, 1326 * 19600 * 47, 1326 * 19600 * 47 * 46)

MENU = [  # 拿来比较的几种下注方案：(尺寸, 每条街最多加注几次)
    ("", 0), ("p", 1), ("p", 3), ("hp", 1), ("hp", 2), ("hp", 3), ("thp", 3), ("thqpd", 3),
]


_DEMO_WEIGHT = {"f": 1, "a": 0.5}


def _big(n: float) -> str:
    """大数写成 '3.7 万'、'2.1 亿' 这样。"""
    for unit, name in ((1e16, "亿亿"), (1e12, "万亿"), (1e8, "亿"), (1e4, "万")):
        if n >= unit:
            return f"{n / unit:.1f} {name}"
    return f"{n:.0f}"


def show_menu(say) -> None:
    say("下注方案越细，下注树越大。每格是“需要做决定的下注局面”有多少个（不含牌）：")
    say()
    say(f"  {'方案':<8}{'翻前':>8}{'翻牌':>9}{'转牌':>10}{'河牌':>11}{'合计':>12}   允许的下注")
    for sizes, cap in MENU:
        rules = Rules(sizes=sizes, cap=cap)
        c = Tree(rules).count()
        tag = f"{sizes or '-'}/{cap}"
        d = c["decisions"]
        say(f"  {tag:<10}{d[0]:>8,}{d[1]:>11,}{d[2]:>12,}{d[3]:>13,}{sum(d):>14,}   {describe_rules(rules)}")
    say()
    rules = Rules()
    d = Tree(rules).count()["decisions"]
    exact = sum(n * k for n, k in zip(d, CARD_STATES))
    say(f"默认方案是 {rules.sizes}/{rules.cap}。对比真引擎：加注可以是任何整数，光小盲翻前第一个动作就有 199 种"
        f"（弃牌、跟注、加注到 4～200），这里只有 {len(moves(rules, start(rules)))} 种。")
    say()
    say("下注树只是一半。每个下注局面还要乘上“手里和桌上是什么牌”：")
    say(f"  不做牌的抽象：{_big(d[0] * 169)} （翻前）+ 翻牌后 {_big(exact - d[0] * 169)} 个决策点，训练不动。")
    for buckets in (50, 200, 1000):
        total = d[0] * 169 + sum(d[1:]) * buckets
        say(f"  翻牌后每条街把牌并成 {buckets:>4} 档：{_big(total)} 个决策点。")
    say("牌怎么并是第 4 步的事。")


def walk_hand(rules: Rules, rng: random.Random, say) -> None:
    """随机走一手：每一步轮到谁、能做什么、选了什么、底池多少。"""
    game = HeadsUp(rules)
    s = game.next(game.root(), game.draw(game.root(), rng))
    seats = ("小盲", "大盲")
    say(f"{game.title}")
    say(f"小盲的牌 {game.hand(s, 0)}，大盲的牌 {game.hand(s, 1)}。筹码单位：大盲 = {rules.bb}，每人 {rules.stack}。")
    street = -1
    while not game.is_over(s):
        node = s[1]
        if node.street != street:
            street = node.street
            say()
            say(f"── {STREET_NAMES[street]} ── 底池 {sum(node.put)}" + (f"，公共牌 {game.board(s)}" if street else ""))
        acts = game.actions(s)
        a = rng.choices(acts, weights=[_DEMO_WEIGHT.get(x, 3) for x in acts])[0]  # 演示用：少弃牌、少全下，好走远一点
        menu = "  ".join(f"{x} {ACTION_NAMES[x]}" + (f"到{node.amounts[x]}" if x in SIZES or x == "a" else "") for x in acts)
        say(f"  {seats[node.player]}可选：{menu}")
        say(f"      选了 {a}（{ACTION_NAMES[a]}），决策点编号 {game.infoset(s)}")
        s = game.next(s, a)
    node = s[1]
    won = game.payoff(s)
    say()
    if node.over == 1:
        say(f"{seats[node.folder]}弃牌。")
    else:
        full = " ".join(pretty(c) for c in s[0][4:])
        say(f"摊牌，公共牌 {full}。")
    say(f"结果：小盲 {won[0]:+g} 个大盲，大盲 {won[1]:+g} 个大盲。动作串：{node.history}")


def speed(say, seconds: float = 3.0) -> None:
    """抽样 CFR 在每种方案上跑几秒：每轮走多少个局面，每秒多少轮。"""
    import time

    from .toy.mccfr import MCCFR

    say("抽样 CFR 在每种下注方案上各跑几秒（牌还没抽象，只看速度）：")
    say()
    say(f"  {'方案':<8}{'每轮走的局面':>12}{'每秒轮数':>10}{'每秒局面':>12}")
    for sizes, cap in MENU:
        solver = MCCFR(HeadsUp(Rules(sizes=sizes, cap=cap)), seed=1)
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            solver.run(20)
        spent = time.perf_counter() - started
        tag = f"{sizes or '-'}/{cap}"
        say(f"  {tag:<10}{solver.nodes / solver.iterations:>14,.0f}{solver.iterations / spent:>14,.0f}{solver.nodes / spent:>16,.0f}")
    say()
    say("每轮走的局面数只和下注方案有关，和牌怎么抽象无关：自己的每个下注选择都要试一遍。")


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="tree", description="缩小版单挑德州的下注树")
    parser.add_argument("--sizes", default="hp", help="允许的下注尺寸：t 三分之一池 h 半池 q 四分之三池 p 满池 d 两倍池（默认 hp）")
    parser.add_argument("--cap", type=int, default=3, help="每条街最多几次带尺寸的下注 / 加注（默认 3）")
    parser.add_argument("--hand", action="store_true", help="按这个方案随机走一手")
    parser.add_argument("--speed", action="store_true", help="量抽样 CFR 在各方案上的速度")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    if args.hand:
        walk_hand(rules, random.Random(args.seed), say)
    elif args.speed:
        speed(say)
    else:
        show_menu(say)


if __name__ == "__main__":
    main()
