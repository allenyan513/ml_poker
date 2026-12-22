"""下注抽象：把无限注的下注缩成几种固定尺寸，得到一棵数得过来的下注树。

真实的无限注里，一次下注可以是 2 到 200 之间的任何整数，每个数都是树上的一个分叉。
这里规定每次只能从几种尺寸里挑：

    f 弃牌   x 过牌   c 跟注
    t 三分之一池   h 半池   q 四分之三池   p 满池   d 两倍池      （用哪几种由 Rules.sizes 决定）
    a 全下

“半池”的意思：先把要跟的补齐，再加上此时底池的一半。没人下注时就是下注半个底池。
每条街最多 cap 次带尺寸的下注 / 加注；全下不受这个限制，只要对手还有筹码就能全下。

这个模块只管下注，不管牌：一个下注局面（Node）由“前面的动作串”完全决定，
比如 "pc/xh" = 翻前小盲加注满池、大盲跟注；翻牌大盲过牌、小盲下注半池。
筹码的单位和第一阶段的引擎一样（默认每人 200，小盲 1，大盲 2，也就是 100 个大盲），
所以这里的每一步都能原样放进真引擎里执行（tests/test_betting.py 逐手对过账）。

单挑的位置：0 号是小盲（也是庄家），翻前先行动；翻牌后 1 号（大盲）先行动。
"""

from __future__ import annotations

from dataclasses import dataclass

SIZES = {"t": 1 / 3, "h": 1 / 2, "q": 3 / 4, "p": 1.0, "d": 2.0}
ACTION_NAMES = {"f": "弃牌", "x": "过牌", "c": "跟注", "t": "三分之一池", "h": "半池",
                "q": "四分之三池", "p": "满池", "d": "两倍池", "a": "全下"}
STREET_NAMES = ("翻前", "翻牌", "转牌", "河牌")


@dataclass(frozen=True)
class Rules:
    sizes: str = "hp"   # 允许哪几种带尺寸的下注，写成字母：h 半池、p 满池……
    cap: int = 3        # 每条街最多几次带尺寸的下注 / 加注
    stack: int = 200    # 每人的筹码
    sb: int = 1
    bb: int = 2

    def __post_init__(self):
        unknown = set(self.sizes) - set(SIZES)
        if unknown:
            raise ValueError(f"不认识的下注尺寸：{''.join(sorted(unknown))}（可选 {''.join(SIZES)}）")


# 一个下注局面的全部状态，不含牌：
# (第几条街, 0 号总投入, 1 号总投入, 0 号这条街投入, 1 号这条街投入, 这条街加注了几次,
#  最小加注增量, 这条街已有几个动作, 轮到谁, 结束方式, 谁弃牌)
# 结束方式：0 没结束，1 有人弃牌，2 摊牌
State = tuple


def start(rules: Rules) -> State:
    return (0, rules.sb, rules.bb, rules.sb, rules.bb, 0, rules.bb, 0, 0, 0, -1)


def moves(rules: Rules, st: State) -> list[tuple[str, int, State]]:
    """这个局面下能做的每个动作：(字母, 做完后自己这条街一共投入多少, 新局面)。"""
    street, put0, put1, bet0, bet1, raises, min_raise, acted, p, over, _ = st
    put, bets = (put0, put1), (bet0, bet1)
    high = max(bets)
    owe = high - bets[p]
    left = rules.stack - put[p]             # 自己手里还剩多少
    other_left = rules.stack - put[1 - p]   # 对手手里还剩多少
    out = []

    def after(to: int) -> tuple[int, int, int, int]:
        """自己这条街的投入变成 to 之后，两人的总投入和这条街投入。"""
        paid = to - bets[p]
        if p == 0:
            return put0 + paid, put1, to, bet1
        return put0, put1 + paid, bet0, to

    def closed(n0: int, n1: int) -> State:
        """这条街下注结束：有人全下或已经是河牌就摊牌，否则进下一条街，大盲先行动。"""
        if n0 >= rules.stack or n1 >= rules.stack or street == 3:
            return (street, n0, n1, 0, 0, 0, rules.bb, 0, -1, 2, -1)
        return (street + 1, n0, n1, 0, 0, 0, rules.bb, 0, 1, 0, -1)

    if owe > 0:
        out.append(("f", bets[p], (street, put0, put1, bet0, bet1, raises, min_raise, acted + 1, -1, 1, p)))
        n0, n1, b0, b1 = after(bets[p] + min(owe, left))
        if acted == 0:  # 翻前小盲只是补齐大盲：大盲还有一次说话的机会
            out.append(("c", high, (street, n0, n1, b0, b1, raises, min_raise, 1, 1 - p, 0, -1)))
        else:
            out.append(("c", high, closed(n0, n1)))
    else:
        if acted == 0:  # 第一个过牌，轮到对手
            out.append(("x", bets[p], (street, put0, put1, bet0, bet1, raises, min_raise, 1, 1 - p, 0, -1)))
        else:           # 两人都过牌（或翻前大盲过牌），这条街结束
            out.append(("x", bets[p], closed(put0, put1)))

    if left > owe and other_left > 0:  # 还能加注：自己跟完还有剩，对手也没全下
        top = bets[p] + left           # 全下时这条街的总投入
        seen = set()
        if raises < rules.cap:
            pot = put0 + put1 + owe    # 先补齐之后的底池
            for name in rules.sizes:
                to = high + max(round(SIZES[name] * pot), min_raise)
                if to >= top or to in seen:  # 大到等于全下，或者和别的尺寸撞了：不重复列
                    continue
                seen.add(to)
                n0, n1, b0, b1 = after(to)
                out.append((name, to, (street, n0, n1, b0, b1, raises + 1, max(min_raise, to - high),
                                       acted + 1, 1 - p, 0, -1)))
        n0, n1, b0, b1 = after(top)
        out.append(("a", top, (street, n0, n1, b0, b1, raises + 1, max(min_raise, top - high),
                               acted + 1, 1 - p, 0, -1)))
    return out


class Node:
    """下注树上的一个点。children 第一次用到时才展开。"""
    __slots__ = ("history", "state", "street", "player", "over", "folder", "put", "actions", "children", "amounts")

    def __init__(self, history: str, state: State):
        self.history = history
        self.state = state
        self.street = state[0]
        self.player = state[8]   # 轮到谁；结束了是 -1
        self.over = state[9]     # 0 没结束，1 有人弃牌，2 摊牌
        self.folder = state[10]
        self.put = (state[1], state[2])
        self.actions: tuple[str, ...] | None = None
        self.children: dict[str, Node] = {}
        self.amounts: dict[str, int] = {}  # 每个动作做完后，自己这条街一共投入多少

    def __repr__(self) -> str:
        return f"Node({self.history!r})"


class Tree:
    def __init__(self, rules: Rules = Rules()):
        self.rules = rules
        self.root = Node("", start(rules))

    def expand(self, node: Node) -> Node:
        if node.actions is None:
            acts = []
            for name, to, st in moves(self.rules, node.state):
                moved = st[9] == 0 and st[0] != node.street  # 进了下一条街，动作串里加一个 /
                node.children[name] = Node(node.history + name + ("/" if moved else ""), st)
                node.amounts[name] = to
                acts.append(name)
            node.actions = tuple(acts)
        return node

    def at(self, history: str) -> Node:
        """按动作串走到那个点。"""
        node = self.root
        for a in history.replace("/", ""):
            node = self.expand(node).children[a]
        return node

    def count(self) -> dict:
        """把整棵下注树数一遍：每条街有多少个需要做决定的点，有多少种结局。

        两个局面只要筹码状态一样，后面的子树就一样，所以按状态记下结果，不用真的走遍每条路。
        """
        rules = self.rules
        memo: dict[State, tuple] = {}

        def walk(st: State) -> tuple:
            if st in memo:
                return memo[st]
            if st[9]:
                result = (0, 0, 0, 0, 1 if st[9] == 1 else 0, 1 if st[9] == 2 else 0)
            else:
                total = [0] * 6
                total[st[0]] = 1
                for _, _, nxt in moves(rules, st):
                    for i, v in enumerate(walk(nxt)):
                        total[i] += v
                result = tuple(total)
            memo[st] = result
            return result

        import sys
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 10_000))
        try:
            counts = walk(self.root.state)
        finally:
            sys.setrecursionlimit(limit)
        return {"decisions": counts[:4], "folds": counts[4], "showdowns": counts[5],
                "total": sum(counts)}
