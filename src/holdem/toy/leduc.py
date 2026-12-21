"""Leduc 扑克：比 Kuhn 大一号，已经有德州的骨架——两轮下注、一张公共牌、可以加注。

规则：
- 6 张牌：J、Q、K 各两张。两人各发 1 张底牌，各放 1 个底注。
- 第一轮下注，每次下 2；然后翻开 1 张公共牌；第二轮下注，每次下 4。
- 每轮最多一次下注加一次加注；两轮都是先手先行动。
- 摊牌：底牌和公共牌成对的赢；都没成对就比底牌大小；底牌相同则平分。

和 Kuhn 最大的不同：牌的强弱会变。拿 J 本来最小，公共牌翻出 J 就成了最大。

花色在这里没有用，所以状态里只记点数：发牌的概率按“每个点数两张”算。
按点数算有 288 个决策点；如果把 6 张牌当成各不相同来数，就是文献里常见的 936 个。

Leduc(cards="9TJQKA") 可以把牌换成更多种点数（仍是每个点数两张），规则不变、树变大：
3 种点数 1936 个局面，6 种 16291 个，13 种 166336 个。用来比较算法在大树上的表现。

状态 = (两人的底牌, 公共牌, 动作串)。动作：x 过牌、b 下注、r 加注、c 跟注、f 弃牌；
两轮之间用 / 隔开，比如 "bc/xb" = 第一轮下注、跟注；第二轮过牌、下注。
"""

from __future__ import annotations

from .base import CHANCE, Strategy, infosets

CARDS = "JQK"
DECKS = {3: "JQK", 6: "9TJQKA", 13: "23456789TJQKA"}  # 几种点数 -> 用哪些牌
ACTION_NAMES = {"x": "过牌", "b": "下注", "r": "加注", "c": "跟注", "f": "弃牌"}
BET = (2, 4)  # 第一轮、第二轮每次下多少


def _round_done(h: str) -> bool:
    return h == "xx" or h.endswith("c")


class Leduc:
    name = "leduc"
    title = "Leduc 扑克"
    action_names = ACTION_NAMES
    value_note = "最优解下先手平均每手约输 0.0856"
    default_iterations = 10_000  # --train 不给轮数时跑多少
    default_iterations_mccfr = 500_000

    def __init__(self, cards: str = CARDS):
        self.cards = cards
        n = len(cards)
        # 两张底牌的发法。3 种点数时：同点数 (2/6)×(1/5)，不同点数 (2/6)×(2/5)
        self._deals = [((a, b), (1 if a == b else 2) / (n * (2 * n - 1))) for a in range(n) for b in range(n)]
        if cards != CARDS:
            self.title = f"Leduc 扑克（{n} 种点数）"
            self.value_note = "这副牌没有现成的理论值可以对照"

    def root(self):
        return ((), -1, "")

    def is_over(self, s) -> bool:
        h = s[2]
        if h.endswith("f"):
            return True
        first, sep, second = h.partition("/")
        return bool(sep) and _round_done(second)

    def player(self, s) -> int:
        cards, board, h = s
        if not cards:
            return CHANCE
        first, sep, second = h.partition("/")
        if not sep:
            if _round_done(first):
                return CHANCE  # 第一轮打完，该翻公共牌了
            return len(first) % 2
        return len(second) % 2

    def chance(self, s):
        cards = s[0]
        if not cards:
            return self._deals
        # 剩下的牌里每个点数还有几张（3 种点数时剩 4 张）
        n = len(self.cards)
        left = [(r, 2 - (cards[0] == r) - (cards[1] == r)) for r in range(n)]
        return [(r, k / (2 * n - 2)) for r, k in left if k]

    def actions(self, s) -> tuple[str, ...]:
        cur = s[2].rpartition("/")[2]
        if cur.endswith("b"):
            return ("f", "c", "r")
        if cur.endswith("r"):
            return ("f", "c")  # 每轮只能加注一次
        return ("x", "b")

    def next(self, s, a):
        cards, board, h = s
        if not cards:
            return (a, -1, "")
        if board < 0 and _round_done(h):
            return (cards, a, h + "/")
        return (cards, board, h + a)

    def paid(self, s) -> list[int]:
        """到目前为止两人各往底池放了多少。"""
        put = [1, 1]
        for rnd, size in zip(s[2].split("/"), BET):
            for i, a in enumerate(rnd):
                p = i % 2
                if a == "b":
                    put[p] += size
                elif a == "r":
                    put[p] = put[1 - p] + size
                elif a == "c":
                    put[p] = put[1 - p]
        return put

    def payoff(self, s) -> tuple[float, float]:
        cards, board, h = s
        put = self.paid(s)
        if h.endswith("f"):
            folder = (len(h.rpartition("/")[2]) - 1) % 2
            lost = put[folder]
            return (-lost, lost) if folder == 0 else (lost, -lost)
        if cards[0] == cards[1]:
            return (0, 0)
        if cards[0] == board:
            winner = 0
        elif cards[1] == board:
            winner = 1
        else:
            winner = 0 if cards[0] > cards[1] else 1
        return (put[1], -put[1]) if winner == 0 else (-put[0], put[0])

    def infoset(self, s) -> str:
        """当前玩家看得到的：自己的底牌、公共牌（翻了才有）、所有动作。比如 'KQ:bc/x'。"""
        cards, board, h = s
        seen = self.cards[cards[self.player(s)]] + (self.cards[board] if board >= 0 else "")
        return f"{seen}:{h}"

    # ---- 给人看的 ----

    def hand(self, s, player: int) -> str:
        return self.cards[s[0][player]]

    def public(self, s) -> str:
        return f"公共牌：{self.cards[s[1]]}" if s[1] >= 0 else ""

    def sort_key(self, key: str):
        seen, h = key.split(":")
        return (h.count("/"), len(h), h, [self.cards.index(c) for c in seen])

    def describe(self, key: str) -> str:
        seen, h = key.split(":")
        cur = h.rpartition("/")[2]
        who = "先手" if len(cur) % 2 == 0 else "后手"
        text = f"{who}拿 {seen[0]}" + (f"，公共牌 {seen[1]}" if len(seen) > 1 else "")
        rounds = []
        for label, rnd in zip(("第一轮", "第二轮"), h.split("/")):
            moves = "、".join(("先手" if i % 2 == 0 else "后手") + ACTION_NAMES[a] for i, a in enumerate(rnd))
            rounds.append(f"{label}{moves}" if moves else f"{label}刚开始")
        return f"{text}：{'；'.join(rounds)}"

    def examples(self) -> dict[str, tuple[str, Strategy]]:
        """几套有名字的策略，拿来给量尺试刀。"""
        sets = infosets(self)

        def fixed(prefer: str) -> Strategy:
            # prefer 里靠前的动作优先，这个决策点上能做哪个就做哪个
            out = {}
            for key, (_, acts) in sets.items():
                pick = next(a for a in prefer if a in acts)
                out[key] = {a: 1.0 if a == pick else 0.0 for a in acts}
            return out

        return {
            "random": ("乱打：每个动作机会均等", {k: {a: 1 / len(acts) for a in acts}
                                                 for k, (_, acts) in sets.items()}),
            "maniac": ("疯子：能加注就加注，否则下注或跟注", fixed("rbc")),
            "caller": ("跟注站：从不下注，从不弃牌", fixed("xc")),
        }
