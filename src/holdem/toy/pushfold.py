"""全下或弃牌：第一个用真牌的德州问题。

单挑，两人各有 stack 个大盲（含盲注）。小盲先放 0.5，大盲放 1。
- 小盲先行动，只有两个选择：全下，或者弃牌（输掉 0.5）。
- 小盲全下后，大盲只有两个选择：跟注（两人把牌摊开，发完五张公共牌比大小），或者弃牌（输掉 1）。

筹码很短时（十几个大盲以内）真实的单挑德州差不多就是这么打的，而且它小到能精确求解，
公开资料里有现成的答案表可以对照。

牌用 169 类起手牌（见 preflop.py）。状态 = (小盲的牌, 大盲的牌, 动作串)，动作：p 全下、c 跟注、f 弃牌。
发牌一步到位：28561 种“小盲拿哪类、大盲拿哪类”，概率按具体有多少种发法算。
跟注后的输赢不再一张张发公共牌，直接用胜率表折算：平均赢 stack × (2 × 胜率 − 1)。

同样按 base.py 的接口写，CFR、抽样 CFR、可剥削度都直接能用。
"""

from __future__ import annotations

import random
from itertools import accumulate

from ..preflop import CLASSES, INDEX, load
from .base import CHANCE, Strategy, infosets

ACTION_NAMES = {"p": "全下", "c": "跟注", "f": "弃牌"}
_OVER = {"f", "pf", "pc"}
_ALL_DEALS = 1326 * 1225  # 小盲 1326 种两张牌 × 大盲从剩下 50 张里取 2 张


class PushFold:
    name = "pushfold"
    title = "全下或弃牌"
    action_names = ACTION_NAMES
    default_iterations = 300
    default_iterations_mccfr = 5_000_000

    def __init__(self, stack: float = 10):
        self.stack = stack
        self.equity, counts = load()
        self._deals = [((i, j), counts[i][j] / _ALL_DEALS) for i in range(169) for j in range(169)]
        self._outcomes = [d for d, _ in self._deals]
        self._cumulative = list(accumulate(p for _, p in self._deals))
        self.title = f"全下或弃牌（每人 {stack:g} 个大盲）"
        self.value_note = "输赢的单位是大盲；小盲先手"

    def root(self):
        return (-1, -1, "")

    def is_over(self, s) -> bool:
        return s[2] in _OVER

    def player(self, s) -> int:
        if s[0] < 0:
            return CHANCE
        return len(s[2])  # 小盲（0）先行动，大盲（1）后行动

    def chance(self, s):
        return self._deals

    def draw(self, s, rng: random.Random):
        """抽一种发法。28561 种里按概率抽，用二分查找，不用从头数。"""
        return rng.choices(self._outcomes, cum_weights=self._cumulative)[0]

    def actions(self, s) -> tuple[str, ...]:
        return ("f", "c") if s[2] else ("f", "p")

    def next(self, s, a):
        if s[0] < 0:
            return (a[0], a[1], "")
        return (s[0], s[1], s[2] + a)

    def payoff(self, s) -> tuple[float, float]:
        i, j, h = s
        if h == "f":
            return (-0.5, 0.5)   # 小盲弃牌，输掉小盲
        if h == "pf":
            return (1.0, -1.0)   # 大盲弃牌，输掉大盲
        won = self.stack * (2 * self.equity[i][j] - 1)  # 摊牌：按胜率折算的平均输赢
        return (won, -won)

    def infoset(self, s) -> str:
        """当前玩家看得到的：自己是哪类牌，和之前的动作。'AKs:' 是小盲，'AKs:p' 是大盲面对全下。"""
        return f"{CLASSES[s[len(s[2])]]}:{s[2]}"

    # ---- 给人看的 ----

    def hand(self, s, player: int) -> str:
        return CLASSES[s[player]]

    def sort_key(self, key: str):
        name, h = key.split(":")
        return (len(h), INDEX[name])

    def describe(self, key: str) -> str:
        name, h = key.split(":")
        return f"大盲拿 {name}：小盲全下了" if h else f"小盲拿 {name}：先行动"

    def examples(self) -> dict[str, tuple[str, Strategy]]:
        sets = infosets(self)

        def fixed(prefer: str) -> Strategy:
            out = {}
            for key, (_, acts) in sets.items():
                pick = next(a for a in prefer if a in acts)
                out[key] = {a: 1.0 if a == pick else 0.0 for a in acts}
            return out

        return {
            "random": ("乱打：每个动作一半一半", {k: {a: 0.5 for a in acts} for k, (_, acts) in sets.items()}),
            "maniac": ("疯子：什么牌都全下、都跟注", fixed("pc")),
            "rock": ("胆小鬼：什么牌都弃", fixed("f")),
        }


def grid(strategy: Strategy, suffix: str, action: str) -> list[list[float]]:
    """把策略排成 13×13：行、列都是 A 到 2。对角线是对子，右上是同花，左下是不同花。"""
    ranks = "AKQJT98765432"
    out = []
    for r, a in enumerate(ranks):
        row = []
        for c, b in enumerate(ranks):
            name = a + b if r == c else (a + b + "s" if r < c else b + a + "o")
            row.append(strategy[f"{name}:{suffix}"][action])
        out.append(row)
    return out


def share(strategy: Strategy, suffix: str, action: str) -> float:
    """这个动作占所有起手牌的百分之多少（按每类有几种具体的牌加权：对子 6，同花 4，不同花 12）。"""
    weight = {name: 6 if len(name) == 2 else 4 if name.endswith("s") else 12 for name in CLASSES}
    return sum(weight[n] * strategy[f"{n}:{suffix}"][action] for n in CLASSES) / 1326


# ---- 公开的答案：拿来对照，不参与训练 ----
# 来源：pokerstrategy.com “Nash Ranges for the Push-or-Fold Play”（无前注的表，数据出自 holdemresources.net 的计算器）。
# 筹码按放盲注之前算，和这里的 stack 一致。原文注明不同程序之间会有 0.5% 左右的出入。

# 每人有几个大盲 -> (小盲全下的牌占百分之几, 大盲跟注的牌占百分之几)
PUBLIC_SHARE = {
    1: (100.0, 100.0), 2: (94.6, 96.4), 3: (84.6, 96.4), 4: (78.3, 82.2), 5: (74.1, 68.6),
    6: (70.1, 59.6), 7: (66.2, 50.8), 8: (62.6, 48.4), 9: (58.7, 42.7), 10: (56.6, 38.5),
    11: (54.4, 36.3), 12: (51.4, 33.0), 13: (49.0, 31.8), 14: (49.0, 30.0), 15: (45.7, 28.4),
    16: (43.3, 27.1), 17: (43.3, 25.0), 18: (42.1, 23.8), 19: (40.9, 22.6), 20: (40.9, 21.7),
}
# 每人有几个大盲 -> (小盲全下哪些牌, 大盲跟注哪些牌)，扑克里通用的写法：22+ 是所有对子，Kx+ 是带 K 或更大的任何牌
PUBLIC_RANGE = {
    5: ("22+, Jx+, T2s+, T5o+, 93s+, 96o+, 84s+, 86o+, 74s+, 76o, 64s+, 53s+",
        "22+, Qx+, J2s+, J3o+, T2s+, T6o+, 94s+, 96o+, 85s+, 87o, 75s+, 65s"),
    10: ("22+, Kx+, Q2s+, Q7o+, J3s+, J8o+, T5s+, T8o+, 95s+, 97o+, 85s+, 87o, 74s+, 64s+, 53s+",
         "22+, Ax+, K2s+, K6o+, Q6s+, Q8o+, J8s+, J9o+, T9s"),
    15: ("22+, Ax+, K2s+, K6o+, Q4s+, Q9o+, J6s+, J9o+, T6s+, T8o+, 96s+, 98o, 85s+, 75s+, 64s+, 54s",
         "33+, Ax+, K7s+, K9o+, Q9s+, QTo+, JTs"),
    20: ("22+, Ax+, K3s+, K9o+, Q5s+, Q9o+, J6s+, J9o+, T6s+, T9o, 96s+, 98o, 86s+, 75s+, 65s, 54s",
         "33+, A2s+, A5o+, K9s+, KTo+, QTs+"),
}


def parse_range(text: str) -> set[str]:
    """把 '22+, Kx+, Q7o+, T9s' 这种写法展开成一组起手牌的名字。"""
    ranks = "23456789TJQKA"
    out: set[str] = set()
    for part in text.split(","):
        part = part.strip()
        plus = part.endswith("+")
        core = part.rstrip("+")
        hi = ranks.index(core[0])
        if core[1] == "x":  # Kx+：大牌是 K（带 + 时还包括更大的）的所有非对子
            for h in range(hi, 13 if plus else hi + 1):
                for lo in range(h):
                    out |= {ranks[h] + ranks[lo] + "s", ranks[h] + ranks[lo] + "o"}
        elif core[0] == core[1]:  # 22+：这个对子（带 + 时还包括更大的）
            out |= {ranks[r] * 2 for r in range(hi, 13 if plus else hi + 1)}
        else:  # Q7o+：大牌不变，小牌从 7 往上
            lo = ranks.index(core[1])
            out |= {core[0] + ranks[k] + core[2] for k in range(lo, hi if plus else lo + 1)}
    return out
