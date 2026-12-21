"""Kuhn 扑克：最小的、仍然需要诈唬的扑克。

规则：
- 3 张牌 J < Q < K，两人各发 1 张，剩下 1 张不用。
- 每人先放 1 个筹码（底注），底池 2。
- 只有一轮下注，每次只能下 1 个：
    先手：过牌 或 下注
    先手过牌后，后手：过牌（摊牌）或 下注
    面对下注：弃牌（对手赢走底池）或 跟注（摊牌）
- 摊牌时牌大的赢。没人下注时赢 1，有人下注并被跟时赢 2，弃牌的人输 1。

状态 = (两人的牌, 动作串)。动作用一个字母：x 过牌、b 下注、c 跟注、f 弃牌。
比如 ((2, 0), "xb") 表示先手拿 K、后手拿 J，先手过牌、后手下注，现在轮到先手。
"""

from __future__ import annotations

from itertools import permutations

from .base import CHANCE, Strategy

CARDS = "JQK"
ACTION_NAMES = {"x": "过牌", "b": "下注", "c": "跟注", "f": "弃牌"}
_OVER = ("xx", "bf", "bc", "xbf", "xbc")
_DEALS = [(d, 1 / 6) for d in permutations(range(3), 2)]


class Kuhn:
    name = "kuhn"
    title = "Kuhn 扑克"
    action_names = ACTION_NAMES
    value_note = "最优解下先手平均每手输 1/18 ≈ 0.0556"
    default_iterations = 100_000  # --train 不给轮数时跑多少
    default_iterations_mccfr = 100_000

    def root(self):
        return ((), "")

    def is_over(self, s) -> bool:
        return s[1] in _OVER

    def player(self, s) -> int:
        if not s[0]:
            return CHANCE
        return len(s[1]) % 2  # 两人轮流：第 0、2 个动作是先手的

    def chance(self, s):
        return _DEALS  # 6 种发法，各 1/6

    def actions(self, s) -> tuple[str, ...]:
        return ("f", "c") if s[1].endswith("b") else ("x", "b")

    def next(self, s, a):
        if not s[0]:
            return (a, "")
        return (s[0], s[1] + a)

    def payoff(self, s) -> tuple[float, float]:
        cards, h = s
        if h.endswith("f"):
            winner = len(h) % 2  # 弃牌的是最后行动的人，赢家是另一个
            amount = 1
        else:
            winner = 0 if cards[0] > cards[1] else 1
            amount = 2 if "b" in h else 1
        return (amount, -amount) if winner == 0 else (-amount, amount)

    def infoset(self, s) -> str:
        """当前玩家看得到的：自己的牌 + 到目前为止的动作。比如 'K:xb'。"""
        return f"{CARDS[s[0][self.player(s)]]}:{s[1]}"

    # ---- 给人看的 ----

    def hand(self, s, player: int) -> str:
        return CARDS[s[0][player]]

    def history(self, s) -> list[tuple[int, str]]:
        return [(i % 2, a) for i, a in enumerate(s[1])]

    def sort_key(self, key: str):
        card, h = key.split(":")
        return (len(h), h, CARDS.index(card))

    def describe(self, key: str) -> str:
        """决策点 -> 一句中文，比如 '先手拿 K：自己过牌，对手下注'。"""
        card, h = key.split(":")
        who = "先手" if len(h) % 2 == 0 else "后手"
        story = {"": "刚发完牌", "x": "先手过牌", "b": "先手下注", "xb": "自己过牌，后手下注"}[h]
        return f"{who}拿 {card}：{story}"

    def examples(self) -> dict[str, tuple[str, Strategy]]:
        """几套有名字的策略，拿来给量尺试刀：{名字: (中文说明, 策略)}。"""
        def fixed(rule) -> Strategy:
            # rule(牌, 面对下注吗) -> 这个决策点上选哪个动作
            out = {}
            for card in CARDS:
                for h in ("", "xb", "x", "b"):
                    acts = ("f", "c") if h.endswith("b") else ("x", "b")
                    pick = rule(card, h.endswith("b"))
                    out[f"{card}:{h}"] = {a: 1.0 if a == pick else 0.0 for a in acts}
            return out

        even = {f"{card}:{h}": dict.fromkeys(("f", "c") if h.endswith("b") else ("x", "b"), 0.5)
                for card in CARDS for h in ("", "xb", "x", "b")}
        return {
            "random": ("乱打：每个动作一半一半", even),
            "maniac": ("疯子：永远下注，永远跟注", fixed(lambda card, facing: "c" if facing else "b")),
            "honest": ("老实人：只有拿 K 才下注、才跟注",
                       fixed(lambda card, facing: ("c" if card == "K" else "f") if facing
                             else ("b" if card == "K" else "x"))),
            "answer": ("教科书最优解", self.answer()),
        }

    def closest_answer(self, strategy: Strategy) -> Strategy:
        """和 strategy 最接近的那个教科书最优解：先手的解有一族，按它拿 J 的诈唬频率来挑。"""
        return self.answer(min(max(strategy["J:"]["b"], 0.0), 1 / 3))

    def answer(self, alpha: float = 1 / 3) -> Strategy:
        """教科书上的最优解（纳什均衡），用来对答案。

        先手有一族最优解，由 alpha（拿 J 时下注诈唬的概率，0 到 1/3）决定；后手只有一个。
        不管 alpha 取多少，先手平均每手输 1/18。
        """
        if not 0 <= alpha <= 1 / 3:
            raise ValueError("alpha 要在 0 到 1/3 之间")
        return {
            # 先手开局
            "J:": {"x": 1 - alpha, "b": alpha},          # 最小的牌：偶尔诈唬
            "Q:": {"x": 1.0, "b": 0.0},                  # 中间的牌：从不下注
            "K:": {"x": 1 - 3 * alpha, "b": 3 * alpha},  # 最大的牌：下注次数是诈唬的 3 倍
            # 先手过牌后被下注
            "J:xb": {"f": 1.0, "c": 0.0},
            "Q:xb": {"f": 2 / 3 - alpha, "c": alpha + 1 / 3},
            "K:xb": {"f": 0.0, "c": 1.0},
            # 后手：先手过牌了
            "J:x": {"x": 2 / 3, "b": 1 / 3},             # 1/3 的时候诈唬
            "Q:x": {"x": 1.0, "b": 0.0},
            "K:x": {"x": 0.0, "b": 1.0},
            # 后手：先手下注了
            "J:b": {"f": 1.0, "c": 0.0},
            "Q:b": {"f": 2 / 3, "c": 1 / 3},
            "K:b": {"f": 0.0, "c": 1.0},
        }
