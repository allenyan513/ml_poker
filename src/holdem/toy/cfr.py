"""CFR（反事实遗憾最小化）：自己和自己打，学出一套没法被针对的策略。

每一轮做三件事：
1. 按“遗憾”定出这一轮的打法：哪个动作越后悔没多做，这轮就越常做（regret matching）。
2. 把整棵树走一遍，在每个决策点算：每个动作能赢多少、按现在的打法平均赢多少。
3. 两者的差就是遗憾，累加起来；同时把这一轮的打法记进“累计打法”。

每一轮的打法会来回摆动，不会停下来；真正收敛到最优解的是所有轮次的**平均打法**。
这里是最基础的版本：每轮把整棵树走完、两个玩家同时更新。只依赖 base.py 的接口，换游戏不用改。
"""

from __future__ import annotations

from .base import CHANCE, Strategy, infosets


def regret_matching(regret: dict[str, float]) -> dict[str, float]:
    """遗憾 -> 这一轮的打法：只看正的遗憾，按比例分配；都不后悔就平均出。"""
    positive = {a: r if r > 0 else 0.0 for a, r in regret.items()}
    total = sum(positive.values())
    if total > 0:
        return {a: r / total for a, r in positive.items()}
    return {a: 1 / len(regret) for a in regret}


class CFR:
    def __init__(self, game):
        self.game = game
        sets = infosets(game)
        self.regret = {key: {a: 0.0 for a in acts} for key, (_, acts) in sets.items()}  # 累计遗憾
        self.total = {key: {a: 0.0 for a in acts} for key, (_, acts) in sets.items()}   # 累计打法
        self.iterations = 0
        self._now: Strategy = {}

    def current(self) -> Strategy:
        """这一轮的打法（由累计遗憾决定）。"""
        return {key: regret_matching(r) for key, r in self.regret.items()}

    def average(self) -> Strategy:
        """所有轮次的平均打法：这才是学到的结果。"""
        out = {}
        for key, sums in self.total.items():
            total = sum(sums.values())
            out[key] = ({a: v / total for a, v in sums.items()} if total > 0
                        else {a: 1 / len(sums) for a in sums})
        return out

    def step(self) -> float:
        """打一轮。返回按这一轮的打法，先手平均每手赢多少。"""
        self._now = self.current()  # 整轮用同一套打法，走完再一起生效
        value = self._walk(self.game.root(), 1.0, 1.0, 1.0)
        self.iterations += 1
        return value

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def _walk(self, s, reach0: float, reach1: float, reach_deal: float) -> float:
        """从局面 s 往后，先手平均赢多少。三个 reach 是先手、后手、发牌各自“走到这里”的概率。"""
        game = self.game
        if game.is_over(s):
            return game.payoff(s)[0]
        p = game.player(s)
        if p == CHANCE:
            return sum(pr * self._walk(game.next(s, a), reach0, reach1, reach_deal * pr)
                       for a, pr in game.chance(s))

        key = game.infoset(s)
        probs = self._now[key]
        sign = 1.0 if p == 0 else -1.0  # 后手的收益是先手的相反数
        gain = {}                       # 每个动作，对当前玩家值多少
        node = 0.0                      # 按现在的打法，当前玩家平均值多少
        for a, pr in probs.items():
            if p == 0:
                v = self._walk(game.next(s, a), reach0 * pr, reach1, reach_deal)
            else:
                v = self._walk(game.next(s, a), reach0, reach1 * pr, reach_deal)
            gain[a] = sign * v
            node += pr * gain[a]

        # 遗憾按“别人把我带到这里的概率”加权：对手和发牌的概率，不含我自己的
        others = (reach1 if p == 0 else reach0) * reach_deal
        mine = reach0 if p == 0 else reach1
        regret, total = self.regret[key], self.total[key]
        for a, pr in probs.items():
            regret[a] += others * (gain[a] - node)
            total[a] += mine * pr
        return sign * node
