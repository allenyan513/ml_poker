"""抽样的 CFR（MCCFR，外部抽样）：每一轮只走树的一小部分。

cfr.py 每一轮把整棵树走一遍，树一大就走不动。这里换一种走法，轮流让两个玩家当“学习的人”：

- 轮到**发牌**：只抽一种发法往下走。
- 轮到**对手**：按他这一轮的打法抽一个动作往下走。
- 轮到**学习的人自己**：每个动作都试一遍，这样才知道“换一个动作会多赚多少”，也就是遗憾。

一轮看到的只是一次抽样，有运气成分；但抽样是公平的，轮数多了运气会抵消，
平均打法和 cfr.py 一样收敛到最优解。代价是曲线会抖，好处是每一轮便宜得多。

和 cfr.py 的另一个不同：表是走到哪建到哪，不需要事先把所有决策点数一遍（德州数不过来）。
同样只依赖 base.py 的接口。
"""

from __future__ import annotations

import random

from .base import CHANCE, Strategy, sample
from .cfr import regret_matching


class MCCFR:
    def __init__(self, game, seed: int | None = None):
        self.game = game
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[str, float]] = {}  # 累计遗憾，走到才建
        self.total: dict[str, dict[str, float]] = {}   # 累计打法
        self.iterations = 0
        self.nodes = 0  # 一共走过多少个局面：衡量花了多少力气

    def current(self) -> Strategy:
        """这一轮的打法（只含走到过的决策点）。"""
        return {key: regret_matching(r) for key, r in self.regret.items()}

    def average(self) -> Strategy:
        """所有轮次的平均打法：这才是学到的结果。没走到过的决策点不在里面。"""
        out = {}
        for key, sums in self.total.items():
            total = sum(sums.values())
            out[key] = ({a: v / total for a, v in sums.items()} if total > 0
                        else {a: 1 / len(sums) for a in sums})
        return out

    def step(self) -> None:
        """打一轮：两个玩家各当一次学习的人。"""
        for me in (0, 1):
            self._walk(self.game.root(), me)
        self.iterations += 1

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def _walk(self, s, me: int) -> float:
        """从局面 s 抽样着往后走，返回学习的人 me 赢多少（一次抽样的结果，不是精确的平均）。"""
        game = self.game
        self.nodes += 1
        if game.is_over(s):
            return game.payoff(s)[me]
        p = game.player(s)
        if p == CHANCE:  # 发牌：只抽一种
            return self._walk(game.next(s, sample(game.chance(s), self.rng)), me)

        key = game.infoset(s)
        regret = self.regret.get(key)
        if regret is None:  # 第一次走到这个决策点，现在建表
            acts = game.actions(s)
            regret = self.regret[key] = {a: 0.0 for a in acts}
            self.total[key] = {a: 0.0 for a in acts}
        probs = regret_matching(regret)

        if p != me:  # 对手：把他这一轮的打法记进累计打法，然后只抽一个动作
            total = self.total[key]
            for a, pr in probs.items():
                total[a] += pr
            return self._walk(game.next(s, sample(list(probs.items()), self.rng)), me)

        # 自己：每个动作都走一遍
        gain = {a: self._walk(game.next(s, a), me) for a in probs}
        node = sum(pr * gain[a] for a, pr in probs.items())
        for a in probs:
            regret[a] += gain[a] - node  # 抽样时已经按概率走到这里，不用再乘“走到这里的概率”
        return node
