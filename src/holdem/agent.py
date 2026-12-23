"""蓝图机器人：拿训练好的蓝图坐上第一阶段的牌桌。和规则机器人一样，只实现 act(view)。

蓝图只认识缩小版的世界（几种下注尺寸、牌分成几档），真牌桌上什么都可能发生，所以每次行动要做三件事：

1. **找到自己在蓝图里的位置**：把这手牌到现在为止的公开动作，一步步对应成蓝图认识的动作，走到下注树上的一个点。
   对手的加注可以是任何数额：按“加了底池的几成”换算成最接近的那种尺寸（下注换算，translate）。
2. **查表**：翻前用 169 类，翻牌后现算牌力、查是第几档，拼成决策点，按蓝图里的概率抽一个动作。
3. **变回真实的筹码数**：半池、满池按**真实的**底池算，夹在合法范围里。

对不上的时候（走出了蓝图：比如对手一条街加注的次数超过了蓝图的上限，或者蓝图以为已经全下而实际没有），
退回一个保守的简单规则：能免费看牌就过牌；要跟注时，牌力比底池赔率高出一截才跟，否则弃牌。

只会单挑（两个人）。每次行动只看 view，自己不记任何东西：位置是从 view.history 重新走出来的。

第 1、3 件事和“概率从哪来”无关，放在 TreeBot 里；BlueprintBot 只管第 2 件（查表）。
第四阶段的网络机器人（deep/agent.py）用的是同一个 TreeBot，只把查表换成问网络。
"""

from __future__ import annotations

import random
from pathlib import Path

from .abstraction import SAMPLES, Buckets, default_pool_path, strength
from .betting import SIZES, Node, Rules, Tree
from .blueprint import load_strategy
from .game import CALL, CHECK, FOLD, RAISE, Action, View
from .preflop import INDEX, hand_class
from .preflop import load as load_preflop

SHIPPED = Path(__file__).parent / "data" / "blueprint.json.gz"   # 随代码带的一份（p3-k10，训练 16 分钟）


def blueprint_path(name: str | None = None) -> Path:
    """找蓝图文件：没给名字用随代码带的那份；给了名字就找自己训练的 data/blueprints/<名字>/。"""
    if name:
        return default_pool_path().parent / "blueprints" / name / "strategy.json.gz"
    return SHIPPED


def _middle(a: float, b: float) -> float:
    """两种尺寸 a < b 之间的分界线：实际下注比它小算 a，比它大算 b。

    不是简单取中点。下注越大，对手需要的胜率涨得越慢（下半池要 25%，满池 33%，两倍池 40%），
    所以分界线按“让两边被误认的代价一样”来定（pseudo-harmonic mapping）：半池和满池之间是 0.71 个底池。
    """
    return (b * (1 + a) - 0.5 * (b - a)) / ((1 + a) + 0.5 * (b - a))


class TreeBot:
    """在一棵下注树上打牌的机器人：找位置、把动作变回筹码、对不上时的保守打法。

    子类只要回答一个问题：probs(view, node)，在这个点上各动作的概率（答不上来返回 None）。
    """

    def __init__(self, rules: Rules, seed: int | None = None, tree: Tree | None = None, samples: int = SAMPLES):
        self.rules = rules
        self.tree = tree or Tree(rules)
        self.samples = samples                  # 保守打法现算牌力时抽样几次
        self.rng = random.Random(seed)
        self.counts = {"decisions": 0, "off_tree": 0, "unseen": 0}  # 行动了几次；其中走出下注树几次、答不上来几次
        self._preflop: list[float] | None = None

    def probs(self, view: View, node: Node) -> dict | None:
        raise NotImplementedError

    # ---- 1. 找位置 ----

    def _fraction(self, node: Node, a: str) -> float:
        """蓝图里这个加注动作，实际是加了底池的几成（被最小加注抬高过的也算准）。"""
        street, put0, put1, bet0, bet1 = node.state[:5]
        high = max(bet0, bet1)
        owe = high - (bet0, bet1)[node.player]
        return (node.amounts[a] - high) / (put0 + put1 + owe)

    def translate(self, node: Node, fraction: float, all_in: bool) -> str | None:
        """真牌桌上一个“加了底池 fraction 成”的加注，对应蓝图在这个点上的哪个动作。对不上返回 None。"""
        actions = self.tree.expand(node).actions
        if "a" not in actions:   # 蓝图认为这里不能再加注了
            return None
        if all_in:
            return "a"
        options = sorted((self._fraction(node, a), a) for a in actions if a in SIZES or a == "a")
        for (low, a), (high, _) in zip(options, options[1:]):
            if fraction < _middle(low, high):
                return a
        return options[-1][1]

    def locate(self, view: View) -> Node | None:
        """把这手牌的公开动作一步步对应到蓝图的下注树上。走不通返回 None。"""
        tree = self.tree
        small = view.button                     # 单挑：庄家是小盲，在蓝图里是 0 号
        bets = {small: view.sb, 1 - small: view.bb}
        pot = view.sb + view.bb
        street = 0
        last = {seat: i for i, (_, seat, _, _) in enumerate(view.history)}
        node = tree.root
        for i, (st, seat, kind, to) in enumerate(view.history):
            if st != street:
                street, bets = st, {0: 0, 1: 0}
            if node.over or node.street != st or node.player != (0 if seat == small else 1):
                return None
            tree.expand(node)
            if kind == "raise":
                high = max(bets.values())
                fraction = (to - high) / (pot + high - bets[seat])
                a = self.translate(node, fraction, view.stacks[seat] == 0 and i == last[seat])
            else:
                a = {"fold": "f", "check": "x", "call": "c"}[kind]
            if a not in node.children:
                return None
            pot += to - bets[seat]
            bets[seat] = to
            node = node.children[a]
        mine = 0 if view.seat == small else 1
        if node.over or node.street != view.street or node.player != mine:
            return None
        if ("f" in tree.expand(node).actions) != (view.legal.call > 0):   # 一边要跟注、另一边不用：对不上
            return None
        return node

    # ---- 3. 变回真实的筹码数 ----

    def realize(self, a: str, view: View) -> Action:
        lg = view.legal
        passive = CALL if lg.call else CHECK
        if a == "f":
            return FOLD if lg.fold else CHECK
        if a in "xc" or not lg.raise_max:   # 蓝图想加注但真牌桌上加不了（比如对手已经全下）：跟
            return passive
        if a == "a":
            return RAISE(lg.raise_max)
        to = view.current_bet + round(SIZES[a] * (view.pot + lg.call))
        return RAISE(max(lg.raise_min, min(to, lg.raise_max)))

    def fallback(self, view: View) -> Action:
        """走出蓝图以后的保守打法：免费就过牌；要跟注时，牌力比底池赔率高出 10 个点才跟。"""
        lg = view.legal
        if lg.call == 0:
            return CHECK
        if view.board:
            value = strength(view.hole, view.board, self.samples)
        else:
            if self._preflop is None:   # 每类起手牌对随机牌的胜率
                equity, deals = load_preflop()
                self._preflop = [sum(e * d for e, d in zip(er, dr)) / sum(dr) for er, dr in zip(equity, deals)]
            value = self._preflop[INDEX[hand_class(*view.hole)]]
        return CALL if value >= lg.call / (view.pot + lg.call) + 0.10 else FOLD

    def act(self, view: View) -> Action:
        if len(view.names) != 2:
            raise ValueError("蓝图机器人只会单挑（两个人的牌桌）")
        self.counts["decisions"] += 1
        node = self.locate(view)
        if node is None:
            self.counts["off_tree"] += 1
            return self.fallback(view)
        probs = self.probs(view, node)
        if not probs:
            self.counts["unseen"] += 1
            return self.fallback(view)
        a = self.rng.choices(list(probs), weights=list(probs.values()))[0]
        return self.realize(a, view)


class BlueprintBot(TreeBot):
    """第 2 件事的表格版：翻前 169 类，翻牌后现算牌力、查是第几档，拼成决策点去蓝图里查。"""

    def __init__(self, strategy: dict, meta: dict, seed: int | None = None, cuts: dict | None = None):
        self.buckets = Buckets(meta["k"], cuts)
        super().__init__(Rules(sizes=meta["sizes"], cap=meta["cap"], stack=meta["stack"], sb=meta["sb"], bb=meta["bb"]),
                         seed, samples=self.buckets.samples)
        self.strategy = strategy
        self.name = f"{meta['sizes'] or 'a'}{meta['cap']}-k{meta['k']}"
        self._bucket: dict = {}

    @classmethod
    def load(cls, path: Path | str | None = None, seed: int | None = None) -> "BlueprintBot":
        path = Path(path) if path else blueprint_path()
        if not path.exists():
            raise FileNotFoundError(f"没有蓝图文件：{path}。先训练：blueprint --train 分钟数")
        meta, strategy = load_strategy(path)
        return cls(strategy, meta, seed)

    def bucket(self, view: View) -> int:
        key = (view.hole, view.board)
        if key not in self._bucket:
            if len(self._bucket) > 5000:
                self._bucket.clear()
            self._bucket[key] = self.buckets.bucket(view.hole, view.board)
        return self._bucket[key]

    def key(self, view: View, node: Node) -> str:
        hand = hand_class(*view.hole) if view.street == 0 else f"b{self.bucket(view)}"
        return f"{hand}:{node.history}"

    def probs(self, view: View, node: Node) -> dict | None:
        return self.strategy.get(self.key(view, node))
