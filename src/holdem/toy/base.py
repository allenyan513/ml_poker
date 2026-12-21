"""小游戏的通用接口，和只依赖这个接口的几个工具函数。

一个游戏要提供这些方法（Kuhn 是第一个实现）：

    root()            起点：还没发牌
    is_over(s)        这一手结束了吗
    player(s)         轮到谁：0 / 1，或者 CHANCE（轮到“发牌”）
    chance(s)         轮到发牌时：所有发法和各自的概率 [(发法, 概率), ...]
    draw(s, rng)      （可选）轮到发牌时直接抽一种。发法多到列不完时用，抽样的算法只需要它
    actions(s)        轮到玩家时能做的动作
    next(s, a)        做了动作 a 之后的新状态（状态不可变，每次返回新的）
    payoff(s)         结束时每人净赢多少（两人相加为 0）
    infoset(s)        当前玩家“看得到的全部信息”压成的一个字符串

infoset 是关键概念：两个状态如果在当前玩家眼里一模一样（自己的牌相同、公开的动作相同，
只是对手的牌不同），它们就属于同一个决策点，玩家在这里只能用同一套打法。
以后的 CFR、可剥削度计算都只用这个接口，所以换游戏不用改算法。
"""

from __future__ import annotations

import random

CHANCE = -1

# 策略：每个决策点上，每个动作出多少概率。{"K:xb": {"f": 0.0, "c": 1.0}, ...}
Strategy = dict[str, dict[str, float]]


def infosets(game) -> dict[str, tuple[int, tuple[str, ...]]]:
    """走遍整棵树，收集所有决策点：{决策点: (轮到谁, 能做的动作)}。"""
    found: dict[str, tuple[int, tuple[str, ...]]] = {}
    stack = [game.root()]
    while stack:
        s = stack.pop()
        if game.is_over(s):
            continue
        p = game.player(s)
        if p == CHANCE:
            stack.extend(game.next(s, a) for a, _ in game.chance(s))
            continue
        acts = game.actions(s)
        found.setdefault(game.infoset(s), (p, acts))
        stack.extend(game.next(s, a) for a in acts)
    return found


def terminals(game) -> list:
    """所有可能的结局。"""
    out = []
    stack = [game.root()]
    while stack:
        s = stack.pop()
        if game.is_over(s):
            out.append(s)
        elif game.player(s) == CHANCE:
            stack.extend(game.next(s, a) for a, _ in game.chance(s))
        else:
            stack.extend(game.next(s, a) for a in game.actions(s))
    return out


def size(game) -> int:
    """整棵树一共多少个局面（发牌、决策、结局都算）。原版 CFR 每一轮都要全走一遍。"""
    count = 0
    stack = [game.root()]
    while stack:
        s = stack.pop()
        count += 1
        if game.is_over(s):
            continue
        if game.player(s) == CHANCE:
            stack.extend(game.next(s, a) for a, _ in game.chance(s))
        else:
            stack.extend(game.next(s, a) for a in game.actions(s))
    return count


def uniform(game) -> Strategy:
    """乱打：每个决策点上所有动作等概率。"""
    return {key: {a: 1 / len(acts) for a in acts} for key, (_, acts) in infosets(game).items()}


def expected_value(game, strategy: Strategy, state=None) -> tuple[float, float]:
    """两人都按 strategy 打，平均每手各赢多少。把整棵树走一遍，精确计算，不是抽样。"""
    s = game.root() if state is None else state
    if game.is_over(s):
        return game.payoff(s)
    if game.player(s) == CHANCE:
        branches = game.chance(s)
    else:
        probs = strategy[game.infoset(s)]
        branches = [(a, probs[a]) for a in game.actions(s)]
    v0 = v1 = 0.0
    for a, p in branches:
        if p == 0:
            continue
        a0, a1 = expected_value(game, strategy, game.next(s, a))
        v0 += p * a0
        v1 += p * a1
    return v0, v1


def reach(game, strategy: Strategy) -> dict[str, float]:
    """两人都按 strategy 打时，每个决策点有多大概率会出现。0 = 永远走不到。"""
    out = {key: 0.0 for key in infosets(game)}

    def walk(s, prob: float) -> None:
        if game.is_over(s) or prob == 0:
            return
        if game.player(s) == CHANCE:
            branches = game.chance(s)
        else:
            key = game.infoset(s)
            out[key] += prob
            branches = [(a, strategy[key][a]) for a in game.actions(s)]
        for a, p in branches:
            walk(game.next(s, a), prob * p)

    walk(game.root(), 1.0)
    return out


def sample(options, rng: random.Random):
    """按概率抽一个：options 是 [(选项, 概率), ...]。"""
    r = rng.random()
    acc = 0.0
    for item, p in options:
        acc += p
        if r < acc:
            return item
    return options[-1][0]


def draw(game, s, rng: random.Random):
    """轮到发牌时抽一种发法。发法太多的游戏可以自己提供 draw(s, rng)，不用把所有发法列出来。"""
    if hasattr(game, "draw"):
        return game.draw(s, rng)
    return sample(game.chance(s), rng)


def deal(game, rng: random.Random):
    """从起点开始，把“发牌”都随机走完，停在第一个需要玩家决定的状态。"""
    s = game.root()
    while not game.is_over(s) and game.player(s) == CHANCE:
        s = game.next(s, draw(game, s, rng))
    return s


def play_out(game, strategy: Strategy, rng: random.Random) -> tuple[float, float]:
    """按 strategy 随机打完一手，返回两人的输赢。"""
    s = game.root()
    while not game.is_over(s):
        if game.player(s) == CHANCE:
            a = draw(game, s, rng)
        else:
            a = sample(list(strategy[game.infoset(s)].items()), rng)
        s = game.next(s, a)
    return game.payoff(s)
