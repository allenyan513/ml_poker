"""胜率、赔率和提示。

这里的函数只吃 View（或者直接给的底牌和公共牌），拿不到别人的底牌：
胜率是假设“对手拿的是随机两张牌”模拟出来的，所以对手下重注时会偏乐观。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .cards import CATEGORY_NAMES, RANK_NAMES, describe, evaluate
from .game import View


def equity(hole: list[int], board: list[int], n_opp: int, iters: int, rng: random.Random) -> float:
    """蒙特卡洛估算胜率：把没发的公共牌和对手的底牌随机补齐 iters 次，看我赢几次。

    平分时按份额算（两人平分算 0.5 次）。误差大约是 0.5 / sqrt(iters)。
    """
    seen = set(hole) | set(board)
    deck = [c for c in range(52) if c not in seen]
    missing = 5 - len(board)
    k = missing + 2 * n_opp
    sample = rng.sample
    wins = 0.0
    for _ in range(iters):
        draw = sample(deck, k)
        full = board + draw[:missing]
        mine = evaluate(hole + full)
        ties = 1
        j = missing
        for _ in range(n_opp):
            v = evaluate(draw[j:j + 2] + full)
            j += 2
            if v > mine:
                break
            if v == mine:
                ties += 1
        else:
            wins += 1.0 / ties
    return wins / iters


def strength(eq: float, n_opp: int) -> float:
    """把多人底池的胜率折成和单挑同一把尺子：平均水平的牌是 0.5。

    单挑时就是胜率本身；6 人桌平均胜率只有 1/6，乘 (人数)/2 后也回到 0.5。
    """
    return min(eq * (n_opp + 1) / 2, 1.0)


def outs(hole: list[int], board: list[int]) -> dict[int, int]:
    """下一张牌里，哪些能让我的牌型升档。返回 {成牌的牌型: 张数}。

    只算真正靠我手牌的改进：公共牌自己成对这种“大家一起升档”的不算。
    """
    if len(board) not in (3, 4):
        return {}
    seen = set(hole) | set(board)
    lead = (evaluate(hole + board) >> 20) - (evaluate(board) >> 20)
    cur = evaluate(hole + board) >> 20
    found: dict[int, int] = {}
    for c in range(52):
        if c in seen:
            continue
        nb = board + [c]
        cat = evaluate(hole + nb) >> 20
        if cat > cur and cat - (evaluate(nb) >> 20) > lead:
            found[cat] = found.get(cat, 0) + 1
    return found


def describe_hole(hole) -> str:
    a, b = sorted(hole, reverse=True)
    ra, rb = a >> 2, b >> 2
    if ra == rb:
        return f"口袋对 {RANK_NAMES[ra]}"
    suited = "同花" if a & 3 == b & 3 else "不同花"
    return f"{RANK_NAMES[ra]} {RANK_NAMES[rb]} {suited}"


@dataclass(frozen=True)
class Hint:
    pot: int             # 底池（含对手这次下的注）
    to_call: int
    need: float          # 跟注至少要多少胜率才不亏；不用跟注时是 0
    equity: float        # 估算胜率（对手拿随机牌）
    ev_call: float       # 跟注比弃牌平均多赚多少筹码
    n_opp: int
    made: str            # 现在手里的牌型
    outs: tuple[tuple[str, int], ...]  # 听牌：(成牌牌型, 张数)，大的在前
    outs_chance: float   # 下一张牌来其中任意一张的概率
    advice: str
    reason: str


def hint(view: View, rng: random.Random, iters: int = 4000) -> Hint:
    hole, board = list(view.hole), list(view.board)
    n_opp = max(view.opponents, 1)
    lg = view.legal
    call = lg.call if lg else 0
    pot = view.pot
    eq = equity(hole, board, n_opp, iters, rng)
    need = call / (pot + call) if call else 0.0
    ev = eq * (pot + call) - call

    made = describe(evaluate(hole + board)) if board else describe_hole(hole)
    found = outs(hole, board)
    total = sum(found.values())
    unseen = 52 - 2 - len(board)
    groups = tuple((CATEGORY_NAMES[cat], found[cat]) for cat in sorted(found, reverse=True))

    s = strength(eq, n_opp)
    can_raise = bool(lg and lg.raise_max)
    if call == 0:
        if s >= 0.65 and can_raise:
            advice, reason = "下注", f"胜率 {eq:.0%} 领先，下半池到满池，让差牌付钱"
        else:
            advice, reason = "过牌", "牌力一般，免费看下一张"
    else:
        edge = eq - need
        pressure = call / max(pot - call, 1)  # 对手这一注占原底池的比例
        if edge < 0:
            advice, reason = "弃牌", f"胜率 {eq:.0%} 不到所需的 {need:.0%}，跟注长期亏"
        elif s >= 0.75 and can_raise:
            advice, reason = "加注", f"胜率 {eq:.0%} 远高于所需的 {need:.0%}"
        elif edge < 0.05 + 0.10 * min(pressure, 1.5):
            # 胜率是按“对手拿随机牌”算的；对手下重注时手里通常更强，所以差距不大就别跟
            if pressure >= 0.75:
                advice, reason = "弃牌", (f"胜率 {eq:.0%} 只比所需的 {need:.0%} 高一点，"
                                         "而对手下这么重的注，手里通常比随机牌强")
            else:
                advice, reason = "勉强跟注", f"胜率 {eq:.0%} 只比所需的 {need:.0%} 高一点，对手再加注就弃"
        else:
            advice, reason = "跟注", f"胜率 {eq:.0%} 高于所需的 {need:.0%}，但没强到要加注"

    return Hint(pot=pot, to_call=call, need=need, equity=eq, ev_call=ev, n_opp=n_opp, made=made,
                outs=groups, outs_chance=total / unseen if total else 0.0,
                advice=advice, reason=reason)
