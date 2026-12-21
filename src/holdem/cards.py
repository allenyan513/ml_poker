"""牌和牌力比较。

一张牌是 0..51 的整数：点数 = c >> 2（0..12 对应 2..A），花色 = c & 3。
evaluate() 把 5~7 张牌里最好的 5 张压成一个整数，整数越大牌越大，可以直接比较。
蒙特卡洛算胜率时这个函数要被调用几十万次，所以写得比较“平”，少用对象。
"""

from __future__ import annotations

RANKS = "23456789TJQKA"
SUITS = "shdc"  # 黑桃 红心 方块 梅花
SUIT_SYMBOLS = "♠♥♦♣"
RANK_NAMES = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")

HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = ("高牌", "一对", "两对", "三条", "顺子", "同花", "葫芦", "四条", "同花顺")


def card(text: str) -> int:
    """'As' -> 整数。点数 2-9 T J Q K A，花色 s h d c。"""
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def cards(text: str) -> list[int]:
    """'As Kd 7c' -> [..]，测试里写牌用。"""
    return [card(t) for t in text.split()]


def code(c: int) -> str:
    """整数 -> 'As'（存记录用的纯 ASCII 写法）。"""
    return RANKS[c >> 2] + SUITS[c & 3]


def pretty(c: int) -> str:
    """整数 -> 'A♠'（给人看的写法）。"""
    return RANK_NAMES[c >> 2] + SUIT_SYMBOLS[c & 3]


def new_deck() -> list[int]:
    return list(range(52))


# ---- 预先算好的小表：下标是 13 位的“有哪些点数”掩码 ----

def _straight_high(mask: int) -> int:
    for hi in range(12, 3, -1):
        if (mask >> (hi - 4)) & 0x1F == 0x1F:
            return hi
    if mask & 0x100F == 0x100F:  # A2345，5 当头
        return 3
    return -1


def _top(mask: int, k: int) -> int:
    """掩码里最大的 k 个点数，每个占 4 位，从高到低拼成一个数（不够的补 0）。"""
    v = 0
    n = 0
    for r in range(12, -1, -1):
        if mask >> r & 1:
            v = v << 4 | r
            n += 1
            if n == k:
                return v
    return v << (4 * (k - n))


_STRAIGHT = [_straight_high(m) for m in range(8192)]
_TOP1 = [_top(m, 1) for m in range(8192)]
_TOP2 = [_top(m, 2) for m in range(8192)]
_TOP3 = [_top(m, 3) for m in range(8192)]
_TOP5 = [_top(m, 5) for m in range(8192)]


def evaluate(hand: list[int]) -> int:
    """5~7 张牌里最好的 5 张的牌力。结果 = 牌型 << 20 | 用来比大小的点数。"""
    s0 = s1 = s2 = s3 = 0
    cnt = [0] * 13
    for c in hand:
        r = c >> 2
        cnt[r] += 1
        s = c & 3
        if s == 0:
            s0 |= 1 << r
        elif s == 1:
            s1 |= 1 << r
        elif s == 2:
            s2 |= 1 << r
        else:
            s3 |= 1 << r

    # 同花 / 同花顺：7 张牌里有同花就不可能同时有葫芦或四条，可以直接返回
    for m in (s0, s1, s2, s3):
        if m.bit_count() >= 5:
            hi = _STRAIGHT[m]
            if hi >= 0:
                return STRAIGHT_FLUSH << 20 | hi << 16
            return FLUSH << 20 | _TOP5[m]

    mask = s0 | s1 | s2 | s3
    quad = trips = pair1 = pair2 = -1
    for r in range(12, -1, -1):
        n = cnt[r]
        if n < 2:
            continue
        if n == 4:
            quad = r
        elif n == 3 and trips < 0:
            trips = r
        elif pair1 < 0:  # 第二个三条在这里当对子用
            pair1 = r
        elif pair2 < 0:
            pair2 = r

    if quad >= 0:
        return QUADS << 20 | quad << 16 | _TOP1[mask & ~(1 << quad)] << 12
    if trips >= 0 and pair1 >= 0:
        return FULL_HOUSE << 20 | trips << 16 | pair1 << 12
    hi = _STRAIGHT[mask]
    if hi >= 0:
        return STRAIGHT << 20 | hi << 16
    if trips >= 0:
        return TRIPS << 20 | trips << 16 | _TOP2[mask & ~(1 << trips)] << 8
    if pair2 >= 0:
        rest = mask & ~(1 << pair1) & ~(1 << pair2)
        return TWO_PAIR << 20 | pair1 << 16 | pair2 << 12 | _TOP1[rest] << 8
    if pair1 >= 0:
        return PAIR << 20 | pair1 << 16 | _TOP3[mask & ~(1 << pair1)] << 4
    return _TOP5[mask]


def category(value: int) -> int:
    return value >> 20


def describe(value: int) -> str:
    """牌力 -> '一对 K'、'A 高同花' 这样的中文。"""
    cat = value >> 20
    a = RANK_NAMES[value >> 16 & 15]
    b = RANK_NAMES[value >> 12 & 15]
    if cat == HIGH:
        return f"{a} 高牌"
    if cat == PAIR:
        return f"一对 {a}"
    if cat == TWO_PAIR:
        return f"两对 {a} 和 {b}"
    if cat == TRIPS:
        return f"三条 {a}"
    if cat == STRAIGHT:
        return f"{a} 高顺子"
    if cat == FLUSH:
        return f"{a} 高同花"
    if cat == FULL_HOUSE:
        return f"葫芦 {a} 带 {b}"
    if cat == QUADS:
        return f"四条 {a}"
    return "皇家同花顺" if value >> 16 & 15 == 12 else f"{a} 高同花顺"
