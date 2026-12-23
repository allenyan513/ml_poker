"""Cards and hand-strength comparison.

A card is an integer 0..51: rank = c >> 2 (0..12 stand for 2..A), suit = c & 3.
evaluate() packs the best 5 of 5-7 cards into one integer; a bigger integer is a stronger hand, so they compare directly.
Monte Carlo equity calls this function hundreds of thousands of times, so it is written "flat", with few objects.
"""

from __future__ import annotations

RANKS = "23456789TJQKA"
SUITS = "shdc"  # spades hearts diamonds clubs
SUIT_SYMBOLS = "♠♥♦♣"
RANK_NAMES = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")

HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = ("High card", "Pair", "Two pair", "Three of a kind", "Straight", "Flush", "Full house",
                  "Four of a kind", "Straight flush")


def card(text: str) -> int:
    """'As' -> integer. Ranks 2-9 T J Q K A, suits s h d c."""
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def cards(text: str) -> list[int]:
    """'As Kd 7c' -> [..], for writing cards in tests."""
    return [card(t) for t in text.split()]


def code(c: int) -> str:
    """Integer -> 'As' (plain ASCII form, used when saving records)."""
    return RANKS[c >> 2] + SUITS[c & 3]


def pretty(c: int) -> str:
    """Integer -> 'A♠' (the form shown to people)."""
    return RANK_NAMES[c >> 2] + SUIT_SYMBOLS[c & 3]


def new_deck() -> list[int]:
    return list(range(52))


# ---- Small precomputed tables: the index is a 13-bit mask of "which ranks are present" ----

def _straight_high(mask: int) -> int:
    for hi in range(12, 3, -1):
        if (mask >> (hi - 4)) & 0x1F == 0x1F:
            return hi
    if mask & 0x100F == 0x100F:  # A2345, the 5 is the top card
        return 3
    return -1


def _top(mask: int, k: int) -> int:
    """The k highest ranks in the mask, 4 bits each, packed high to low into one number (padded with 0 if short)."""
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
    """Strength of the best 5 of 5-7 cards. Result = category << 20 | the ranks used to break ties."""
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

    # Flush / straight flush: with 7 cards a flush rules out a full house or four of a kind, so return right away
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
        elif pair1 < 0:  # a second three of a kind is used as a pair here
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
    """Hand strength -> English text such as 'Pair of K' or 'A-high flush'."""
    cat = value >> 20
    a = RANK_NAMES[value >> 16 & 15]
    b = RANK_NAMES[value >> 12 & 15]
    if cat == HIGH:
        return f"{a} high"
    if cat == PAIR:
        return f"Pair of {a}"
    if cat == TWO_PAIR:
        return f"Two pair, {a} and {b}"
    if cat == TRIPS:
        return f"Three of a kind, {a}"
    if cat == STRAIGHT:
        return f"{a}-high straight"
    if cat == FLUSH:
        return f"{a}-high flush"
    if cat == FULL_HOUSE:
        return f"Full house, {a} over {b}"
    if cat == QUADS:
        return f"Four of a kind, {a}"
    return "Royal flush" if value >> 16 & 15 == 12 else f"{a}-high straight flush"
