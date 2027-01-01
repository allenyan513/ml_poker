"""Equity, pot odds and hints.

Functions here only take a View (or hole cards and a board passed in directly) and never see other players' hole cards:
equity is simulated assuming "the opponents hold two random cards", so it runs optimistic when an opponent bets big.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .cards import CATEGORY_NAMES, RANK_NAMES, describe, evaluate
from .game import View


def equity(hole: list[int], board: list[int], n_opp: int, iters: int, rng: random.Random) -> float:
    """Monte Carlo equity estimate: deal the missing board cards and the opponents' hole cards at random iters times and count my wins.

    A split counts as a share (a two-way split is 0.5 wins). The error is about 0.5 / sqrt(iters).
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


def quick_equity(hole: list[int], board: list[int], n_opp: int, iters: int, rng: random.Random) -> float:
    """equity() for players that are asked millions of times (the rule bots). Before the flop the answer is read from a
    table (preflop.crowd: the 169 starting hands against 1 to 8 random hands) and the simulation's noise is drawn on top,
    so a bot behaves as it did with `iters` simulations, borderline hands included, at none of the cost."""
    if board or not 1 <= n_opp <= 8:
        return equity(hole, board, n_opp, iters, rng)
    from .preflop import INDEX, crowd, hand_class
    eq = crowd()[INDEX[hand_class(*hole)]][n_opp - 1]
    return min(max(rng.gauss(eq, (eq * (1 - eq) / iters) ** 0.5), 0.0), 1.0)


def strength(eq: float, n_opp: int) -> float:
    """Put multiway equity on the same yardstick as heads-up: an average hand is 0.5.

    Heads-up it is just the equity; at a 6-player table the average equity is only 1/6, and times (players)/2 it is back at 0.5.
    """
    return min(eq * (n_opp + 1) / 2, 1.0)


def outs(hole: list[int], board: list[int]) -> dict[int, int]:
    """Which next cards would move my hand up a category. Returns {category made: number of cards}.

    Only counts improvements that really come from my hole cards: the board pairing itself, where "everyone moves up together", does not count.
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
        return f"Pocket {RANK_NAMES[ra]}"
    suited = "suited" if a & 3 == b & 3 else "offsuit"
    return f"{RANK_NAMES[ra]} {RANK_NAMES[rb]} {suited}"


@dataclass(frozen=True)
class Hint:
    pot: int             # pot (including the opponent's current bet)
    to_call: int
    need: float          # equity a call needs to break even; 0 when there is nothing to call
    equity: float        # estimated equity (opponents hold random cards)
    ev_call: float       # how many more chips calling wins on average than folding
    n_opp: int
    made: str            # the hand I hold right now
    outs: tuple[tuple[str, int], ...]  # draws: (category made, number of cards), biggest first
    outs_chance: float   # chance that the next card is any one of them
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
            advice, reason = "Bet", f"Equity {eq:.0%} is ahead; bet half pot to pot and make worse hands pay"
        else:
            advice, reason = "Check", "Hand strength is average; see the next card for free"
    else:
        edge = eq - need
        pressure = call / max(pot - call, 1)  # the opponent's bet as a fraction of the pot before it
        if edge < 0:
            advice, reason = "Fold", f"Equity {eq:.0%} is below the required {need:.0%}; calling loses in the long run"
        elif s >= 0.75 and can_raise:
            advice, reason = "Raise", f"Equity {eq:.0%} is well above the required {need:.0%}"
        elif edge < 0.05 + 0.10 * min(pressure, 1.5):
            # Equity assumes "the opponent holds random cards"; one who bets big usually holds better, so don't call on a thin edge
            if pressure >= 0.75:
                advice, reason = "Fold", (f"Equity {eq:.0%} is only a little above the required {need:.0%}, "
                                         "and an opponent betting this big usually holds better than random cards")
            else:
                advice, reason = "Marginal call", f"Equity {eq:.0%} is only a little above the required {need:.0%}; fold if the opponent raises again"
        else:
            advice, reason = "Call", f"Equity {eq:.0%} is above the required {need:.0%}, but not strong enough to raise"

    return Hint(pot=pot, to_call=call, need=need, equity=eq, ev_call=ev, n_opp=n_opp, made=made,
                outs=groups, outs_chance=total / unseen if total else 0.0,
                advice=advice, reason=reason)
