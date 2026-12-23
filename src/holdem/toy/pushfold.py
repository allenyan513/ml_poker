"""Push/fold: the first hold'em problem that uses real cards.

Heads-up, each player has stack big blinds (blinds included). The small blind posts 0.5, the big blind 1.
- The small blind acts first and has two choices: go all-in, or fold (losing 0.5).
- After an all-in the big blind has two choices: call (both hands are shown and the five board cards
  decide the winner), or fold (losing 1).

With very short stacks (up to ten-odd big blinds) real heads-up hold'em is played pretty much like this,
and the game is small enough to solve exactly; published answer tables exist to compare against.

Cards are the 169 starting-hand classes (see preflop.py). State = (small blind's hand, big blind's hand,
action string); actions: p all-in, c call, f fold.
Dealing is one step: 28561 combinations of "which class the small blind holds, which the big blind holds",
with probabilities from the number of concrete deals.
After a call no board cards are dealt one by one; the result comes straight from the equity table:
average win = stack × (2 × equity − 1).

Written to the same base.py interface, so CFR, sampled CFR and exploitability all work as they are.
"""

from __future__ import annotations

import random
from itertools import accumulate

from ..preflop import CLASSES, INDEX, load
from .base import CHANCE, Strategy, infosets

ACTION_NAMES = {"p": "all-in", "c": "call", "f": "fold"}
_OVER = {"f", "pf", "pc"}
_ALL_DEALS = 1326 * 1225  # 1326 two-card hands for the small blind × 2 of the remaining 50 cards for the big blind


class PushFold:
    name = "pushfold"
    title = "Push/fold"
    action_names = ACTION_NAMES
    default_iterations = 300
    default_iterations_mccfr = 5_000_000

    def __init__(self, stack: float = 10):
        self.stack = stack
        self.equity, counts = load()
        self._deals = [((i, j), counts[i][j] / _ALL_DEALS) for i in range(169) for j in range(169)]
        self._outcomes = [d for d, _ in self._deals]
        self._cumulative = list(accumulate(p for _, p in self._deals))
        self.title = f"Push/fold ({stack:g} bb each)"
        self.value_note = "results are in big blinds; the small blind is the first player"

    def root(self):
        return (-1, -1, "")

    def is_over(self, s) -> bool:
        return s[2] in _OVER

    def player(self, s) -> int:
        if s[0] < 0:
            return CHANCE
        return len(s[2])  # the small blind (0) acts first, the big blind (1) second

    def chance(self, s):
        return self._deals

    def draw(self, s, rng: random.Random):
        """Sample one deal. Picked by probability from the 28561, with a binary search instead of counting from the start."""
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
            return (-0.5, 0.5)   # small blind folds and loses the small blind
        if h == "pf":
            return (1.0, -1.0)   # big blind folds and loses the big blind
        won = self.stack * (2 * self.equity[i][j] - 1)  # showdown: the average result worked out from equity
        return (won, -won)

    def infoset(self, s) -> str:
        """What the current player can see: their hand class and the actions so far. 'AKs:' is the small blind, 'AKs:p' the big blind facing an all-in."""
        return f"{CLASSES[s[len(s[2])]]}:{s[2]}"

    # ---- for human readers ----

    def hand(self, s, player: int) -> str:
        return CLASSES[s[player]]

    def sort_key(self, key: str):
        name, h = key.split(":")
        return (len(h), INDEX[name])

    def describe(self, key: str) -> str:
        name, h = key.split(":")
        return f"Big blind holds {name}: small blind went all-in" if h else f"Small blind holds {name}: first to act"

    def examples(self) -> dict[str, tuple[str, Strategy]]:
        sets = infosets(self)

        def fixed(prefer: str) -> Strategy:
            out = {}
            for key, (_, acts) in sets.items():
                pick = next(a for a in prefer if a in acts)
                out[key] = {a: 1.0 if a == pick else 0.0 for a in acts}
            return out

        return {
            "random": ("Random: every action half the time", {k: {a: 0.5 for a in acts} for k, (_, acts) in sets.items()}),
            "maniac": ("Maniac: goes all-in and calls with any hand", fixed("pc")),
            "rock": ("Rock: folds every hand", fixed("f")),
        }


def grid(strategy: Strategy, suffix: str, action: str) -> list[list[float]]:
    """Lay the strategy out as 13×13: rows and columns both run A to 2. Pairs on the diagonal, suited top right, offsuit bottom left."""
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
    """The share of all starting hands that take this action (weighted by concrete hands per class: pair 6, suited 4, offsuit 12)."""
    weight = {name: 6 if len(name) == 2 else 4 if name.endswith("s") else 12 for name in CLASSES}
    return sum(weight[n] * strategy[f"{n}:{suffix}"][action] for n in CLASSES) / 1326


# ---- Published answers: for comparison only, not used in training ----
# Source: pokerstrategy.com "Nash Ranges for the Push-or-Fold Play" (the no-ante table, data from the holdemresources.net calculator).
# Stacks are counted before posting blinds, same as stack here. The source notes that programs differ by about 0.5%.

# big blinds each -> (% of hands the small blind pushes, % of hands the big blind calls)
PUBLIC_SHARE = {
    1: (100.0, 100.0), 2: (94.6, 96.4), 3: (84.6, 96.4), 4: (78.3, 82.2), 5: (74.1, 68.6),
    6: (70.1, 59.6), 7: (66.2, 50.8), 8: (62.6, 48.4), 9: (58.7, 42.7), 10: (56.6, 38.5),
    11: (54.4, 36.3), 12: (51.4, 33.0), 13: (49.0, 31.8), 14: (49.0, 30.0), 15: (45.7, 28.4),
    16: (43.3, 27.1), 17: (43.3, 25.0), 18: (42.1, 23.8), 19: (40.9, 22.6), 20: (40.9, 21.7),
}
# big blinds each -> (hands the small blind pushes, hands the big blind calls), in standard poker notation:
# 22+ is every pair, Kx+ is any hand with a K or higher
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
    """Expand notation like '22+, Kx+, Q7o+, T9s' into a set of starting-hand names."""
    ranks = "23456789TJQKA"
    out: set[str] = set()
    for part in text.split(","):
        part = part.strip()
        plus = part.endswith("+")
        core = part.rstrip("+")
        hi = ranks.index(core[0])
        if core[1] == "x":  # Kx+: every non-pair whose high card is K (with +, higher ones too)
            for h in range(hi, 13 if plus else hi + 1):
                for lo in range(h):
                    out |= {ranks[h] + ranks[lo] + "s", ranks[h] + ranks[lo] + "o"}
        elif core[0] == core[1]:  # 22+: this pair (with +, higher ones too)
            out |= {ranks[r] * 2 for r in range(hi, 13 if plus else hi + 1)}
        else:  # Q7o+: same high card, low card from 7 upward
            lo = ranks.index(core[1])
            out |= {core[0] + ranks[k] + core[2] for k in range(lo, hi if plus else lo + 1)}
    return out
