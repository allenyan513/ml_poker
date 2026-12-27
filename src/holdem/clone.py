"""Phase 5: the pro clone at the table, with nothing but the standard library.

Training (deep/clone.py) needs PyTorch; playing does not. The network is small (about 90,000 numbers: three lookup
tables and seven layers of "multiply, add, keep what is positive"), so one decision is computed here in plain Python
in a few milliseconds. That lets the same bot run in the browser (Pyodide has no PyTorch) and in the command line.

    View  ->  encode(view): 7 card ids + 34 numbers  ->  forward(weights, row): one score per output cell
          ->  illegal cells dropped, softmax  ->  one cell drawn  ->  realize(view, cell): an action in chips

Everything that turns a View into inputs and an output cell back into chips lives here and is shared with training,
so what the network is shown at the table is exactly what it was shown when it learned.

The shipped model is src/holdem/data/clone.json.gz (the professionals of the Pluribus hands), written by
`clone --export` from a trained data/models/clone-<who>.pt.
"""

from __future__ import annotations

import gzip
import json
import math
import random
from bisect import bisect_right
from operator import mul
from pathlib import Path

from .game import CALL, CHECK, FOLD, PREFLOP, RAISE, Action, Game, View

NONE = 52                                          # card id for "not dealt yet"

# Output cells: 0 fold, 1 check or call, then raise sizes, last one all-in.
# A size is "call first, then add this fraction of the pot" (the same meaning as in betting.py).
BORDERS = (0.3, 0.45, 0.6, 0.8, 1.1, 1.6, 2.5)   # 8 size classes: below 0.3 pot, 0.3-0.45, ..., above 2.5 pot
TOP = 4.0                                          # the last class is drawn between 2.5 and 4 pots
PASS, FIRST = 1, 2
ALLIN = FIRST + len(BORDERS) + 1
OUTPUTS = ALLIN + 1


def fraction(view: View, to: int) -> float:
    """A raise to `to`, as a fraction of the pot after calling."""
    return (to - view.current_bet) / (view.pot + view.legal.call)


def span(view: View) -> tuple[float, float]:
    """The smallest and the largest (all-in) raise allowed, as pot fractions. (0, 0) when no raise is allowed."""
    lg = view.legal
    return (fraction(view, lg.raise_min), fraction(view, lg.raise_max)) if lg.raise_max else (0.0, 0.0)


def label(view: View, action: Action) -> int:
    """Which output cell this action is."""
    if action.kind == "fold":
        return 0
    if action.kind != "raise":
        return PASS
    if action.amount >= view.legal.raise_max:
        return ALLIN
    return FIRST + bisect_right(BORDERS, fraction(view, action.amount))


def allowed(view: View) -> list[bool]:
    """Which output cells are legal here: no folding for free, only size classes that overlap the legal raise range."""
    lg = view.legal
    mask = [False] * OUTPUTS
    mask[0], mask[PASS] = lg.fold, True
    if lg.raise_max:
        mask[ALLIN] = True
        lo, hi = span(view)
        edges = (-math.inf, *BORDERS, math.inf)
        for k in range(len(BORDERS) + 1):
            mask[FIRST + k] = lo < hi and edges[k + 1] > lo and edges[k] < hi
    return mask


def realize(view: View, cell: int, rng: random.Random, top: float = TOP) -> Action:
    """Output cell -> a real action in chips. Sized raises are drawn evenly inside their class, clamped to what is legal."""
    lg = view.legal
    if cell == 0:
        return FOLD
    if cell == PASS:
        return CHECK if lg.check else CALL
    if cell == ALLIN:
        return RAISE(lg.raise_max)
    lo, hi = span(view)
    edges = (lo, *BORDERS, top)
    a, b = max(edges[cell - FIRST], lo), min(edges[cell - FIRST + 1], hi)
    f = rng.uniform(a, b) if b > a else a
    to = view.current_bet + round(f * (view.pot + lg.call))
    return RAISE(max(lg.raise_min, min(to, lg.raise_max - 1)))   # one chip short of all-in at most: all-in is its own cell


# ---- What the network is shown ----

def numbers(view: View) -> list[float]:
    """The betting situation as a short row of numbers, all computed from the View (chips are counted in big blinds)."""
    n, me, bb, lg = len(view.stacks), view.seat, view.bb, view.legal
    pot, call, stack = view.pot, lg.call, view.stacks[me]
    others = [i for i in range(n) if view.in_hand[i] and i != me]
    can = [i for i in others if view.stacks[i] > 0]
    if view.street == PREFLOP:
        first = (view.button + 3) % n if n > 2 else view.button   # left of the big blind
    else:
        first = (view.button + 1) % n
    behind = sum((i - first) % n > (me - first) % n for i in can)   # players still to act after me in this round's order

    now = [(seat, kind) for street, seat, kind, _ in view.history if street == view.street]
    raises = sum(kind == "raise" for _, kind in now)
    callers = 0
    for _, kind in now:
        callers = 0 if kind == "raise" else callers + (kind == "call")
    earlier = [seat for street, seat, kind, _ in view.history if street < view.street and kind == "raise"]
    early_raises = sum(1 for street, _, kind, _ in view.history if street == PREFLOP and kind == "raise")
    lo, hi = span(view)

    def size(chips: float) -> float:
        return math.log1p(chips / bb) / 6

    street = [0.0] * 4
    street[view.street] = 1.0
    seat = [0.0] * 6
    # 0 button, 1 small blind, 2 big blind, ... Heads-up the player off the button is the big blind, so it gets the big
    # blind's slot (the training hands are all six-player, where one seat past the button is the small blind).
    seat[2 if n == 2 and me != view.button else min((me - view.button) % n, 5)] = 1.0
    count = [0.0] * 5
    count[min(raises, 4)] = 1.0
    return [*street, *seat, n / 6, (len(others) + 1) / 6, len(can) / 5, behind / 5,
            size(pot), size(call), call / (pot + call), size(stack), min(stack / pot, 20) / 20,
            size(min(stack, max((view.stacks[i] for i in can), default=0))),
            size(view.current_bet), size(view.bets[me]),
            *count, min(callers, 5) / 5, float(any(s == me for s, _ in now)), min(early_raises, 4) / 4,
            float(bool(earlier) and earlier[-1] == me), float(bool(earlier) and earlier[-1] != me),
            min(lo, 5) / 5, min(hi, 5) / 5]


def encode(view: View) -> list[float]:
    """One input row: 7 card ids (2 hole cards + 5 board slots, 52 = not dealt yet), then numbers(view)."""
    board = list(view.board)
    return [*view.hole, *board, *[NONE] * (5 - len(board)), *numbers(view)]


def _width() -> int:
    game = Game(["a", "b", "c"])
    game.start_hand()
    return len(numbers(game.view(game.to_act)))


NUMBERS = _width()


# ---- The network, computed by hand ----

def _layer(layer, x: list[float], relu: bool = True) -> list[float]:
    """One layer: every output is a weighted sum of the inputs plus a constant; negative results become 0 (except in the last layer)."""
    weights, bias = layer
    out = [sum(map(mul, row, x)) + b for row, b in zip(weights, bias)]
    return [v if v > 0 else 0.0 for v in out] if relu else out


def forward(w: dict, row: list[float]) -> list[float]:
    """The same arithmetic as HoldemNet.forward in deep/hunl.py (a test compares the two): one score per output cell.

    w["cards"] holds one vector per card id (card + rank + suit vectors already added up; all zeros for "not dealt").
    """
    vectors = [w["cards"][int(c)] for c in row[:7]]
    groups = (vectors[:2], vectors[2:5], vectors[5:6], vectors[6:7])       # hole cards, flop, turn, river: summed per group
    x = [sum(column) for group in groups for column in zip(*group)]
    for layer in w["seen"]:
        x = _layer(layer, x)                                                # what the cards mean
    x = x + _layer(w["bets"], row[7:])                                      # ... next to what the betting looks like
    for layer in w["both"][:-1]:
        x = _layer(layer, x)
    return _layer(w["both"][-1], x, relu=False)


def choose(scores: list[float], mask: list[bool], bias: list[float] | None = None) -> list[float]:
    """Scores -> probabilities over the legal cells (softmax); illegal cells get 0. A persona's bias is added to the scores first."""
    if bias:
        scores = [s + b for s, b in zip(scores, bias)]
    top = max(s for s, ok in zip(scores, mask) if ok)
    raw = [math.exp(s - top) if ok else 0.0 for s, ok in zip(scores, mask)]
    total = sum(raw)
    return [v / total for v in raw]


# ---- Characters ----
#
# One network, several characters. The network's scores say what the professionals would do; a persona adds a fixed
# number to some scores before the dice are rolled. +1 on a score makes that action e (2.7) times more likely against
# the others, whatever the cards. So the judgement (which hands, which spots) is still the professionals', and the
# persona only leans it: looser, tighter, more passive, bigger. The numbers are hand-set, not learned from anyone;
# they were tuned with the style yardstick (`clone --personas`) until each character's numbers looked like its name.

class Persona:
    def __init__(self, key: str, name: str, about: str, fold: float = 0.0, call: float = 0.0, raises: float = 0.0,
                 big: float = 0.0, allin: float = 0.0, top: float = TOP):
        self.key, self.name, self.about, self.top = key, name, about, top
        sizes = len(BORDERS) + 1
        tilt = [big * (2 * k / (sizes - 1) - 1) for k in range(sizes)]      # -big on the smallest size class ... +big on the largest
        self.bias = [fold, call, *[raises + t for t in tilt], raises + allin]


PERSONAS = {p.key: p for p in (
    Persona("pro", "Solid pro", "Plays like the professionals it copied"),
    Persona("maniac", "Maniac", "Raises far too often and far too big", fold=-2.0, raises=2.0, big=3.0, allin=1.0, top=8.0),
    Persona("station", "Calling station", "Hates folding, rarely raises", fold=-3.0, call=2.0, raises=-1.0),
    Persona("rock", "Rock", "Folds almost everything and waits for a big hand", fold=2.0, raises=-0.3),
    Persona("gambler", "Gambler", "Plays a normal range but bets huge", big=4.5, allin=1.5, top=8.0),
)}


# ---- At the table ----

def shipped_path() -> Path:
    return Path(__file__).parent / "data" / "clone.json.gz"


def read(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        w = json.load(f)
    meta = w["meta"]
    if meta["outputs"] != OUTPUTS or meta["numbers"] != NUMBERS:
        raise ValueError(f"{path} was made with other inputs or outputs; export it again: clone --export")
    return w


_LOADED: dict = {}


class CloneBot:
    """Same act(view) as every other bot. Plays at any table size; it only ever gets a View."""

    name = "Pro clone"

    def __init__(self, weights: dict, seed: int | float | None = None, persona: str = "pro"):
        self.weights, self.rng = weights, random.Random(seed)
        self.who = weights["meta"]["who"]
        self.persona = PERSONAS[persona]

    @classmethod
    def load(cls, seed=None, path: Path | None = None, persona: str = "pro") -> "CloneBot":
        path = path or shipped_path()
        if path not in _LOADED:
            _LOADED[path] = read(path)
        return cls(_LOADED[path], seed, persona)

    def probs(self, view: View) -> list[float]:
        return choose(forward(self.weights, encode(view)), allowed(view), self.persona.bias)

    def act(self, view: View) -> Action:
        cell = self.rng.choices(range(OUTPUTS), self.probs(view))[0]
        return realize(view, cell, self.rng, self.persona.top)
