"""First-generation bots: no learning, they just decide by "estimated equity vs pot odds", with a few parameters tuned into three styles.

A bot only gets a View and cannot see other players' hole cards. A trained AI that implements the same act(view) can sit at the same table later.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .game import CALL, CHECK, FOLD, PREFLOP, RAISE, Action, View
from .odds import quick_equity, strength


@dataclass(frozen=True)
class Style:
    key: str
    name: str
    open_at: float       # with no bet to face, bet once strength reaches this
    raise_at: float      # facing a bet, raise once strength reaches this
    margin: float        # equity a call needs on top of the pot odds; negative = loves to call even without the odds
    respect: float       # more careful the bigger the opponent bets: extra required = respect × bet as a fraction of the pot
    preflop_fold: float  # facing a bet preflop, just don't play below this strength
    bluff: float         # chance of stealing (betting) when the hand is not good enough
    size: tuple[float, float]  # bet size: a range, as a fraction of the pot


STYLES = {
    "c": Style("c", "Calling station", open_at=0.80, raise_at=0.90, margin=-0.08, respect=0.00,
               preflop_fold=0.00, bluff=0.00, size=(0.4, 0.6)),
    "t": Style("t", "Tight-aggressive", open_at=0.62, raise_at=0.75, margin=0.04, respect=0.12,
               preflop_fold=0.47, bluff=0.05, size=(0.6, 0.9)),
    "l": Style("l", "Loose-aggressive", open_at=0.52, raise_at=0.66, margin=-0.02, respect=0.05,
               preflop_fold=0.38, bluff=0.18, size=(0.6, 1.0)),
}


class Bot:
    def __init__(self, style: Style | str, seed: int | None = None, iters: int = 300):
        self.style = STYLES[style] if isinstance(style, str) else style
        self.rng = random.Random(seed)
        self.iters = iters  # simulations per decision; 300 gives an error of about 3%, enough for a rule-based bot

    def act(self, view: View) -> Action:
        st, rng, lg = self.style, self.rng, view.legal
        n_opp = view.opponents
        eq = quick_equity(list(view.hole), list(view.board), n_opp, self.iters, rng)
        s = strength(eq, n_opp)
        pot, call = view.pot, lg.call
        raises = sum(1 for street, _, kind, _ in view.history
                     if street == view.street and kind == "raise")

        if call == 0:
            if lg.raise_max and (s >= st.open_at or rng.random() < st.bluff):
                return self._raise(view)
            return CHECK

        if view.street == PREFLOP and s < st.preflop_fold:
            return FOLD
        if view.street == PREFLOP and raises == 0:
            bar = st.open_at  # only the blinds so far preflop: this is an "open", so use the betting bar
        else:
            bar = st.raise_at + 0.10 * raises  # each extra raise needs a stronger hand to raise again, so bots don't raise each other all-in
        if lg.raise_max and s >= bar:
            return self._raise(view)
        if lg.raise_max and raises <= 1 and rng.random() < st.bluff / 3:
            return self._raise(view)
        need = call / (pot + call)
        pressure = min(call / max(pot - call, 1), 1.5)  # the opponent's bet as a fraction of the pot before it
        if eq >= need + st.margin + st.respect * pressure:
            return CALL
        return FOLD

    def _raise(self, view: View) -> Action:
        lg = view.legal
        frac = self.rng.uniform(*self.style.size)
        to = view.current_bet + round(frac * (view.pot + lg.call))
        to = max(lg.raise_min, min(to, lg.raise_max))
        if to > 0.75 * lg.raise_max:  # most of the stack is going in already, don't leave crumbs behind
            to = lg.raise_max
        return RAISE(to)


class RandomBot:
    """Random: picks at random among the legal actions. Used to stress-test the engine, and the least a bot has to beat."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, view: View) -> Action:
        rng, lg = self.rng, view.legal
        options = ["passive"]
        if lg.fold:
            options.append("fold")
        if lg.raise_max:
            options.append("raise")
        pick = rng.choice(options)
        if pick == "fold":
            return FOLD
        if pick == "raise":
            r = rng.random()
            if r < 0.5:
                return RAISE(lg.raise_min)
            if r < 0.8:
                return RAISE(rng.randint(lg.raise_min, lg.raise_max))
            return RAISE(lg.raise_max)
        return CHECK if lg.check else CALL
