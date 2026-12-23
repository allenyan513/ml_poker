"""CFR (counterfactual regret minimization): play against yourself and learn a strategy that cannot be exploited.

Each iteration does three things:
1. Set this iteration's strategy from the "regret": the more you regret not taking an action,
   the more often you take it this iteration (regret matching).
2. Walk the whole tree and work out, at each infoset, what each action wins and what the
   current strategy wins on average.
3. The difference is the regret; add it up. Also add this iteration's strategy to the "cumulative strategy".

Each iteration's strategy keeps swinging back and forth and never settles; what converges to the
optimum is the **average strategy** over all iterations.
This is the most basic version: every iteration walks the whole tree and updates both players at once.
It depends only on the interface in base.py, so a new game needs no change here.
"""

from __future__ import annotations

from .base import CHANCE, Strategy, infosets


def regret_matching(regret: dict[str, float]) -> dict[str, float]:
    """Regret -> this iteration's strategy: only positive regret counts, split in proportion; no regret at all means play evenly."""
    positive = {a: r if r > 0 else 0.0 for a, r in regret.items()}
    total = sum(positive.values())
    if total > 0:
        return {a: r / total for a, r in positive.items()}
    return {a: 1 / len(regret) for a in regret}


class CFR:
    def __init__(self, game):
        self.game = game
        sets = infosets(game)
        self.regret = {key: {a: 0.0 for a in acts} for key, (_, acts) in sets.items()}  # cumulative regret
        self.total = {key: {a: 0.0 for a in acts} for key, (_, acts) in sets.items()}   # cumulative strategy
        self.iterations = 0
        self._now: Strategy = {}

    def current(self) -> Strategy:
        """This iteration's strategy (set by the cumulative regret)."""
        return {key: regret_matching(r) for key, r in self.regret.items()}

    def average(self) -> Strategy:
        """The average strategy over all iterations: this is what was actually learned."""
        out = {}
        for key, sums in self.total.items():
            total = sum(sums.values())
            out[key] = ({a: v / total for a, v in sums.items()} if total > 0
                        else {a: 1 / len(sums) for a in sums})
        return out

    def step(self) -> float:
        """Run one iteration. Returns how much the first player wins per hand on average under this iteration's strategy."""
        self._now = self.current()  # one strategy for the whole iteration; updates take effect together afterwards
        value = self._walk(self.game.root(), 1.0, 1.0, 1.0)
        self.iterations += 1
        return value

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def _walk(self, s, reach0: float, reach1: float, reach_deal: float) -> float:
        """From state s onward, how much the first player wins on average. The three reach values are the
        probabilities that the first player, the second player and chance each "get here"."""
        game = self.game
        if game.is_over(s):
            return game.payoff(s)[0]
        p = game.player(s)
        if p == CHANCE:
            return sum(pr * self._walk(game.next(s, a), reach0, reach1, reach_deal * pr)
                       for a, pr in game.chance(s))

        key = game.infoset(s)
        probs = self._now[key]
        sign = 1.0 if p == 0 else -1.0  # the second player's payoff is minus the first player's
        gain = {}                       # what each action is worth to the current player
        node = 0.0                      # what the current strategy is worth to the current player
        for a, pr in probs.items():
            if p == 0:
                v = self._walk(game.next(s, a), reach0 * pr, reach1, reach_deal)
            else:
                v = self._walk(game.next(s, a), reach0, reach1 * pr, reach_deal)
            gain[a] = sign * v
            node += pr * gain[a]

        # Regret is weighted by "the probability that others bring me here": the opponent's and chance's, not my own
        others = (reach1 if p == 0 else reach0) * reach_deal
        mine = reach0 if p == 0 else reach1
        regret, total = self.regret[key], self.total[key]
        for a, pr in probs.items():
            regret[a] += others * (gain[a] - node)
            total[a] += mine * pr
        return sign * node
