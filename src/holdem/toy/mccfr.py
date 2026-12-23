"""Sampled CFR (MCCFR, external sampling): each iteration walks only a small part of the tree.

cfr.py walks the whole tree every iteration, which stops working once the tree gets big. Here the walk
is different, and the two players take turns being "the learner":

- At a **chance node**: sample one deal and continue.
- At the **opponent's** turn: sample one action from their strategy for this iteration and continue.
- At the **learner's own** turn: try every action, which is how we find out "how much more another
  action would have made", i.e. the regret.

One iteration sees only one sample, so luck is involved; but the sampling is fair, luck cancels out
over many iterations, and the average strategy converges to the optimum just as in cfr.py. The price
is a jittery curve; the gain is that each iteration is far cheaper.

One more difference from cfr.py: the table is built as the walk goes, with no need to count every
infoset up front (hold'em has too many to count). It also depends only on the interface in base.py.
"""

from __future__ import annotations

import random

from .base import CHANCE, Strategy, draw, sample
from .cfr import regret_matching


class MCCFR:
    def __init__(self, game, seed: int | None = None):
        self.game = game
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[str, float]] = {}  # cumulative regret, created when first reached
        self.total: dict[str, dict[str, float]] = {}   # cumulative strategy
        self.iterations = 0
        self.nodes = 0  # states visited in total: a measure of the work done

    def current(self) -> Strategy:
        """This iteration's strategy (only the infosets reached so far)."""
        return {key: regret_matching(r) for key, r in self.regret.items()}

    def average(self) -> Strategy:
        """The average strategy over all iterations: this is what was actually learned. Infosets never reached are not in it."""
        out = {}
        for key, sums in self.total.items():
            total = sum(sums.values())
            out[key] = ({a: v / total for a, v in sums.items()} if total > 0
                        else {a: 1 / len(sums) for a in sums})
        return out

    def step(self) -> None:
        """Run one iteration: each player is the learner once."""
        for me in (0, 1):
            self._walk(self.game.root(), me)
        self.iterations += 1

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def _walk(self, s, me: int) -> float:
        """Walk on from state s by sampling and return how much the learner me wins (one sample, not the exact average)."""
        game = self.game
        self.nodes += 1
        if game.is_over(s):
            return game.payoff(s)[me]
        p = game.player(s)
        if p == CHANCE:  # chance: sample just one deal
            return self._walk(game.next(s, draw(game, s, self.rng)), me)

        key = game.infoset(s)
        regret = self.regret.get(key)
        if regret is None:  # first time at this infoset: create its table entries now
            acts = game.actions(s)
            regret = self.regret[key] = {a: 0.0 for a in acts}
            self.total[key] = {a: 0.0 for a in acts}
        probs = regret_matching(regret)

        if p != me:  # opponent: add their strategy for this iteration to the cumulative strategy, then sample one action
            total = self.total[key]
            for a, pr in probs.items():
                total[a] += pr
            return self._walk(game.next(s, sample(list(probs.items()), self.rng)), me)

        # learner: walk every action
        gain = {a: self._walk(game.next(s, a), me) for a in probs}
        node = sum(pr * gain[a] for a, pr in probs.items())
        for a in probs:
            regret[a] += gain[a] - node  # sampling already got here with the right probability, so no extra "reach" weight
        return node
