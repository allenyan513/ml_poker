"""Blueprint bot: takes a trained blueprint to the Phase 1 table. Like the rule-based bots, it only implements act(view).

The blueprint only knows a shrunken world (a few bet sizes, cards sorted into a few buckets), while anything can happen at a real table, so every action takes three steps:

1. **Find its place in the blueprint**: map the public actions of this hand so far, one by one, onto actions the blueprint knows, ending at a point in the betting tree.
   The opponent can raise by any amount: it is converted by "what fraction of the pot was added" to the nearest known size (bet translation, translate).
2. **Look it up**: preflop use the 169 classes; after the flop compute the hand strength and find its bucket, build the infoset (decision point), and sample an action with the blueprint's probabilities.
3. **Turn it back into real chips**: half pot and pot are taken from the **real** pot and clamped to the legal range.

When nothing matches (it has left the blueprint: say the opponent raised more times on one street than the blueprint allows, or the blueprint thinks everyone is all-in when they are not),
it falls back to a simple cautious rule: check when the card is free; facing a bet, call only when hand strength beats the pot odds by a margin, otherwise fold.

Heads-up only (two players). Each action only looks at the view and remembers nothing itself: the place is walked again from view.history.

Steps 1 and 3 have nothing to do with "where the probabilities come from" and live in TreeBot; BlueprintBot only does step 2 (the lookup).
The Phase 4 network bot (deepcfr/bot.py) uses the same TreeBot and only swaps the lookup for asking the network.
"""

from __future__ import annotations

import random
from pathlib import Path

from .abstraction import SAMPLES, Buckets, default_pool_path, strength
from .betting import SIZES, Node, Rules, Tree
from .train import load_strategy
from ..game import CALL, CHECK, FOLD, RAISE, Action, View
from ..preflop import INDEX, hand_class
from ..preflop import load as load_preflop

SHIPPED = Path(__file__).parents[1] / "data" / "blueprint.json.gz"   # the one shipped with the code (p3-k10, trained for 16 minutes)


def blueprint_path(name: str | None = None) -> Path:
    """Find the blueprint file: with no name, the one shipped with the code; with a name, your own trained data/blueprints/<name>/."""
    if name:
        return default_pool_path().parent / "blueprints" / name / "strategy.json.gz"
    return SHIPPED


def _middle(a: float, b: float) -> float:
    """The border between two sizes a < b: a real bet below it counts as a, above it as b.

    Not simply the midpoint. The bigger the bet, the slower the equity the opponent needs grows (half pot needs 25%, pot 33%, twice the pot 40%),
    so the border is set where "being mistaken for either side costs the same" (pseudo-harmonic mapping): between half pot and pot it is 0.71 of the pot.
    """
    return (b * (1 + a) - 0.5 * (b - a)) / ((1 + a) + 0.5 * (b - a))


class TreeBot:
    """A bot that plays on a betting tree: finds its place, turns actions back into chips, and plays cautiously when nothing matches.

    A subclass only has to answer one question: probs(view, node), the probability of each action at this point (None if it cannot answer).
    """

    def __init__(self, rules: Rules, seed: int | None = None, tree: Tree | None = None, samples: int = SAMPLES):
        self.rules = rules
        self.tree = tree or Tree(rules)
        self.samples = samples                  # samples used when the cautious fallback computes hand strength
        self.rng = random.Random(seed)
        self.counts = {"decisions": 0, "off_tree": 0, "unseen": 0}  # actions taken; how many left the betting tree, how many had no answer
        self._preflop: list[float] | None = None

    def probs(self, view: View, node: Node) -> dict | None:
        raise NotImplementedError

    # ---- 1. Finding its place ----

    def _fraction(self, node: Node, a: str) -> float:
        """What fraction of the pot this blueprint raise really adds (correct even when the minimum raise pushed it up)."""
        street, put0, put1, bet0, bet1 = node.state[:5]
        high = max(bet0, bet1)
        owe = high - (bet0, bet1)[node.player]
        return (node.amounts[a] - high) / (put0 + put1 + owe)

    def translate(self, node: Node, fraction: float, all_in: bool) -> str | None:
        """Which blueprint action at this point a real-table raise that "added fraction of the pot" maps to. None if nothing matches."""
        actions = self.tree.expand(node).actions
        if "a" not in actions:   # the blueprint thinks no more raising is possible here
            return None
        if all_in:
            return "a"
        options = sorted((self._fraction(node, a), a) for a in actions if a in SIZES or a == "a")
        for (low, a), (high, _) in zip(options, options[1:]):
            if fraction < _middle(low, high):
                return a
        return options[-1][1]

    def locate(self, view: View) -> Node | None:
        """Map the public actions of this hand, one by one, onto the blueprint's betting tree. None if the walk fails."""
        tree = self.tree
        small = view.button                     # heads-up: the button is the small blind, player 0 in the blueprint
        bets = {small: view.sb, 1 - small: view.bb}
        pot = view.sb + view.bb
        street = 0
        last = {seat: i for i, (_, seat, _, _) in enumerate(view.history)}
        node = tree.root
        for i, (st, seat, kind, to) in enumerate(view.history):
            if st != street:
                street, bets = st, {0: 0, 1: 0}
            if node.over or node.street != st or node.player != (0 if seat == small else 1):
                return None
            tree.expand(node)
            if kind == "raise":
                high = max(bets.values())
                fraction = (to - high) / (pot + high - bets[seat])
                a = self.translate(node, fraction, view.stacks[seat] == 0 and i == last[seat])
            else:
                a = {"fold": "f", "check": "x", "call": "c"}[kind]
            if a not in node.children:
                return None
            pot += to - bets[seat]
            bets[seat] = to
            node = node.children[a]
        mine = 0 if view.seat == small else 1
        if node.over or node.street != view.street or node.player != mine:
            return None
        if ("f" in tree.expand(node).actions) != (view.legal.call > 0):   # one side has a bet to call and the other does not: no match
            return None
        return node

    # ---- 3. Turning it back into real chips ----

    def realize(self, a: str, view: View) -> Action:
        lg = view.legal
        passive = CALL if lg.call else CHECK
        if a == "f":
            return FOLD if lg.fold else CHECK
        if a in "xc" or not lg.raise_max:   # the blueprint wants to raise but the real table does not allow it (e.g. the opponent is all-in): call
            return passive
        if a == "a":
            return RAISE(lg.raise_max)
        to = view.current_bet + round(SIZES[a] * (view.pot + lg.call))
        return RAISE(max(lg.raise_min, min(to, lg.raise_max)))

    def fallback(self, view: View) -> Action:
        """The cautious fallback once it has left the blueprint: check when free; facing a bet, call only when hand strength beats the pot odds by 10 points."""
        lg = view.legal
        if lg.call == 0:
            return CHECK
        if view.board:
            value = strength(view.hole, view.board, self.samples)
        else:
            if self._preflop is None:   # equity of each starting-hand class against random cards
                equity, deals = load_preflop()
                self._preflop = [sum(e * d for e, d in zip(er, dr)) / sum(dr) for er, dr in zip(equity, deals)]
            value = self._preflop[INDEX[hand_class(*view.hole)]]
        return CALL if value >= lg.call / (view.pot + lg.call) + 0.10 else FOLD

    def act(self, view: View) -> Action:
        if len(view.names) != 2:
            raise ValueError("The blueprint bot only plays heads-up (a two-player table)")
        self.counts["decisions"] += 1
        node = self.locate(view)
        if node is None:
            self.counts["off_tree"] += 1
            return self.fallback(view)
        probs = self.probs(view, node)
        if not probs:
            self.counts["unseen"] += 1
            return self.fallback(view)
        a = self.rng.choices(list(probs), weights=list(probs.values()))[0]
        return self.realize(a, view)


class BlueprintBot(TreeBot):
    """The table version of step 2: preflop the 169 classes; after the flop compute hand strength, find its bucket, and build the infoset to look up in the blueprint."""

    def __init__(self, strategy: dict, meta: dict, seed: int | None = None, cuts: dict | None = None):
        self.buckets = Buckets(meta["k"], cuts)
        super().__init__(Rules(sizes=meta["sizes"], cap=meta["cap"], stack=meta["stack"], sb=meta["sb"], bb=meta["bb"]),
                         seed, samples=self.buckets.samples)
        self.strategy = strategy
        self.name = f"{meta['sizes'] or 'a'}{meta['cap']}-k{meta['k']}"
        self._bucket: dict = {}

    @classmethod
    def load(cls, path: Path | str | None = None, seed: int | None = None) -> "BlueprintBot":
        path = Path(path) if path else blueprint_path()
        if not path.exists():
            raise FileNotFoundError(f"No blueprint file: {path}. Train one first: blueprint --train MINUTES")
        meta, strategy = load_strategy(path)
        return cls(strategy, meta, seed)

    def bucket(self, view: View) -> int:
        key = (view.hole, view.board)
        if key not in self._bucket:
            if len(self._bucket) > 5000:
                self._bucket.clear()
            self._bucket[key] = self.buckets.bucket(view.hole, view.board)
        return self._bucket[key]

    def key(self, view: View, node: Node) -> str:
        hand = hand_class(*view.hole) if view.street == 0 else f"b{self.bucket(view)}"
        return f"{hand}:{node.history}"

    def probs(self, view: View, node: Node) -> dict | None:
        return self.strategy.get(self.key(view, node))
