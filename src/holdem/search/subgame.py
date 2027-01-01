"""Phase 7, step 1: subgame solving on a small game. Take a finished strategy (the "blueprint"), cut out one part
of the game, solve that part again on its own, and put the answer back.

Every AI so far plays a strategy it worked out in advance for the whole game. The whole game is big, so that
strategy is rough everywhere. Search is the other idea: when play reaches a spot, forget the rest of the game and
spend all the effort on what can still happen from here. This file is the smallest version of it.

    Whole game (Leduc)                         One subgame
    deal -> round 1 -> board -> round 2        board is Q, round 1 went "bet, call": what now?

What the subgame needs to know from the blueprint is who can be here at all: how likely each hole card is for
each player, given how the blueprint plays round 1 (their "ranges"). Those ranges become a chance node at the
top of the subgame, and below it the subgame is the real game, unchanged. So the unchanged CFR of toy/cfr.py
solves it, and because infosets keep their names the answer drops straight into the blueprint's table.

That version (resolve) is called unsafe: it trusts the ranges. If the blueprint's round 1 is wrong, an opponent who
plays round 1 differently arrives with other hands than assumed, and nothing guarantees the new strategy holds up.
That is why the result is measured on the whole game with exploitability (toy/exploit.py), which is exact here.

Step 2, the safe version (resolve_safe), stops trusting the opponent's range. My new strategy is worked out in a
slightly different game (Gadget): before anything else the opponent, knowing their own card, may either play the
subgame against my new strategy or walk away with a fixed amount: what that card already earned them against the
blueprint when they played their best here. They walk away whenever playing on pays less, which makes walking away
free for them and pointless for me to allow. So the only way for my new strategy to do well is to hold every card
of theirs down to at most what the blueprint conceded, however they got here. Each player's half of the subgame is
solved this way in turn, with the other as "the opponent".

    uv run search                 # Leduc: blueprints of several training lengths, round 2 solved again both ways
    uv run search --deck 6        # the same on a bigger deck
"""

from __future__ import annotations

import argparse
import sys
import time

from ..toy.base import CHANCE, Strategy, expected_value, infosets
from ..toy.cfr import CFR
from ..toy.exploit import best_response, exploitability
from ..toy.leduc import DECKS, Leduc

TOP = ("top of the subgame",)   # the subgame's own first state: "who is here, with which cards"
CHOOSE = "play on, or take what the blueprint gave?"   # marks the opponent's extra decision in the safe version
TAKEN = "took what the blueprint gave"                 # marks the ending after "take"


def roots(game, strategy: Strategy, starts, public) -> dict:
    """Where the subgames begin, and how likely each beginning is when both players follow strategy.

    starts(s) says "a subgame begins at state s"; public(s) is what both players can see there. States with the
    same public part are one subgame: the players cannot tell them apart by anything but their own cards.
    Returns {public part: [(state, (deal, first, second)), ...]}: the probability of getting to that state, kept
    as its three factors: the cards dealt, the first player's own actions, the second player's own actions.
    """
    found: dict = {}

    def walk(s, parts: tuple) -> None:
        if game.is_over(s):
            return
        if starts(s):
            found.setdefault(public(s), []).append((s, parts))
            return
        p = game.player(s)
        if p == CHANCE:
            for a, pr in game.chance(s):
                walk(game.next(s, a), (parts[0] * pr, parts[1], parts[2]))
            return
        probs = strategy[game.infoset(s)]
        for a in game.actions(s):
            step = list(parts)
            step[p + 1] *= probs[a]
            walk(game.next(s, a), tuple(step))

    walk(game.root(), (1.0, 1.0, 1.0))
    return found


def weigh(begins: list, without: int | None = None) -> list:
    """[(state, probability)]: how often each beginning comes up. without=p leaves out player p's own actions,
    i.e. "how often would we be here if p had played to get here every time"."""
    return [(s, deal * (1.0 if without == 0 else first) * (1.0 if without == 1 else second))
            for s, (deal, first, second) in begins]


class Subgame:
    """One part of a game as a game of its own (the interface of toy/base.py), so any solver can run on it.

    Its first state is a chance node that "deals" one of the real states the subgame can begin in, as often as
    the blueprint gets there. From then on every question is passed to the real game.
    """

    def __init__(self, game, begins: list):
        self.game = game
        total = sum(p for _, p in begins)
        self._begins = [(s, p / total) for s, p in begins if p > 0]

    def root(self):
        return TOP

    def is_over(self, s) -> bool:
        return s is not TOP and self.game.is_over(s)

    def player(self, s) -> int:
        return CHANCE if s is TOP else self.game.player(s)

    def chance(self, s):
        return self._begins if s is TOP else self.game.chance(s)

    def actions(self, s):
        return self.game.actions(s)

    def next(self, s, a):
        return a if s is TOP else self.game.next(s, a)   # at the top, the "deal" is the real state itself

    def payoff(self, s):
        return self.game.payoff(s)

    def infoset(self, s) -> str:
        return self.game.infoset(s)


def resolve(game, blueprint: Strategy, starts, public, iterations: int = 1000) -> Strategy:
    """Solve every subgame again and return the blueprint with those parts replaced.

    A subgame the blueprint never reaches has no ranges to solve with; its part of the blueprint is kept.
    """
    out = dict(blueprint)
    for begins in roots(game, blueprint, starts, public).values():
        weights = weigh(begins)
        if sum(p for _, p in weights) <= 0:
            continue
        solver = CFR(Subgame(game, weights))
        solver.run(iterations)
        out.update(solver.average())
    return out


# ---- The safe version ----

def conceded(game, blueprint: Strategy, weights: list, opponent: int, sees) -> dict:
    """What the blueprint already gives the opponent in this subgame, for each thing they can be holding:
    {what the opponent sees: their average win from here when they play their best against the blueprint}.

    weights leave the opponent's own actions out: we do not assume how they got here.
    """
    sub = Subgame(game, weights)
    _, plan = best_response(sub, blueprint, opponent)
    both = {**blueprint, **plan}
    total: dict = {}
    won: dict = {}
    for s, w in weights:
        if w > 0:
            hand = sees(s, opponent)
            total[hand] = total.get(hand, 0.0) + w
            won[hand] = won.get(hand, 0.0) + w * expected_value(game, both, s)[opponent]
    return {hand: won[hand] / total[hand] for hand in total}


class Gadget(Subgame):
    """The subgame with one decision added at the top: the opponent, seeing their own cards, plays on or takes
    a fixed amount (values, from conceded) and the hand ends there."""

    def __init__(self, game, weights: list, opponent: int, values: dict, sees):
        super().__init__(game, weights)
        self.opponent, self.values, self.sees = opponent, values, sees

    @staticmethod
    def _extra(s):
        return type(s) is tuple and len(s) == 2 and (s[0] is CHOOSE or s[0] is TAKEN)

    def is_over(self, s) -> bool:
        if self._extra(s):
            return s[0] is TAKEN
        return super().is_over(s)

    def player(self, s) -> int:
        return self.opponent if self._extra(s) else super().player(s)

    def actions(self, s):
        return ("play", "take") if self._extra(s) else super().actions(s)

    def next(self, s, a):
        if s is TOP:
            return (CHOOSE, a)
        if self._extra(s):
            return s[1] if a == "play" else (TAKEN, s[1])
        return super().next(s, a)

    def payoff(self, s):
        if self._extra(s):
            v = self.values[self.sees(s[1], self.opponent)]
            return (-v, v) if self.opponent == 1 else (v, -v)
        return super().payoff(s)

    def infoset(self, s) -> str:
        if self._extra(s):
            return f"{CHOOSE} {self.sees(s[1], self.opponent)}"
        return super().infoset(s)


def resolve_safe(game, blueprint: Strategy, starts, public, sees, iterations: int = 1000) -> Strategy:
    """Solve every subgame again, one player's half at a time, each against an opponent who may take what the
    blueprint conceded. sees(s, player) is what that player alone knows at a beginning state (their hole cards)."""
    out = dict(blueprint)
    for begins in roots(game, blueprint, starts, public).values():
        for me in (0, 1):
            weights = weigh(begins, without=1 - me)     # my range from the blueprint; nothing assumed about theirs
            if sum(p for _, p in weights) <= 0:
                continue
            values = conceded(game, blueprint, weights, 1 - me, sees)
            gadget = Gadget(game, weights, 1 - me, values, sees)
            solver = CFR(gadget)
            solver.run(iterations)
            mine = {key for key, (p, _) in infosets(gadget).items() if p == me}
            out.update({key: probs for key, probs in solver.average().items() if key in mine})
    return out


# ---- Leduc: the subgames are "the board card has just been turned" ----

def second_round(s) -> bool:
    """A Leduc subgame begins when the board card is on the table and nobody has acted in round 2."""
    return s[1] >= 0 and s[2].endswith("/")


def board_and_bets(s) -> tuple:
    """What both Leduc players see: the board card and the actions. Not the hole cards."""
    return s[1], s[2]


def hole_card(s, player: int):
    """What one Leduc player alone knows: their hole card."""
    return s[0][player]


def measure(game, lengths=(10, 30, 100, 300, 1000, 3000), iterations: int = 1000, say=print) -> list[dict]:
    """Blueprints of growing training length: exploitability of each, and of the same blueprint with round 2 solved again both ways."""
    solver = CFR(game)
    rows = []
    say(f"{game.title}: the blueprint is plain CFR on the whole game; each round-2 subgame is then solved again "
        f"with {iterations:,} iterations.")
    say("Exploitability (what a perfect opponent wins per hand; 0 is unbeatable):\n")
    say(f"  {'Blueprint trained':>18}  {'Blueprint':>10}  {'Solved again, unsafe':>22}  {'Solved again, safe':>22}  {'Subgames':>9}")
    for n in lengths:
        solver.run(n - solver.iterations)
        blueprint = solver.average()
        before = exploitability(game, blueprint)
        count = len(roots(game, blueprint, second_round, board_and_bets))
        start = time.perf_counter()
        after = exploitability(game, resolve(game, blueprint, second_round, board_and_bets, iterations))
        middle = time.perf_counter()
        safe = exploitability(game, resolve_safe(game, blueprint, second_round, board_and_bets, hole_card, iterations))
        rows.append({"iterations": n, "before": before, "after": after, "safe": safe, "subgames": count,
                     "seconds": middle - start, "seconds_safe": time.perf_counter() - middle})
        change = lambda v: f"{v:.4f} ({100 * (v - before) / before:+.0f}%)"
        say(f"  {n:>7,} iterations  {before:>10.4f}  {change(after):>22}  {change(safe):>22}  {count:>9}")
    say(f"\nTime to solve all subgames once: unsafe {rows[-1]['seconds']:.1f} s, safe {rows[-1]['seconds_safe']:.1f} s.")
    return rows


def main(argv=None, out=None) -> None:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="search", description="Subgame solving on Leduc: solve round 2 again on top of a blueprint")
    parser.add_argument("--deck", type=int, choices=sorted(DECKS), default=3, help="number of ranks in the deck (default 3)")
    parser.add_argument("--iterations", type=int, default=1000, help="CFR iterations spent on each subgame (default 1000)")
    args = parser.parse_args(argv)
    measure(Leduc(DECKS[args.deck]), iterations=args.iterations, say=lambda text="": print(text, file=out))


if __name__ == "__main__":
    main()
