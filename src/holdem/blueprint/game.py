"""A scaled-down heads-up no-limit hold'em: real cards, a real hand evaluator, betting limited to the sizes in betting.py.

Written against the same interface as toy/base.py, so sampled CFR runs on it unchanged. Two differences from
the toy games:

- There are too many possible deals to list, so there is only draw() (sample one), no full chance() list.
  This means anything that walks the whole tree (plain CFR, exploitability) cannot be used here, only sampling.
- All 9 cards (2 each + 5 board cards) are dealt up front and kept in the state; board cards are only
  "turned over" as play reaches each street. So nothing is dealt mid-hand, and an infoset (decision point)
  only holds the cards visible at that moment.

State = (9 cards, node of the betting tree). Wins and losses are in big blinds.

This step (Phase 3, step 3) only abstracts the betting. Cards are not abstracted yet: an infoset spells out
every single card, so the number of infosets is astronomical and training gets nowhere. Step 4 uses the
cards= parameter to merge similar cards into one class.

    uv run tree                    # how big each betting scheme is
    uv run tree --hand             # walk one random hand with the default scheme, with the chips at each step
    uv run tree --speed            # sampled CFR on each scheme: states per iteration, iterations per second
"""

from __future__ import annotations

import random

from .betting import ACTION_NAMES, SIZES, STREET_NAMES, Rules, Tree, moves, start
from ..cards import code, evaluate, pretty
from ..preflop import hand_class
from ..toy.base import CHANCE

SHOWN = (0, 3, 4, 5)  # how many board cards are face up on each street
_DECK = list(range(52))


def exact_cards(hole: tuple[int, int], board: tuple[int, ...]) -> str:
    """No abstraction at all: write every visible card into the infoset. Preflop uses the 169 classes (no loss)."""
    if not board:
        return hand_class(*hole)
    mine = "".join(code(c) for c in sorted(hole, reverse=True))
    flop = "".join(code(c) for c in sorted(board[:3], reverse=True))
    return mine + "|" + flop + "".join(code(c) for c in board[3:])


class HeadsUp:
    name = "hunl"
    action_names = ACTION_NAMES

    def __init__(self, rules: Rules = Rules(), cards=exact_cards):
        self.rules = rules
        self.tree = Tree(rules)
        self._judged, self._winner = None, 0
        self.cards = cards  # (hole cards, visible board) -> string written into the infoset; step 4 swaps in buckets here
        self.title = f"Heads-up no-limit hold'em ({rules.stack // rules.bb} bb, betting scheme: {describe_rules(rules)})"

    def root(self):
        return (None, self.tree.root)

    def is_over(self, s) -> bool:
        return s[1].over != 0

    def player(self, s) -> int:
        return CHANCE if s[0] is None else s[1].player

    def chance(self, s):
        raise TypeError("Too many possible deals to list; this game can only be sampled (draw)")

    def draw(self, s, rng: random.Random):
        """Deal: 2 cards to the small blind, 2 to the big blind, 5 board cards, all at once."""
        return tuple(rng.sample(_DECK, 9))

    def actions(self, s) -> tuple[str, ...]:
        return self.tree.expand(s[1]).actions

    def next(self, s, a):
        if s[0] is None:
            return (a, s[1])
        return (s[0], self.tree.expand(s[1]).children[a])

    def payoff(self, s) -> tuple[float, float]:
        deal, node = s
        bb = self.rules.bb
        if node.over == 1:  # someone folded: they lose what they already put in
            lost = node.put[node.folder] / bb
            return (-lost, lost) if node.folder == 0 else (lost, -lost)
        if deal is not self._judged:  # one deal reaches many showdown endings: comparing hands once is enough
            board = list(deal[4:9])
            mine, theirs = evaluate(list(deal[0:2]) + board), evaluate(list(deal[2:4]) + board)
            self._judged, self._winner = deal, (mine > theirs) - (mine < theirs)
        won = self._winner * node.put[0] / bb  # at showdown both have put in the same amount
        return (won, -won)

    def infoset(self, s) -> str:
        """What the player to act can see: own hole cards, the board cards turned over so far, all actions."""
        deal, node = s
        p = node.player
        return self.cards(deal[2 * p:2 * p + 2], deal[4:4 + SHOWN[node.street]]) + ":" + node.history

    # ---- for people to read ----

    def hand(self, s, player: int) -> str:
        return " ".join(pretty(c) for c in s[0][2 * player:2 * player + 2])

    def board(self, s) -> str:
        return " ".join(pretty(c) for c in s[0][4:4 + SHOWN[s[1].street]])


def describe_rules(rules: Rules) -> str:
    names = [ACTION_NAMES[n] for n in rules.sizes] + ["all-in"]
    raises = "raise" if rules.cap == 1 else "raises"
    return ", ".join(names) + (f"; at most {rules.cap} {raises} per street" if rules.sizes else "")


# Without card abstraction, how many different card views one player can have per street: own 2 cards × board
# Preflop 169 classes; flop 1326 × C(50,3); turn × 47 more; river × 46 more (board order counts as different)
CARD_STATES = (169, 1326 * 19600, 1326 * 19600 * 47, 1326 * 19600 * 47 * 46)

MENU = [  # betting schemes to compare: (sizes, max raises per street)
    ("", 0), ("p", 1), ("p", 3), ("hp", 1), ("hp", 2), ("hp", 3), ("thp", 3), ("thqpd", 3),
]


_DEMO_WEIGHT = {"f": 1, "a": 0.5}


def _big(n: float) -> str:
    """Write big numbers like '37.0 thousand' or '210.0 million'."""
    for unit, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if n >= unit:
            return f"{n / unit:.1f} {name}"
    return f"{n:.0f}"


def show_menu(say) -> None:
    say("The finer the betting scheme, the bigger the betting tree. Each cell is the number of betting states "
        "that need a decision (cards not counted):")
    say()
    say(f"  {'Scheme':<10}{'Preflop':>8}{'Flop':>11}{'Turn':>12}{'River':>13}{'Total':>14}   Allowed bets")
    for sizes, cap in MENU:
        rules = Rules(sizes=sizes, cap=cap)
        c = Tree(rules).count()
        tag = f"{sizes or '-'}/{cap}"
        d = c["decisions"]
        say(f"  {tag:<10}{d[0]:>8,}{d[1]:>11,}{d[2]:>12,}{d[3]:>13,}{sum(d):>14,}   {describe_rules(rules)}")
    say()
    rules = Rules()
    d = Tree(rules).count()["decisions"]
    exact = sum(n * k for n, k in zip(d, CARD_STATES))
    say(f"The default scheme is {rules.sizes}/{rules.cap}. Compare the real engine: a raise can be any whole number, "
        f"so the small blind's first preflop action alone has 199 options (fold, call, raise to 4-200); "
        f"here there are only {len(moves(rules, start(rules)))}.")
    say()
    say("The betting tree is only half of it. Each betting state is also multiplied by which cards are "
        "in hand and on the board:")
    say(f"  No card abstraction: {_big(d[0] * 169)} (preflop) + {_big(exact - d[0] * 169)} infosets after the flop, "
        f"too many to train.")
    for buckets in (50, 200, 1000):
        total = d[0] * 169 + sum(d[1:]) * buckets
        say(f"  Cards merged into {buckets:>4} buckets per street after the flop: {_big(total)} infosets.")
    say("How to merge the cards is step 4.")


def walk_hand(rules: Rules, rng: random.Random, say) -> None:
    """Walk one random hand: at each step who is to act, what they can do, what they chose, the pot size."""
    game = HeadsUp(rules)
    s = game.next(game.root(), game.draw(game.root(), rng))
    seats = ("Small blind", "Big blind")
    say(f"{game.title}")
    say(f"Small blind holds {game.hand(s, 0)}, big blind holds {game.hand(s, 1)}. "
        f"Chip units: big blind = {rules.bb}, {rules.stack} each.")
    street = -1
    while not game.is_over(s):
        node = s[1]
        if node.street != street:
            street = node.street
            say()
            say(f"── {STREET_NAMES[street]} ── pot {sum(node.put)}" + (f", board {game.board(s)}" if street else ""))
        acts = game.actions(s)
        # for the demo: fewer folds and all-ins, so the hand goes further
        a = rng.choices(acts, weights=[_DEMO_WEIGHT.get(x, 3) for x in acts])[0]
        menu = "  ".join(f"{x} {ACTION_NAMES[x]}" + (f" to {node.amounts[x]}" if x in SIZES or x == "a" else "") for x in acts)
        say(f"  {seats[node.player]} can choose: {menu}")
        say(f"      chose {a} ({ACTION_NAMES[a]}), infoset key {game.infoset(s)}")
        s = game.next(s, a)
    node = s[1]
    won = game.payoff(s)
    say()
    if node.over == 1:
        say(f"{seats[node.folder]} folds.")
    else:
        full = " ".join(pretty(c) for c in s[0][4:])
        say(f"Showdown, board {full}.")
    say(f"Result: small blind {won[0]:+g} bb, big blind {won[1]:+g} bb. Action string: {node.history}")


def speed(say, seconds: float = 3.0) -> None:
    """Run sampled CFR on each scheme for a few seconds: states visited per iteration, iterations per second."""
    import time

    from ..toy.mccfr import MCCFR

    say("Sampled CFR, a few seconds on each betting scheme (cards not abstracted yet, speed only):")
    say()
    say(f"  {'Scheme':<10}{'States/iter':>14}{'Iters/sec':>14}{'States/sec':>16}")
    for sizes, cap in MENU:
        solver = MCCFR(HeadsUp(Rules(sizes=sizes, cap=cap)), seed=1)
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            solver.run(20)
        spent = time.perf_counter() - started
        tag = f"{sizes or '-'}/{cap}"
        say(f"  {tag:<10}{solver.nodes / solver.iterations:>14,.0f}{solver.iterations / spent:>14,.0f}{solver.nodes / spent:>16,.0f}")
    say()
    say("States visited per iteration depend only on the betting scheme, not on the card abstraction: "
        "every one of your own betting choices has to be tried.")


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="tree", description="Betting tree of the scaled-down heads-up hold'em")
    parser.add_argument("--sizes", default="hp", help="allowed bet sizes: t third pot, h half pot, "
                                                       "q three-quarter pot, p pot, d double pot (default hp)")
    parser.add_argument("--cap", type=int, default=3, help="max sized bets / raises per street (default 3)")
    parser.add_argument("--hand", action="store_true", help="walk one random hand with this scheme")
    parser.add_argument("--speed", action="store_true", help="measure the speed of sampled CFR on each scheme")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    if args.hand:
        walk_hand(rules, random.Random(args.seed), say)
    elif args.speed:
        speed(say)
    else:
        show_menu(say)


if __name__ == "__main__":
    main()
