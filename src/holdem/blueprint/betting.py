"""Betting abstraction: shrink no-limit betting to a few fixed sizes, giving a betting tree small enough to count.

In real no-limit, a bet can be any whole number from 2 to 200, and each number is a branch of the tree.
Here every bet has to be picked from a few sizes:

    f fold   x check   c call
    t third pot   h half pot   q three-quarter pot   p pot   d double pot      (Rules.sizes decides which are used)
    a all-in

"Half pot" means: first call what is owed, then add half of the pot at that moment. With no bet to face it is
simply a bet of half the pot. Each street allows at most cap sized bets / raises; all-in is not limited by this,
you can go all-in whenever the opponent still has chips.

This module only deals with betting, not cards: a betting state (Node) is fully decided by the action string
before it, e.g. "pc/xh" = preflop the small blind raises pot and the big blind calls; on the flop the big blind
checks and the small blind bets half pot. Chips are in the same unit as the Phase 1 engine (by default 200 each,
small blind 1, big blind 2, i.e. 100 bb), so every step here can be run as is in the real engine
(tests/test_betting.py checks the accounts hand by hand).

Heads-up positions: seat 0 is the small blind (and the button) and acts first preflop; after the flop seat 1
(the big blind) acts first.
"""

from __future__ import annotations

from dataclasses import dataclass

SIZES = {"t": 1 / 3, "h": 1 / 2, "q": 3 / 4, "p": 1.0, "d": 2.0}
ACTION_NAMES = {"f": "fold", "x": "check", "c": "call", "t": "third pot", "h": "half pot",
                "q": "three-quarter pot", "p": "pot", "d": "double pot", "a": "all-in"}
STREET_NAMES = ("Preflop", "Flop", "Turn", "River")


@dataclass(frozen=True)
class Rules:
    sizes: str = "hp"   # which sized bets are allowed, as letters: h half pot, p pot, ...
    cap: int = 3        # at most this many sized bets / raises per street
    stack: int = 200    # chips per player
    sb: int = 1
    bb: int = 2

    def __post_init__(self):
        unknown = set(self.sizes) - set(SIZES)
        if unknown:
            raise ValueError(f"Unknown bet size: {''.join(sorted(unknown))} (choose from {''.join(SIZES)})")


# The full state of a betting state, without cards:
# (street, seat 0 total put in, seat 1 total put in, seat 0 put in this street, seat 1 put in this street,
#  raises this street, minimum raise increment, actions so far this street, who is to act, how it ended, who folded)
# How it ended: 0 not over, 1 someone folded, 2 showdown
State = tuple


def start(rules: Rules) -> State:
    return (0, rules.sb, rules.bb, rules.sb, rules.bb, 0, rules.bb, 0, 0, 0, -1)


def moves(rules: Rules, st: State) -> list[tuple[str, int, State]]:
    """Every action available in this state: (letter, own total put in this street after it, new state)."""
    street, put0, put1, bet0, bet1, raises, min_raise, acted, p, over, _ = st
    put, bets = (put0, put1), (bet0, bet1)
    high = max(bets)
    owe = high - bets[p]
    left = rules.stack - put[p]             # chips I have left
    other_left = rules.stack - put[1 - p]   # chips the opponent has left
    out = []

    def after(to: int) -> tuple[int, int, int, int]:
        """Both players' totals and this-street amounts once my amount this street becomes to."""
        paid = to - bets[p]
        if p == 0:
            return put0 + paid, put1, to, bet1
        return put0, put1 + paid, bet0, to

    def closed(n0: int, n1: int) -> State:
        """Betting on this street is done: showdown if someone is all-in or it is the river, else next street, big blind first."""
        if n0 >= rules.stack or n1 >= rules.stack or street == 3:
            return (street, n0, n1, 0, 0, 0, rules.bb, 0, -1, 2, -1)
        return (street + 1, n0, n1, 0, 0, 0, rules.bb, 0, 1, 0, -1)

    if owe > 0:
        out.append(("f", bets[p], (street, put0, put1, bet0, bet1, raises, min_raise, acted + 1, -1, 1, p)))
        n0, n1, b0, b1 = after(bets[p] + min(owe, left))
        if acted == 0:  # preflop the small blind just completes the big blind: the big blind still gets to act
            out.append(("c", high, (street, n0, n1, b0, b1, raises, min_raise, 1, 1 - p, 0, -1)))
        else:
            out.append(("c", high, closed(n0, n1)))
    else:
        if acted == 0:  # first check, the opponent is next
            out.append(("x", bets[p], (street, put0, put1, bet0, bet1, raises, min_raise, 1, 1 - p, 0, -1)))
        else:           # both checked (or the big blind checked preflop), the street ends
            out.append(("x", bets[p], closed(put0, put1)))

    if left > owe and other_left > 0:  # can still raise: chips left after calling, and the opponent is not all-in
        top = bets[p] + left           # total put in this street when all-in
        seen = set()
        if raises < rules.cap:
            pot = put0 + put1 + owe    # the pot after calling first
            for name in rules.sizes:
                to = high + max(round(SIZES[name] * pot), min_raise)
                if to >= top or to in seen:  # as big as all-in, or same as another size: do not list twice
                    continue
                seen.add(to)
                n0, n1, b0, b1 = after(to)
                out.append((name, to, (street, n0, n1, b0, b1, raises + 1, max(min_raise, to - high),
                                       acted + 1, 1 - p, 0, -1)))
        n0, n1, b0, b1 = after(top)
        out.append(("a", top, (street, n0, n1, b0, b1, raises + 1, max(min_raise, top - high),
                               acted + 1, 1 - p, 0, -1)))
    return out


class Node:
    """A node of the betting tree. children are expanded the first time they are needed."""
    __slots__ = ("history", "state", "street", "player", "over", "folder", "put", "actions", "children", "amounts")

    def __init__(self, history: str, state: State):
        self.history = history
        self.state = state
        self.street = state[0]
        self.player = state[8]   # who is to act; -1 when over
        self.over = state[9]     # 0 not over, 1 someone folded, 2 showdown
        self.folder = state[10]
        self.put = (state[1], state[2])
        self.actions: tuple[str, ...] | None = None
        self.children: dict[str, Node] = {}
        self.amounts: dict[str, int] = {}  # for each action, own total put in this street after it

    def __repr__(self) -> str:
        return f"Node({self.history!r})"


class Tree:
    def __init__(self, rules: Rules = Rules()):
        self.rules = rules
        self.root = Node("", start(rules))

    def expand(self, node: Node) -> Node:
        if node.actions is None:
            acts = []
            for name, to, st in moves(self.rules, node.state):
                moved = st[9] == 0 and st[0] != node.street  # moved to the next street: add a / to the action string
                node.children[name] = Node(node.history + name + ("/" if moved else ""), st)
                node.amounts[name] = to
                acts.append(name)
            node.actions = tuple(acts)
        return node

    def at(self, history: str) -> Node:
        """Walk to the node at this action string."""
        node = self.root
        for a in history.replace("/", ""):
            node = self.expand(node).children[a]
        return node

    def count(self) -> dict:
        """Count the whole betting tree: how many decision nodes each street has, and how many endings.

        Two states with the same chip state have the same subtree below them, so results are remembered
        per state and there is no need to really walk every path.
        """
        rules = self.rules
        memo: dict[State, tuple] = {}

        def walk(st: State) -> tuple:
            if st in memo:
                return memo[st]
            if st[9]:
                result = (0, 0, 0, 0, 1 if st[9] == 1 else 0, 1 if st[9] == 2 else 0)
            else:
                total = [0] * 6
                total[st[0]] = 1
                for _, _, nxt in moves(rules, st):
                    for i, v in enumerate(walk(nxt)):
                        total[i] += v
                result = tuple(total)
            memo[st] = result
            return result

        import sys
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 10_000))
        try:
            counts = walk(self.root.state)
        finally:
            sys.setrecursionlimit(limit)
        return {"decisions": counts[:4], "folds": counts[4], "showdowns": counts[5],
                "total": sum(counts)}
