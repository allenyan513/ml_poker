"""Leduc poker: one size up from Kuhn, and already shaped like hold'em - two betting rounds, one board card, raises.

Rules:
- 6 cards: two each of J, Q, K. Each player gets 1 hole card and puts in an ante of 1.
- First betting round, every bet is 2; then 1 board card is turned over; second betting round, every bet is 4.
- At most one bet plus one raise per round; the first player acts first in both rounds.
- Showdown: a hole card that pairs the board wins; with no pair the higher hole card wins; equal hole cards split.

The biggest difference from Kuhn: hand strength changes. J starts as the lowest card, but if the board
comes J it becomes the best.

Suits do not matter here, so the state records ranks only: deal probabilities assume "two cards of each rank".
Counted by rank there are 288 infosets; counting the 6 cards as all different gives the 936 usually quoted in papers.

Leduc(cards="9TJQKA") swaps in more ranks (still two cards of each); same rules, bigger tree:
3 ranks give 1936 states, 6 give 16291, 13 give 166336. Used to compare algorithms on big trees.

State = (the two hole cards, board card, action string). Actions: x check, b bet, r raise, c call, f fold;
the two rounds are separated by /, e.g. "bc/xb" = round 1 bet, call; round 2 check, bet.
"""

from __future__ import annotations

from .base import CHANCE, Strategy, infosets

CARDS = "JQK"
DECKS = {3: "JQK", 6: "9TJQKA", 13: "23456789TJQKA"}  # number of ranks -> which cards to use
ACTION_NAMES = {"x": "check", "b": "bet", "r": "raise", "c": "call", "f": "fold"}
BET = (2, 4)  # bet size in round 1 and round 2


def _round_done(h: str) -> bool:
    return h == "xx" or h.endswith("c")


class Leduc:
    name = "leduc"
    title = "Leduc poker"
    action_names = ACTION_NAMES
    value_note = "at the optimum the first player loses about 0.0856 per hand on average"
    default_iterations = 10_000  # iterations to run when --train gives no number
    default_iterations_mccfr = 500_000

    def __init__(self, cards: str = CARDS):
        self.cards = cards
        n = len(cards)
        # Deals of the two hole cards. With 3 ranks: same rank (2/6)×(1/5), different ranks (2/6)×(2/5)
        self._deals = [((a, b), (1 if a == b else 2) / (n * (2 * n - 1))) for a in range(n) for b in range(n)]
        if cards != CARDS:
            self.title = f"Leduc poker ({n} ranks)"
            self.value_note = "this deck has no known theoretical value to compare with"

    def root(self):
        return ((), -1, "")

    def is_over(self, s) -> bool:
        h = s[2]
        if h.endswith("f"):
            return True
        first, sep, second = h.partition("/")
        return bool(sep) and _round_done(second)

    def player(self, s) -> int:
        cards, board, h = s
        if not cards:
            return CHANCE
        first, sep, second = h.partition("/")
        if not sep:
            if _round_done(first):
                return CHANCE  # round 1 is done: time to turn the board card
            return len(first) % 2
        return len(second) % 2

    def chance(self, s):
        cards = s[0]
        if not cards:
            return self._deals
        # how many of each rank are left in the deck (4 cards left with 3 ranks)
        n = len(self.cards)
        left = [(r, 2 - (cards[0] == r) - (cards[1] == r)) for r in range(n)]
        return [(r, k / (2 * n - 2)) for r, k in left if k]

    def actions(self, s) -> tuple[str, ...]:
        cur = s[2].rpartition("/")[2]
        if cur.endswith("b"):
            return ("f", "c", "r")
        if cur.endswith("r"):
            return ("f", "c")  # only one raise per round
        return ("x", "b")

    def next(self, s, a):
        cards, board, h = s
        if not cards:
            return (a, -1, "")
        if board < 0 and _round_done(h):
            return (cards, a, h + "/")
        return (cards, board, h + a)

    def paid(self, s) -> list[int]:
        """How much each player has put into the pot so far."""
        put = [1, 1]
        for rnd, size in zip(s[2].split("/"), BET):
            for i, a in enumerate(rnd):
                p = i % 2
                if a == "b":
                    put[p] += size
                elif a == "r":
                    put[p] = put[1 - p] + size
                elif a == "c":
                    put[p] = put[1 - p]
        return put

    def payoff(self, s) -> tuple[float, float]:
        cards, board, h = s
        put = self.paid(s)
        if h.endswith("f"):
            folder = (len(h.rpartition("/")[2]) - 1) % 2
            lost = put[folder]
            return (-lost, lost) if folder == 0 else (lost, -lost)
        if cards[0] == cards[1]:
            return (0, 0)
        if cards[0] == board:
            winner = 0
        elif cards[1] == board:
            winner = 1
        else:
            winner = 0 if cards[0] > cards[1] else 1
        return (put[1], -put[1]) if winner == 0 else (-put[0], put[0])

    def infoset(self, s) -> str:
        """What the current player can see: their hole card, the board card (once turned), all actions. For example 'KQ:bc/x'."""
        cards, board, h = s
        seen = self.cards[cards[self.player(s)]] + (self.cards[board] if board >= 0 else "")
        return f"{seen}:{h}"

    # ---- for human readers ----

    def hand(self, s, player: int) -> str:
        return self.cards[s[0][player]]

    def public(self, s) -> str:
        return f"Board: {self.cards[s[1]]}" if s[1] >= 0 else ""

    def sort_key(self, key: str):
        seen, h = key.split(":")
        return (h.count("/"), len(h), h, [self.cards.index(c) for c in seen])

    def describe(self, key: str) -> str:
        seen, h = key.split(":")
        cur = h.rpartition("/")[2]
        who = "First player" if len(cur) % 2 == 0 else "Second player"
        text = f"{who} holds {seen[0]}" + (f", board {seen[1]}" if len(seen) > 1 else "")
        rounds = []
        for label, rnd in zip(("round 1", "round 2"), h.split("/")):
            moves = ", ".join(("first " if i % 2 == 0 else "second ") + ACTION_NAMES[a] + "s" for i, a in enumerate(rnd))
            rounds.append(f"{label} {moves}" if moves else f"{label} just started")
        return f"{text}: {'; '.join(rounds)}"

    def examples(self) -> dict[str, tuple[str, Strategy]]:
        """A few named strategies to try the yardstick on."""
        sets = infosets(self)

        def fixed(prefer: str) -> Strategy:
            # earlier actions in prefer come first: take the first one available at this infoset
            out = {}
            for key, (_, acts) in sets.items():
                pick = next(a for a in prefer if a in acts)
                out[key] = {a: 1.0 if a == pick else 0.0 for a in acts}
            return out

        return {
            "random": ("Random: every action equally likely", {k: {a: 1 / len(acts) for a in acts}
                                                               for k, (_, acts) in sets.items()}),
            "maniac": ("Maniac: raises if it can, else bets or calls", fixed("rbc")),
            "caller": ("Calling station: never bets, never folds", fixed("xc")),
        }
