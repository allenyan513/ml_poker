"""Kuhn poker: the smallest poker that still needs bluffing.

Rules:
- 3 cards J < Q < K, one dealt to each of two players, the third is not used.
- Each player first puts in 1 chip (the ante), so the pot is 2.
- One betting round only, and every bet is 1 chip:
    first player: check or bet
    after the first player checks, second player: check (showdown) or bet
    facing a bet: fold (the opponent takes the pot) or call (showdown)
- At showdown the higher card wins: 1 if nobody bet, 2 if a bet was called; a player who folds loses 1.

State = (the two players' cards, action string). Actions are one letter: x check, b bet, c call, f fold.
For example ((2, 0), "xb") means the first player holds K, the second holds J, the first player
checked, the second bet, and it is now the first player's turn.
"""

from __future__ import annotations

from itertools import permutations

from .base import CHANCE, Strategy

CARDS = "JQK"
ACTION_NAMES = {"x": "check", "b": "bet", "c": "call", "f": "fold"}
_OVER = ("xx", "bf", "bc", "xbf", "xbc")
_DEALS = [(d, 1 / 6) for d in permutations(range(3), 2)]


class Kuhn:
    name = "kuhn"
    title = "Kuhn poker"
    action_names = ACTION_NAMES
    value_note = "at the optimum the first player loses 1/18 ≈ 0.0556 per hand on average"
    default_iterations = 100_000  # iterations to run when --train gives no number
    default_iterations_mccfr = 100_000

    def root(self):
        return ((), "")

    def is_over(self, s) -> bool:
        return s[1] in _OVER

    def player(self, s) -> int:
        if not s[0]:
            return CHANCE
        return len(s[1]) % 2  # players alternate: actions 0 and 2 are the first player's

    def chance(self, s):
        return _DEALS  # 6 deals, 1/6 each

    def actions(self, s) -> tuple[str, ...]:
        return ("f", "c") if s[1].endswith("b") else ("x", "b")

    def next(self, s, a):
        if not s[0]:
            return (a, "")
        return (s[0], s[1] + a)

    def payoff(self, s) -> tuple[float, float]:
        cards, h = s
        if h.endswith("f"):
            winner = len(h) % 2  # the last player to act folded; the other one wins
            amount = 1
        else:
            winner = 0 if cards[0] > cards[1] else 1
            amount = 2 if "b" in h else 1
        return (amount, -amount) if winner == 0 else (-amount, amount)

    def infoset(self, s) -> str:
        """What the current player can see: their own card + the actions so far. For example 'K:xb'."""
        return f"{CARDS[s[0][self.player(s)]]}:{s[1]}"

    # ---- for human readers ----

    def hand(self, s, player: int) -> str:
        return CARDS[s[0][player]]

    def history(self, s) -> list[tuple[int, str]]:
        return [(i % 2, a) for i, a in enumerate(s[1])]

    def sort_key(self, key: str):
        card, h = key.split(":")
        return (len(h), h, CARDS.index(card))

    def describe(self, key: str) -> str:
        """Infoset -> one sentence, e.g. 'First player holds K: checked, then second player bet'."""
        card, h = key.split(":")
        who = "First player" if len(h) % 2 == 0 else "Second player"
        story = {"": "cards just dealt", "x": "first player checked", "b": "first player bet",
                 "xb": "checked, then second player bet"}[h]
        return f"{who} holds {card}: {story}"

    def examples(self) -> dict[str, tuple[str, Strategy]]:
        """A few named strategies to try the yardstick on: {name: (description, strategy)}."""
        def fixed(rule) -> Strategy:
            # rule(card, facing a bet?) -> the action to take at this infoset
            out = {}
            for card in CARDS:
                for h in ("", "xb", "x", "b"):
                    acts = ("f", "c") if h.endswith("b") else ("x", "b")
                    pick = rule(card, h.endswith("b"))
                    out[f"{card}:{h}"] = {a: 1.0 if a == pick else 0.0 for a in acts}
            return out

        even = {f"{card}:{h}": dict.fromkeys(("f", "c") if h.endswith("b") else ("x", "b"), 0.5)
                for card in CARDS for h in ("", "xb", "x", "b")}
        return {
            "random": ("Random: every action half the time", even),
            "maniac": ("Maniac: always bets, always calls", fixed(lambda card, facing: "c" if facing else "b")),
            "honest": ("Honest: bets and calls only with K",
                       fixed(lambda card, facing: ("c" if card == "K" else "f") if facing
                             else ("b" if card == "K" else "x"))),
            "answer": ("Textbook solution", self.answer()),
        }

    def closest_answer(self, strategy: Strategy) -> Strategy:
        """The textbook solution closest to strategy: the first player has a family of solutions; pick by how often strategy bluffs with J."""
        return self.answer(min(max(strategy["J:"]["b"], 0.0), 1 / 3))

    def answer(self, alpha: float = 1 / 3) -> Strategy:
        """The textbook solution (Nash equilibrium), used to check our answers.

        The first player has a family of optimal strategies set by alpha (the probability of bluff-betting
        with J, 0 to 1/3); the second player has just one.
        Whatever alpha is, the first player loses 1/18 per hand on average.
        """
        if not 0 <= alpha <= 1 / 3:
            raise ValueError("alpha must be between 0 and 1/3")
        return {
            # first player, opening
            "J:": {"x": 1 - alpha, "b": alpha},          # lowest card: bluff now and then
            "Q:": {"x": 1.0, "b": 0.0},                  # middle card: never bet
            "K:": {"x": 1 - 3 * alpha, "b": 3 * alpha},  # highest card: bet 3 times as often as the bluff
            # first player checked and now faces a bet
            "J:xb": {"f": 1.0, "c": 0.0},
            "Q:xb": {"f": 2 / 3 - alpha, "c": alpha + 1 / 3},
            "K:xb": {"f": 0.0, "c": 1.0},
            # second player: the first player checked
            "J:x": {"x": 2 / 3, "b": 1 / 3},             # bluff 1/3 of the time
            "Q:x": {"x": 1.0, "b": 0.0},
            "K:x": {"x": 0.0, "b": 1.0},
            # second player: the first player bet
            "J:b": {"f": 1.0, "c": 0.0},
            "Q:b": {"f": 2 / 3, "c": 1 / 3},
            "K:b": {"f": 0.0, "c": 1.0},
        }
