"""The notebook: what a player at the table has seen the others do, one page per player.

It is kept outside the network and only ever reads the public actions of finished hands (a View's history): no
hole cards, nothing a person at the table could not have written down. A page counts; `rates()` turns the counts
into the five numbers that describe a player:

    hands      how many hands the page has seen (how far the other four can be trusted)
    vpip       share of hands in which the player put chips in by choice before the flop (loose or tight)
    pfr        share of hands in which the player raised before the flop (aggressive or soft)
    folds      share of the bets and raises faced after the flop that the player folded to
    big        share of the player's own bets and raises that were larger than the pot

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass

PREFLOP = 0
PROFILE = 10          # what profile() adds to a state: two pages of five numbers


@dataclass
class Page:
    hands: int = 0
    entered: int = 0      # hands with a call or raise before the flop
    opened: int = 0       # hands with a raise before the flop
    faced: int = 0        # bets and raises faced after the flop
    folded: int = 0       # ... that were answered with a fold
    raises: int = 0       # bets and raises made, any street
    large: int = 0        # ... that added more than the pot

    def rates(self) -> dict:
        def share(part: int, whole: int) -> float:
            return part / whole if whole else 0.0
        return {"hands": self.hands, "vpip": share(self.entered, self.hands), "pfr": share(self.opened, self.hands),
                "folds": share(self.folded, self.faced), "big": share(self.large, self.raises)}


class Notes:
    """pages[player] for everyone at the table; see() adds one finished hand."""

    def __init__(self, players: int):
        self.pages = [Page() for _ in range(players)]

    def see(self, history, button: int, sb: int, bb: int) -> None:
        """history: a View's public actions of the whole hand, (street, seat, kind, that seat's bet on the street after it)."""
        n = len(self.pages)
        small, blind = (button, (button + 1) % n) if n == 2 else ((button + 1) % n, (button + 2) % n)
        bets, pot, street = {small: sb, blind: bb}, 0, PREFLOP     # bets: this street's; pot: the streets before
        entered, opened = set(), set()
        for at, seat, kind, to in history:
            if at != street:
                pot, bets, street = pot + sum(bets.values()), {}, at
            page, highest = self.pages[seat], max(bets.values(), default=0)
            owes = highest - bets.get(seat, 0)
            if at > PREFLOP and owes > 0:
                page.faced += 1
                page.folded += kind == "fold"
            if kind == "raise":
                page.raises += 1
                page.large += to - highest > pot + sum(bets.values()) + owes      # call first, then add more than the pot
            if at == PREFLOP and kind in ("call", "raise"):
                entered.add(seat)
                if kind == "raise":
                    opened.add(seat)
            if kind in ("call", "raise"):
                bets[seat] = to
        for seat, page in enumerate(self.pages):
            page.hands += 1
            page.entered += seat in entered
            page.opened += seat in opened


def _row(pages: list[Page]) -> list[float]:
    """Several pages as one row of five numbers: the four rates averaged, and how far to trust them (0 = nothing
    seen yet, 0.5 after 20 hands, toward 1 with more)."""
    if not pages:
        return [0.0] * 5
    rates = [page.rates() for page in pages]
    hands = sum(r["hands"] for r in rates) / len(rates)
    return [sum(r[key] for r in rates) / len(rates) for key in ("vpip", "pfr", "folds", "big")] + [hands / (hands + 20)]


def profile(notes: Notes, view) -> list[float]:
    """What the notebook says about the players the learner is up against right now, as PROFILE numbers: the page of
    the player whose bet or raise it faces (zeros when nobody has bet in this hand), then the average page of the
    other players still in the hand."""
    me = view.seat
    raisers = [seat for _, seat, kind, _ in view.history if kind == "raise" and seat != me and view.in_hand[seat]]
    bettor = raisers[-1] if raisers else None
    others = [seat for seat in range(len(view.in_hand)) if view.in_hand[seat] and seat not in (me, bettor)]
    return _row([notes.pages[bettor]] if bettor is not None else []) + _row([notes.pages[seat] for seat in others])
