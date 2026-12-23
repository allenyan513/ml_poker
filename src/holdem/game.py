"""Game engine for no-limit hold'em: dealing, betting rounds, side pots, settling.

Nothing here prints or reads input, or knows who is human and who is a bot. The outer loop is:

    while not game.hand_over:
        view = game.view(game.to_act)      # only what this seat can see
        game.apply(player.act(view))       # validate and advance

Rules: fixed blinds; minimum raise = the size of the last full raise; a short all-in does not reopen raising;
the uncalled part is returned; side pots are layered by contribution; the odd chip of a split goes to the first winner left of the button.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .cards import code, evaluate

PREFLOP, FLOP, TURN, RIVER = range(4)
STREETS = ("preflop", "flop", "turn", "river")


class IllegalAction(ValueError):
    """The action is not legal. message is a plain-English reason that can be shown to a person as is."""


@dataclass(frozen=True)
class Action:
    kind: str        # fold / check / call / raise
    amount: int = 0  # raise only: the total to bring my bet on this street up to (a bet counts as a raise too)


FOLD = Action("fold")
CHECK = Action("check")
CALL = Action("call")


def RAISE(to: int) -> Action:
    return Action("raise", to)


@dataclass(frozen=True)
class Legal:
    """What a player can do when it is their turn."""
    fold: bool
    check: bool
    call: int       # chips needed to call; 0 = nobody has bet, a check is enough
    raise_min: int  # lowest raise-to amount; 0 = no raise allowed right now
    raise_max: int  # highest raise-to amount (all-in)


@dataclass(frozen=True)
class View:
    """Everything one seat can see. Bots and hints only get this, never the Game.

    Note there are no other players' hole cards here, and no cards that have not been dealt yet.
    """
    seat: int
    hole: tuple[int, int]
    board: tuple[int, ...]
    street: int
    hand_no: int
    names: tuple[str, ...]
    button: int
    sb: int
    bb: int
    pot: int                  # total pot, including bets already made on this street
    stacks: tuple[int, ...]   # chips each player still has behind
    bets: tuple[int, ...]     # what each player has put in on this street
    in_hand: tuple[bool, ...]  # has not folded
    current_bet: int          # highest bet on this street
    legal: Legal | None       # None when it is not this seat's turn
    history: tuple[tuple[int, int, str, int], ...]  # public actions this hand: (street, seat, action, raised to)

    @property
    def opponents(self) -> int:
        return sum(self.in_hand) - 1


@dataclass(frozen=True)
class HandResult:
    showdown: bool
    pot_total: int
    pots: tuple[dict, ...]   # {"amount": 120, "eligible": [0, 1], "winners": {0: 120}}
    shown: dict              # cards shown at showdown: seat -> (hole cards, hand strength)
    deltas: tuple[int, ...]  # each player's net win or loss this hand


class Game:
    def __init__(self, names, stack: int = 200, sb: int = 1, bb: int = 2,
                 seed: int | None = None, button: int | None = None):
        if not 2 <= len(names) <= 9:
            raise ValueError("Need 2-9 players")
        self.names = list(names)
        self.n = len(names)
        self.sb, self.bb = sb, bb
        self.stacks = [stack] * self.n
        self.rng = random.Random(seed)
        first = self.rng.randrange(self.n) if button is None else button
        self.button = (first - 1) % self.n  # start_hand moves the button one seat on first
        self.hand_no = 0
        self.hand_over = True
        self.to_act: int | None = None
        self.result: HandResult | None = None
        self.events: list[dict] = []
        self.board: list[int] = []
        self.holes: list[list[int] | None] = [None] * self.n

    # ---- Starting a hand ----

    def can_start(self) -> bool:
        return sum(1 for s in self.stacks if s > 0) >= 2

    def start_hand(self, holes: dict | None = None, board: list[int] | None = None) -> None:
        """Deal a new hand. holes / board can fix some of the cards (for tests); the rest are random."""
        if not self.hand_over:
            raise RuntimeError("The previous hand is not finished yet")
        if not self.can_start():
            raise RuntimeError("At least two players need chips")
        n = self.n
        self.hand_no += 1
        self.in_hand = [s > 0 for s in self.stacks]
        self.button = self._next_live(self.button)
        self.start_stacks = list(self.stacks)
        self.bets = [0] * n
        self.total = [0] * n       # what each player has put in this hand in total, used to split side pots
        self.acted_at = [None] * n  # highest bet when each player last acted on this street; None = has not acted yet
        self.street = PREFLOP
        self.board = []
        self.events = []
        self.result = None
        self.hand_over = False

        holes = dict(holes or {})
        board = list(board or [])
        used = set(board)
        for h in holes.values():
            used.update(h)
        deck = [c for c in range(52) if c not in used]
        self.rng.shuffle(deck)
        self.holes = [None] * n
        for seat in range(n):
            if self.in_hand[seat]:
                self.holes[seat] = list(holes.get(seat) or (deck.pop(), deck.pop()))
        self._runout = board + [deck.pop() for _ in range(5 - len(board))]

        live = sum(self.in_hand)
        sb_seat = self.button if live == 2 else self._next_live(self.button)  # heads-up the button is the small blind
        bb_seat = self._next_live(sb_seat)
        self.sb_seat, self.bb_seat = sb_seat, bb_seat
        self._post(sb_seat, self.sb, "sb")
        self._post(bb_seat, self.bb, "bb")
        # At a multiway table a short big blind still counts as a full one; heads-up only what was really put in counts, so nobody has to "call" a bet that would be returned
        self.current_bet = max(self.bets) if live == 2 else self.bb
        self.min_raise = self.bb
        self.to_act = self._find_actor(bb_seat)
        if self.to_act is None:  # the blinds alone put everyone all-in, deal it out
            self._next_street()

    def _next_live(self, seat: int) -> int:
        for i in range(1, self.n + 1):
            s = (seat + i) % self.n
            if self.in_hand[s]:
                return s
        raise RuntimeError("Nobody is in the hand")

    def _post(self, seat: int, amount: int, kind: str) -> None:
        paid = self._pay(seat, amount)
        self.events.append({"type": "blind", "seat": seat, "kind": kind, "amount": paid})

    def _pay(self, seat: int, amount: int) -> int:
        amount = min(amount, self.stacks[seat])
        self.stacks[seat] -= amount
        self.bets[seat] += amount
        self.total[seat] += amount
        return amount

    # ---- Whose turn, and what they can do ----

    def _needs_action(self, seat: int) -> bool:
        if not self.in_hand[seat] or self.stacks[seat] == 0:
            return False
        if self.bets[seat] < self.current_bet:
            return True
        if self.acted_at[seat] is None:
            # Has not acted yet, but only needs asking while someone else can still bet
            return sum(1 for i in range(self.n) if self.in_hand[i] and self.stacks[i] > 0) >= 2
        return False

    def _find_actor(self, after: int) -> int | None:
        for i in range(1, self.n + 1):
            s = (after + i) % self.n
            if self._needs_action(s):
                return s
        return None

    def legal(self) -> Legal:
        seat = self.to_act
        if seat is None:
            raise IllegalAction("Nobody needs to act right now")
        owe = self.current_bet - self.bets[seat]
        stack = self.stacks[seat]
        others_can_act = any(self.in_hand[i] and self.stacks[i] > 0 for i in range(self.n) if i != seat)
        last = self.acted_at[seat]
        reopened = last is None or self.current_bet - last >= self.min_raise
        if stack > owe and others_can_act and reopened:
            raise_max = self.bets[seat] + stack
            raise_min = min(self.current_bet + self.min_raise, raise_max)
        else:
            raise_min = raise_max = 0
        return Legal(fold=owe > 0, check=owe == 0, call=min(owe, stack),
                     raise_min=raise_min, raise_max=raise_max)

    def view(self, seat: int) -> View:
        return View(
            seat=seat,
            hole=tuple(self.holes[seat] or ()),
            board=tuple(self.board),
            street=self.street,
            hand_no=self.hand_no,
            names=tuple(self.names),
            button=self.button,
            sb=self.sb,
            bb=self.bb,
            pot=sum(self.total),
            stacks=tuple(self.stacks),
            bets=tuple(self.bets),
            in_hand=tuple(self.in_hand),
            current_bet=self.current_bet,
            legal=self.legal() if seat == self.to_act else None,
            history=tuple((e["street"], e["seat"], e["kind"], e["to"])
                          for e in self.events if e["type"] == "action"),
        )

    # ---- Applying an action ----

    def apply(self, action: Action) -> None:
        """Apply the current player's action. Raises IllegalAction if it is not legal, leaving the game state unchanged."""
        if self.hand_over or self.to_act is None:
            raise IllegalAction("This hand is already over")
        seat = self.to_act
        lg = self.legal()
        kind = action.kind
        is_bet = False
        paid = 0
        if kind == "fold":
            if not lg.fold:
                raise IllegalAction("Nobody has bet, you can check for free, no need to fold")
            self.in_hand[seat] = False
        elif kind == "check":
            if not lg.check:
                raise IllegalAction(f"Someone has bet, you can't check: either call {lg.call} or fold")
        elif kind == "call":
            if lg.call == 0:
                raise IllegalAction("Nobody has bet, just check")
            paid = self._pay(seat, lg.call)
        elif kind == "raise":
            to = action.amount
            if lg.raise_max == 0:
                raise IllegalAction("Can't raise now: not enough chips, or everyone else is already all-in")
            if not isinstance(to, int) or isinstance(to, bool):
                raise IllegalAction("The raise amount must be a whole number")
            if to > lg.raise_max:
                raise IllegalAction(f"Not enough chips, you can raise to {lg.raise_max} at most (all-in)")
            if to < lg.raise_min:
                raise IllegalAction(f"Raise too small, you must raise to at least {lg.raise_min}")
            is_bet = self.current_bet == 0
            increase = to - self.current_bet
            paid = self._pay(seat, to - self.bets[seat])
            if increase >= self.min_raise:  # a short all-in does not change the minimum raise
                self.min_raise = increase
            self.current_bet = to
        else:
            raise IllegalAction(f"Unknown action: {kind}")

        self.acted_at[seat] = self.current_bet
        self.events.append({
            "type": "action", "street": self.street, "seat": seat, "kind": kind,
            "to": self.bets[seat], "paid": paid, "bet": is_bet,
            "allin": self.in_hand[seat] and self.stacks[seat] == 0,
        })

        if sum(self.in_hand) == 1:  # everyone else folded
            self._finish()
            return
        nxt = self._find_actor(seat)
        if nxt is not None:
            self.to_act = nxt
        else:
            self._next_street()

    def _next_street(self) -> None:
        """Betting on this street is over: deal the next one. When nobody can bet any more, deal all the way to the river."""
        while True:
            if self.street == RIVER:
                self._finish()
                return
            self.street += 1
            shown = (0, 3, 4, 5)[self.street]
            new = self._runout[len(self.board):shown]
            self.board = self._runout[:shown]
            self.bets = [0] * self.n
            self.current_bet = 0
            self.min_raise = self.bb
            self.acted_at = [None] * self.n
            self.events.append({"type": "street", "street": self.street, "cards": list(new),
                                "board": list(self.board), "pot": sum(self.total)})
            nxt = self._find_actor(self.button)  # after the flop, action starts left of the button
            if nxt is not None:
                self.to_act = nxt
                return

    # ---- Settling ----

    def _finish(self) -> None:
        n = self.n
        self.to_act = None
        self.hand_over = True

        # Return the uncalled part (e.g. I bet 100 and the opponent is all-in for their last 40)
        order = sorted(range(n), key=lambda i: self.total[i], reverse=True)
        extra = self.total[order[0]] - self.total[order[1]]
        if extra > 0:
            seat = order[0]
            self.total[seat] -= extra
            self.stacks[seat] += extra
            self.events.append({"type": "refund", "seat": seat, "amount": extra})

        alive = [i for i in range(n) if self.in_hand[i]]
        showdown = len(alive) > 1
        shown = {}
        if showdown:
            for i in alive:
                shown[i] = (tuple(self.holes[i]), evaluate(self.holes[i] + self.board))
            self.events.append({"type": "showdown",
                                "hands": {i: list(self.holes[i]) for i in alive},
                                "values": {i: shown[i][1] for i in alive}})

        # Layer by contribution: each layer is a pot, and only players who put in enough for that layer can win it
        levels = sorted({self.total[i] for i in alive})
        pots = []
        prev = 0
        for idx, level in enumerate(levels):
            top = idx == len(levels) - 1
            amount = sum((t if top else min(t, level)) - min(t, prev) for t in self.total)
            eligible = [i for i in alive if self.total[i] >= level]
            prev = level
            if amount == 0:
                continue
            if showdown:
                best = max(shown[i][1] for i in eligible)
                winners = [i for i in eligible if shown[i][1] == best]
            else:
                winners = eligible
            # Odd chips go one each, starting left of the button
            winners.sort(key=lambda i: (i - self.button - 1) % n)
            share, odd = divmod(amount, len(winners))
            won = {}
            for k, seat in enumerate(winners):
                won[seat] = share + (1 if k < odd else 0)
                self.stacks[seat] += won[seat]
            pots.append({"amount": amount, "eligible": eligible, "winners": won})
            self.events.append({"type": "win", "pot": len(pots) - 1, "amount": amount, "winners": dict(won)})

        self.result = HandResult(
            showdown=showdown,
            pot_total=sum(p["amount"] for p in pots),
            pots=tuple(pots),
            shown=shown,
            deltas=tuple(self.stacks[i] - self.start_stacks[i] for i in range(n)),
        )

    # ---- Record ----

    def record(self) -> dict:
        """A finished hand as a dict that can be saved to JSON as is (cards written as strings like 'As')."""
        if not self.hand_over or self.result is None:
            raise RuntimeError("This hand is not finished yet")

        def clean(e: dict) -> dict:
            e = dict(e)
            for key in ("cards", "board"):
                if key in e:
                    e[key] = [code(c) for c in e[key]]
            if "hands" in e:
                e["hands"] = {str(i): [code(c) for c in h] for i, h in e["hands"].items()}
                e.pop("values", None)
            if "winners" in e:
                e["winners"] = {str(i): v for i, v in e["winners"].items()}
            if "street" in e:
                e["street"] = STREETS[e["street"]]
            return e

        return {
            "hand": self.hand_no,
            "names": list(self.names),
            "sb": self.sb,
            "bb": self.bb,
            "button": self.button,
            "stacks": list(self.start_stacks),
            "holes": [[code(c) for c in h] if h else None for h in self.holes],
            "board": [code(c) for c in self.board],
            "events": [clean(e) for e in self.events],
            "showdown": self.result.showdown,
            "pot": self.result.pot_total,
            "deltas": list(self.result.deltas),
        }
