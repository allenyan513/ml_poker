"""Adapter for the web table: wraps a game in a few methods that take and return JSON strings.
The page talks only to this.

    s = Session()
    s.new_game('{"bots": ["medium"]}')    # one level per opponent seat, stacks, blinds; deal the first hand
    s.step()                              # let the next bot make one move (the page controls the pauses)
    s.act('{"kind": "raise", "amount": 12}')
    s.hint()                              # pot odds and advice on your turn; heads-up, also how the blueprint plays this spot
    s.next_hand()

All the rules live in game.py. This file makes no decisions; it does three things:

1. Converts formats: cards are written like 'As', and every engine event gets a one-line text and a
   "table after this event" (stacks, bets this round, pot, board), so the page just plays the events
   one by one and never has to count chips itself.
2. Guards the information boundary: what goes to the page comes only from your seat's View and from
   public events. Other players' hole cards appear only in the showdown event; this file never touches
   the places where the engine keeps hole cards and the deck (a test watches for that).
3. Never raises on a bad request: it returns {"ok": false, "error": "the reason"} and the game
   state stays unchanged.

One table rule is added here and is not in the engine: rebuy (chosen when the game starts). A player who
is out of chips gets a fresh starting stack between hands; the number of rebuys is kept in buyins, and
the results count wins and losses against "how much was bought in altogether".

Like the command line (cli.py) it uses only the standard library, so the same code runs in the browser
through Pyodide.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict

from .cards import code, describe, pretty
from .cli import AI, DEAL_NAMES, STREET_NAMES, Table, _make_bot
from .clone import PERSONAS, CloneBot
from .game import Action, Game, IllegalAction
from .odds import hint as make_hint

HUMAN = 0  # you always sit in seat 0

# The page picks a level for each opponent seat, not a character: LEVELS is the menu. Who actually sits there is drawn
# from that level's pool when the game starts and stays secret until the game is over, so every game is a new table to
# figure out. CAST names the characters for that reveal:
#   a          the Blueprint AI (Phase 3). It only knows heads-up play, so it is only in the draw ("solo") when the
#              game has one opponent; once it can play at a full table it simply moves into "pool".
#   p:<key>    the clone of professional players leaning toward one character (holdem/clone.py PERSONAS)
#   c / t / l  the three hand-written rule bots (holdem/bots.py)
# The levels are measured, not guessed: how much the strongest player we have, the Blueprint AI, wins from each
# character heads-up on the real engine (20,000 hands with duplicate deals, bb/100, standard error 4 to 13; the number
# after each entry). Hard: up to 25. Medium: up to 60. Easy: more. Measured 2026-12-25, heads-up only: nothing here says
# how they rank at a six-player table. The average against all eight others ranks them differently (the tight rule
# bot comes first, the maniac last by far because anyone who just calls beats it), so the maniac may be too easy for
# its level once a player has found it out.
CAST = {
    "a": AI.name,                                                                                       # the yardstick
    "p:rock": PERSONAS["rock"].name, "p:pro": PERSONAS["pro"].name, "p:gambler": PERSONAS["gambler"].name,   # 14, 16, 25
    "p:maniac": PERSONAS["maniac"].name, "t": "Tight bot",                                             # 41, 53
    "p:station": PERSONAS["station"].name, "l": "Loose bot", "c": "Passive bot",                       # 67, 88, 144
}
LEVELS = (
    {"key": "easy", "name": "Easy", "about": "Makes big, readable mistakes.",
     "pool": ("p:station", "l", "c"), "solo": ()},
    {"key": "medium", "name": "Medium", "about": "Has a clear habit you can find and punish.",
     "pool": ("p:maniac", "t"), "solo": ()},
    {"key": "hard", "name": "Hard", "about": "Plays like a professional.",
     "pool": ("p:pro", "p:rock", "p:gambler"), "solo": ("a",)},
)
POOLS = {lv["key"]: lv for lv in LEVELS}
MAX_BOTS = 5
DEFAULTS = {"bots": ["medium"], "stack": 200, "sb": 1, "bb": 2, "rebuy": True}   # one on one against a medium opponent


def cast(levels: list[str], rng: random.Random) -> list[str]:
    """Draw who sits in each seat: one character from the seat's level, each seat on its own."""
    alone = len(levels) == 1
    return [rng.choice(POOLS[lv]["pool"] + (POOLS[lv]["solo"] if alone else ())) for lv in levels]


class WebError(ValueError):
    """The page sent a request that cannot be done. message is a reason that can be shown to the player as is."""


def _reply(method):
    """Wrap the method's return value as a JSON string; a request that cannot be done becomes {"ok": false, "error": ...}."""
    def wrapped(self, *args, **kwargs) -> str:
        try:
            out = {"ok": True, **method(self, *args, **kwargs)}
        except (WebError, IllegalAction) as err:
            out = {"ok": False, "error": str(err)}
        return json.dumps(out, ensure_ascii=False)
    wrapped.__name__ = method.__name__
    wrapped.__doc__ = method.__doc__
    return wrapped


def _parse(text, what: str) -> dict:
    if isinstance(text, dict):
        return text
    try:
        data = json.loads(text or "{}")
    except (TypeError, ValueError):
        raise WebError(f"{what} is not valid JSON")
    if not isinstance(data, dict):
        raise WebError(f"{what} should be an object")
    return data


def _int(value, name: str) -> int:
    if isinstance(value, float) and value.is_integer():  # every number from the page is a float
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise WebError(f"{name} must be a whole number")
    return value


def check_config(raw: dict) -> dict:
    """Fill in the defaults and check the game settings."""
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if v is not None}}
    bots = cfg["bots"]
    if not isinstance(bots, list) or not 1 <= len(bots) <= MAX_BOTS:
        raise WebError(f"Pick 1 to {MAX_BOTS} opponents")
    for key in bots:
        if not isinstance(key, str) or key not in POOLS:
            raise WebError(f"Unknown level: {key}")
    stack, sb, bb = (_int(cfg[k], name) for k, name in
                     (("stack", "Starting stack"), ("sb", "Small blind"), ("bb", "Big blind")))
    if not 0 < sb <= bb <= stack:
        raise WebError("Need 0 < small blind <= big blind <= starting stack")
    if not isinstance(cfg["rebuy"], bool):
        raise WebError("Rebuy can only be true or false")
    seed = cfg.get("seed")
    return {"bots": list(bots), "stack": stack, "sb": sb, "bb": bb, "rebuy": cfg["rebuy"],
            "seed": None if seed is None else _int(seed, "Random seed")}


class Session:
    """One visit to the page: you can play several games in a row (stacks reset each game)."""

    def __init__(self, seed: int | None = None):
        self.seed = seed          # when fixed, the same moves get the same cards (for tests)
        self.game: Game | None = None
        self.game_no = 0
        self.config: dict | None = None
        self._advisor = None      # the blueprint used for hints: the file is read the first time a heads-up hint needs it, then kept

    # ---- methods the page calls: JSON strings in and out ----

    @_reply
    def options(self) -> dict:
        """Choices and defaults for the game settings; the page draws its form from them."""
        return {"levels": [{k: lv[k] for k in ("key", "name", "about")} for lv in LEVELS],
                "defaults": {**DEFAULTS, "bots": list(DEFAULTS["bots"])}, "max_bots": MAX_BOTS}

    @_reply
    def new_game(self, config="{}") -> dict:
        """Start a game (the previous one is simply dropped) and deal the first hand."""
        cfg = check_config(_parse(config, "The game settings"))
        self.game_no += 1
        seed = cfg["seed"]
        if seed is None and self.seed is not None:
            seed = self.seed + self.game_no - 1
        bot_rng = random.Random(seed)
        keys = cast(cfg["bots"], bot_rng)          # who sits where; the page only learns it when the game is over
        names = ["You"] + (["Bot"] if len(keys) == 1 else [f"Bot {i + 1}" for i in range(len(keys))])
        self.config = cfg
        self.keys = [None] + keys
        self.buyins = [0] * (len(keys) + 1)  # how many times each seat has rebought
        self.ended = False
        self.game = Game(names, stack=cfg["stack"], sb=cfg["sb"], bb=cfg["bb"], seed=seed)
        self.bots = [None] + [CloneBot.load(bot_rng.random(), persona=k[2:]) if k.startswith("p:") else _make_bot(k, bot_rng.random())
                              for k in keys]
        self.hint_rng = random.Random(seed)  # hints use their own random source, so they do not disturb the deal order
        self.stats = {"hands": 0, "won": 0, "biggest": 0}
        return self._deal()

    @_reply
    def next_hand(self) -> dict:
        """Deal the next hand. With rebuy allowed, anyone out of chips (you included) first gets a fresh starting stack."""
        game = self._live()
        if not game.hand_over:
            raise WebError("This hand is not finished yet")
        if self._game_over():
            raise WebError("This game is over; start a new one")
        rebought = []
        if self.config["rebuy"]:
            for seat in range(game.n):
                if game.stacks[seat] == 0:
                    game.stacks[seat] = self.config["stack"]  # chips are added between hands, when the engine is not playing
                    self.buyins[seat] += 1
                    rebought.append(seat)
        return self._deal(rebought)

    @_reply
    def end(self) -> dict:
        """End this game: no more actions after this."""
        self._playing()
        self.ended = True
        return self._state([])

    @_reply
    def step(self) -> dict:
        """Let the bot make one move when it is its turn; do nothing when it is your turn or the hand is over."""
        game = self._live()
        seat = game.to_act
        if game.hand_over or seat is None or seat == HUMAN:
            return self._state([])
        game.apply(self.bots[seat].act(game.view(seat)))  # a bot only ever gets its own View
        return self._state(self._drain())

    @_reply
    def act(self, action) -> dict:
        """Your action: {"kind": "fold" | "check" | "call" | "raise", "amount": what to raise to}."""
        game = self._live()
        data = _parse(action, "The action")
        if game.hand_over:
            raise WebError("This hand is already over")
        if game.to_act != HUMAN:
            raise WebError("It is not your turn yet")
        kind = data.get("kind")
        amount = _int(data.get("amount", 0), "Raise amount") if kind == "raise" else 0
        game.apply(Action(str(kind), amount))  # if illegal the engine raises IllegalAction and the state is unchanged
        return self._state(self._drain())

    @_reply
    def hint(self, iters: int = 4000) -> dict:
        """Pot odds and advice when it is your turn. Computed from your seat's View only."""
        game = self._live()
        if game.hand_over or game.to_act != HUMAN:
            raise WebError("Hints are only available when it is your turn")
        tip = make_hint(game.view(HUMAN), self.hint_rng, iters)
        out = asdict(tip)
        out["outs"] = [{"name": name, "count": count} for name, count in tip.outs]
        out["ratio"] = tip.pot / tip.to_call if tip.to_call else None  # pot odds, N:1
        out["assume"] = ("assuming the opponent holds random cards" if tip.n_opp == 1
                         else f"assuming all {tip.n_opp} opponents hold random cards")
        out["blueprint"] = self._blueprint(game.view(HUMAN))
        return {"hint": out}

    def _blueprint(self, view) -> dict:
        """How the blueprint would play in your seat: the share of each action. Like the pot odds above, it uses only your seat's View.

        The blueprint picks its actions at random in fixed proportions (a mixed strategy), so this is a set of shares,
        not one "right answer". When nothing can be looked up, mix is None and why gives the reason.
        """
        if len(view.names) != 2:
            return {"mix": None, "why": "table"}       # the blueprint only trained heads-up
        if self._advisor is None:
            from .agent import BlueprintBot  # read the blueprint file only when it is needed
            self._advisor = BlueprintBot.load()
        bot = self._advisor
        node = bot.locate(view)                         # map this hand's public actions onto the blueprint's betting tree
        if node is None:
            return {"mix": None, "why": "off_tree"}    # e.g. more raises on one street than the blueprint knows
        chart = self._chart(bot, view, node) if view.street == 0 else None
        probs = bot.probs(view, node)
        if not probs:
            return {"mix": None, "why": "unseen", "chart": chart}   # training never reached this spot
        lg = view.legal
        total = sum(probs.values())
        merged: dict[tuple[str, int], float] = {}
        for a, weight in probs.items():
            act = bot.realize(a, view)                  # blueprint action -> chips at the real table; several may become the same one
            key = (act.kind, act.amount if act.kind == "raise" else 0)
            merged[key] = merged.get(key, 0.0) + weight / total
        mix = []
        for (kind, to), share in sorted(merged.items(), key=lambda item: -item[1]):
            if share < 0.005 and mix:                   # shares under 1% are not listed
                continue
            if kind == "raise":
                label = f"All-in {to}" if to == lg.raise_max else f"{'Bet' if view.current_bet == 0 else 'Raise to'} {to}"
            else:
                label = {"fold": "Fold", "check": "Check", "call": f"Call {lg.call}"}[kind]
            mix.append({"kind": kind, "amount": to, "label": label, "share": round(share, 3)})
        return {"mix": mix, "why": None, "name": bot.name, "chart": chart}

    @staticmethod
    def _chart(bot, view, node) -> dict:
        """The blueprint's whole preflop range at this spot: what it does with each of the 169 starting hands.

        A 13 x 13 grid, ranks A to 2 down and across: pairs on the diagonal, suited hands above it, offsuit below.
        Each cell is [fold, check or call, raise, all-in] in per mille, or None for a hand training never brought here.
        It is the strategy of your own seat for every hand you could hold, so it says nothing about the opponent's cards;
        "hand" names the cell you are in.
        """
        from .preflop import CLASSES, hand_class
        ranks = "AKQJT98765432"
        cells: list[list[list[int] | None]] = [[None] * 13 for _ in range(13)]
        for name in CLASSES:
            hi, lo = ranks.index(name[0]), ranks.index(name[1])
            r, c = (hi, lo) if name.endswith("s") or hi == lo else (lo, hi)
            probs = bot.strategy.get(f"{name}:{node.history}")
            if not probs:
                continue
            total = sum(probs.values())
            share = [0.0, 0.0, 0.0, 0.0]
            for a, weight in probs.items():
                share[0 if a == "f" else 1 if a in "xc" else 3 if a == "a" else 2] += weight / total
            cells[r][c] = [round(v * 1000) for v in share]
        return {"hand": hand_class(*view.hole), "passive": "call" if view.legal.call else "check", "cells": cells}

    @_reply
    def state(self) -> dict:
        """The table right now, without advancing the game (for the page to redraw)."""
        self._playing()
        return self._state([])

    # ---- internals ----

    def _playing(self) -> Game:
        if self.game is None:
            raise WebError("No game has been started yet")
        return self.game

    def _live(self) -> Game:
        game = self._playing()
        if self.ended:
            raise WebError("This game is over; start a new one")
        return game

    def _game_over(self) -> dict | None:
        game = self.game
        if self.ended:
            return {"reason": "ended", "text": "This game ends here."}
        if not game.hand_over or self.config["rebuy"]:  # with rebuy nobody goes out; play until you click End
            return None
        if game.stacks[HUMAN] == 0:
            return {"reason": "busted", "text": "You are out of chips."}
        if not game.can_start():
            return {"reason": "won", "text": "You won all the bots' chips!"}
        return None

    def _deal(self, rebought=()) -> dict:
        game = self.game
        game.start_hand()
        self._seen = 0
        self._counted = False
        # The "table" starts from the stacks before this hand, then moves forward only through public events
        self._table = {"stacks": list(game.start_stacks), "bets": [0] * game.n, "pot": 0, "board": [],
                       "in_hand": [s > 0 for s in game.start_stacks]}
        first = {"type": "hand", "hand_no": game.hand_no, "button": game.button,
                 "text": f"Hand {game.hand_no} · Button: {game.names[game.button]}", "table": self._snapshot()}
        amount = self.config["stack"]
        again = [{"type": "rebuy", "seat": seat, "amount": amount, "text": f"{game.names[seat]}: rebuy {amount}",
                  "table": self._snapshot()} for seat in rebought]
        return self._state([first] + again + self._drain())

    def _snapshot(self) -> dict:
        t = self._table
        return {"stacks": list(t["stacks"]), "bets": list(t["bets"]), "pot": t["pot"],
                "board": list(t["board"]), "in_hand": list(t["in_hand"])}

    def _drain(self) -> list[dict]:
        """New engine events -> events the page can use directly (with a one-line text and the table after the event)."""
        game = self.game
        out = []
        for e in game.events[self._seen:]:
            item = self._event(e)
            self._advance(e)
            item["table"] = self._snapshot()
            out.append(item)
        self._seen = len(game.events)
        if game.hand_over and not self._counted:
            self._counted = True
            st, result = self.stats, game.result
            st["hands"] += 1
            st["won"] += result.deltas[HUMAN] > 0
            st["biggest"] = max(st["biggest"], result.pot_total)
        return out

    def _advance(self, e: dict) -> None:
        """Record one public event on the "table": whose chips went where."""
        t = self._table
        kind = e["type"]
        if kind == "blind":
            t["stacks"][e["seat"]] -= e["amount"]
            t["bets"][e["seat"]] += e["amount"]
            t["pot"] += e["amount"]
        elif kind == "action":
            t["stacks"][e["seat"]] -= e["paid"]
            t["bets"][e["seat"]] = e["to"]
            t["pot"] += e["paid"]
            if e["kind"] == "fold":
                t["in_hand"][e["seat"]] = False
        elif kind == "street":
            t["bets"] = [0] * len(t["bets"])
            t["board"] = [code(c) for c in e["board"]]
        elif kind == "refund":
            t["stacks"][e["seat"]] += e["amount"]
            t["bets"][e["seat"]] = max(0, t["bets"][e["seat"]] - e["amount"])
            t["pot"] -= e["amount"]
        elif kind == "win":
            for seat, amount in e["winners"].items():
                t["stacks"][seat] += amount
            t["pot"] -= e["amount"]
            t["bets"] = [0] * len(t["bets"])  # payout has started: everyone's bets are already in the pot

    def _pot_label(self, index: int) -> str:
        if len(self.game.result.pots) == 1:
            return "pot"
        return "main pot" if index == 0 else f"side pot {index}"

    def _event(self, e: dict) -> dict:
        names = self.game.names
        kind = e["type"]
        if kind == "blind":
            label = "small blind" if e["kind"] == "sb" else "big blind"
            return {"type": kind, "seat": e["seat"], "kind": e["kind"], "amount": e["amount"],
                    "text": f"{names[e['seat']]}: {label} {e['amount']}"}
        if kind == "action":
            said = Table.action_text(e)  # the same wording as the command line
            return {"type": kind, "street": e["street"], "seat": e["seat"], "kind": e["kind"], "to": e["to"],
                    "paid": e["paid"], "bet": e["bet"], "allin": e["allin"], "said": said,
                    "text": f"{names[e['seat']]}: {said}"}
        if kind == "street":
            return {"type": kind, "street": e["street"], "name": DEAL_NAMES[e["street"]],
                    "cards": [code(c) for c in e["cards"]], "board": [code(c) for c in e["board"]],
                    "pot": e["pot"],
                    "text": f"{DEAL_NAMES[e['street']]}  {' '.join(pretty(c) for c in e['board'])}  Pot {e['pot']}"}
        if kind == "refund":
            return {"type": kind, "seat": e["seat"], "amount": e["amount"],
                    "text": f"Uncalled {e['amount']} returned to {names[e['seat']]}"}
        if kind == "showdown":
            hands = [{"seat": seat, "cards": [code(c) for c in hole], "made": describe(e["values"][seat]),
                      "text": f"{names[seat]} {' '.join(pretty(c) for c in hole)}  {describe(e['values'][seat])}"}
                     for seat, hole in e["hands"].items()]
            return {"type": kind, "hands": hands, "text": "Showdown"}
        if kind == "win":
            label = self._pot_label(e["pot"])
            who = ", ".join(f"{names[s]} +{v}" for s, v in e["winners"].items())
            verb = "Split" if len(e["winners"]) > 1 else "Won"
            return {"type": kind, "pot": e["pot"], "label": label, "amount": e["amount"],
                    "winners": [{"seat": s, "amount": v} for s, v in e["winners"].items()],
                    "text": f"{verb} {label} of {e['amount']}: {who}"}
        raise RuntimeError(f"Unknown event: {kind}")

    def _legal(self, view) -> dict | None:
        lg = view.legal
        if lg is None:
            return None
        presets = []
        if lg.raise_max:
            if lg.raise_min < lg.raise_max:
                presets = [{"key": "min", "label": "Min", "to": lg.raise_min},
                           {"key": "half", "label": "Half pot", "to": Table.pot_size(view, 0.5)},
                           {"key": "pot", "label": "Pot", "to": Table.pot_size(view, 1.0)}]
            presets.append({"key": "allin", "label": "All-in", "to": lg.raise_max})
        return {"fold": lg.fold, "check": lg.check, "call": lg.call,
                "call_allin": lg.call > 0 and lg.call == view.stacks[view.seat],
                "raise_min": lg.raise_min, "raise_max": lg.raise_max,
                "opening": view.current_bet == 0,  # nobody has bet on this street yet: the button says "Bet" instead of "Raise to"
                "presets": presets}

    def _result(self) -> dict | None:
        game = self.game
        result = game.result
        if not game.hand_over or result is None:
            return None
        delta = result.deltas[HUMAN]
        text = (f"You won {delta} this hand" if delta > 0 else f"You lost {-delta} this hand" if delta < 0
                else "You broke even this hand")
        return {
            "showdown": result.showdown,
            "pot_total": result.pot_total,
            "pots": [{"label": self._pot_label(i), "amount": p["amount"], "eligible": list(p["eligible"]),
                      "winners": [{"seat": s, "amount": v} for s, v in p["winners"].items()]}
                     for i, p in enumerate(result.pots)],
            "shown": [{"seat": seat, "cards": [code(c) for c in hole], "made": describe(value)}
                      for seat, (hole, value) in result.shown.items()],
            "deltas": list(result.deltas),
            "delta": delta,
            "text": text,
        }

    def _stats(self) -> dict:
        st, cfg = self.stats, self.config
        game = self.game
        # A hand that was ended halfway does not count: use the stacks from before that hand
        now = game.stacks[HUMAN] if game.hand_over else game.start_stacks[HUMAN]
        paid = cfg["stack"] * (1 + self.buyins[HUMAN])  # how much was bought in altogether: wins and losses are measured against it
        net = now - paid
        return {"hands": st["hands"], "won": st["won"], "biggest": st["biggest"],
                "start": cfg["stack"], "buyins": 1 + self.buyins[HUMAN], "paid": paid,
                "now": now, "net": net, "net_bb": net / cfg["bb"],
                # with too few hands a "per 100 hands" number means nothing; like the command line, only after 20 hands
                "bb100": net / cfg["bb"] / st["hands"] * 100 if st["hands"] >= 20 else None}

    def _state(self, events: list[dict]) -> dict:
        game = self.game
        view = game.view(HUMAN)  # your hole cards and legal actions come only from your seat's View
        over = self._game_over()
        if over:
            waiting = "game_over"
        elif game.hand_over:
            waiting = "next_hand"
        else:
            waiting = "you" if game.to_act == HUMAN else "bot"

        return {
            "game_no": self.game_no,
            "hand_no": view.hand_no,
            "config": dict(self.config),
            "sb": view.sb, "bb": view.bb,
            "button": view.button, "sb_seat": game.sb_seat, "bb_seat": game.bb_seat,
            "street": view.street, "street_name": STREET_NAMES[view.street],
            "seats": [{"seat": i, "name": name,
                       "key": "human" if i == HUMAN else self.config["bots"][i - 1],
                       "level": None if i == HUMAN else POOLS[self.config["bots"][i - 1]]["name"],
                       "style": CAST[self.keys[i]] if over and i != HUMAN else None,   # the character: only once the game is over
                       "out": game.start_stacks[i] == 0}  # had no chips before this hand started: not dealt in
                      for i, name in enumerate(view.names)],
            "hole": [code(c) for c in view.hole],
            "table": self._snapshot(),  # the same as the one on the last event; tests check it against the View
            "to_act": game.to_act,
            "waiting": waiting,       # you / bot / next_hand / game_over: what the page should do next
            "legal": self._legal(view),
            "hand_over": game.hand_over,
            "result": self._result(),
            "game_over": over,
            # you are out of chips but can still rebuy: the page does not auto-deal here, it waits for you to click "Rebuy"
            "busted": not over and game.hand_over and game.stacks[HUMAN] == 0,
            "buyins": list(self.buyins),
            "stats": self._stats(),
            "events": events,
        }
