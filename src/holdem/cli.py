"""Command-line table: only shows things and reads input; all the rules are in game.py.

    uv run poker                  # choose the bots interactively
    uv run poker --bots tl        # start right away: one tight-aggressive + one loose-aggressive
    uv run poker --bots a         # heads-up against the trained blueprint AI
    uv run poker --seed 7 --fast  # fixed deal order, bots don't pause
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from types import SimpleNamespace

from .bots import STYLES, Bot
from .cards import describe, pretty
from .game import CALL, CHECK, FOLD, RAISE, Action, Game, IllegalAction, View
from .odds import Hint, hint

STREET_NAMES = ("Preflop", "Flop", "Turn", "River")
DEAL_NAMES = ("", "Flop", "Turn", "River")
HELP = """\
  f          fold
  c          check / call (check when nobody has bet)
  r amount   bet / raise to this amount (your total for this round, not how much more); a bare number works too
  h / p      bet half the pot / the full pot
  a          all-in
  t          turn hints on or off
  n          start over (chips reset)
  q          quit"""


class _Quit(Exception):
    pass


class _Restart(Exception):
    pass


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


class Table:
    """One run: can play several games in a row (chips reset every game)."""

    def __init__(self, args, input_fn=input, out=None):
        self.args = args
        self.input = input_fn
        self.out = out or sys.stdout
        tty = hasattr(self.out, "isatty") and self.out.isatty()
        self.color = tty and not args.no_color and "NO_COLOR" not in os.environ
        self.pause = 0.0 if args.fast or not tty else 0.6
        self.show_hint = not args.no_hint
        self.seed = args.seed
        self.hint_rng = random.Random(args.seed)  # hints use their own random source, so they don't change the deal order
        self.log_path: Path | None = None
        if not args.no_log:
            self.log_path = Path(args.log_dir) / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        self.game_no = 0

    # ---- Output helpers ----

    def say(self, text: str = "") -> None:
        print(text, file=self.out)

    def paint(self, text: str, style: str) -> str:
        if not self.color:
            return text
        codes = {"red": "31", "dim": "2", "bold": "1", "green": "32", "yellow": "33"}
        return f"\033[{codes[style]}m{text}\033[0m"

    def card(self, c: int) -> str:
        text = pretty(c)
        return self.paint(text, "red") if c & 3 in (1, 2) else text

    def hand(self, cs) -> str:
        return " ".join(self.card(c) for c in cs)

    def ask(self, prompt: str) -> str:
        self.out.flush()
        return self.input(prompt).strip().lower()

    # ---- Game setup ----

    def choose_bots(self) -> list[str]:
        if self.args.bots:
            return list(self.args.bots)
        self.say("Bot styles: c Calling station (rarely folds, rarely raises)  t Tight-aggressive (picks its hands, raises when it has one)  l Loose-aggressive (loves to raise, will bluff)")
        self.say("            a Blueprint AI (learned by playing against itself, heads-up only: choose 1 bot)")
        self.say("            n Network AI (learned the same way, with a neural network in place of the strategy table; heads-up only, needs PyTorch)")
        self.say("            p Pro clone (a network that copies real professionals from public hand histories; any table size, needs PyTorch)")
        while True:
            raw = self.ask("How many bots? 1-5, Enter = 1 > ")
            if raw == "q":
                raise _Quit
            if raw == "":
                count = 1
                break
            if raw.isdigit() and 1 <= int(raw) <= 5:
                count = int(raw)
                break
            self.say("Please enter a number from 1 to 5")
        while True:
            raw = self.ask(f"Styles: {count} letter{'s' if count > 1 else ''}, e.g. {'tlctl'[:count]}; Enter = all Tight-aggressive > ")
            if raw == "q":
                raise _Quit
            if raw == "":
                return ["t"] * count
            if len(raw) == count and _bots_ok(raw):
                return list(raw)
            self.say(f"Need exactly {count} letter{'s' if count > 1 else ''}, only c / t / l / p; a (Blueprint AI) must be on its own, and so must n (Network AI)")

    # ---- One game ----

    def play_game(self, styles: list[str]) -> None:
        self.game_no += 1
        seed = None if self.seed is None else self.seed + self.game_no - 1
        names = ["You"] + (["Bot"] if len(styles) == 1 else [f"Bot {i + 1}" for i in range(len(styles))])
        self.styles = [None] + [SOLO.get(k) or MIXED[k] for k in styles]
        self.game = game = Game(names, stack=self.args.stack, sb=self.args.sb, bb=self.args.bb, seed=seed)
        bot_rng = random.Random(seed)
        self.bots = [None] + [_make_bot(k, bot_rng.random()) for k in styles]
        self.stats = {"hands": 0, "won": 0, "biggest": 0}
        opponents = ", ".join(f"{names[i]} ({self.styles[i].name})" for i in range(1, len(names)))
        self.say()
        self.say(self.paint(f"══ New game: You vs {opponents} ══", "bold"))
        self.say(f"{self.args.stack} chips each, blinds {self.args.sb}/{self.args.bb}. Type ? for all commands.")
        try:
            while True:
                self.play_hand()
                if game.stacks[0] == 0:
                    self.say(self.paint("You are out of chips.", "bold"))
                    break
                if not game.can_start():
                    self.say(self.paint("You won all the bots' chips!", "bold"))
                    break
                raw = self.ask("Enter = next hand, n = start over, q = quit > ")
                if raw == "q":
                    raise _Quit
                if raw == "n":
                    raise _Restart
        finally:
            self.summary()

    def play_hand(self) -> None:
        game = self.game
        game.start_hand()
        self.shown = 0
        self.say()
        self.say(self.paint(f"── Hand {game.hand_no} ── Button: {game.names[game.button]}", "bold"))
        self.say(f"  Your hole cards  {self.hand(game.holes[0])}")
        while not game.hand_over:
            self.flush_events()
            seat = game.to_act
            if seat == 0:
                self.human_turn()
            else:
                if self.pause:
                    self.out.flush()
                    time.sleep(self.pause)
                game.apply(self.bots[seat].act(game.view(seat)))
        self.flush_events()
        self.finish_hand()

    def human_turn(self) -> None:
        game = self.game
        view = game.view(0)
        self.show_table(view)
        tip = None
        raw = None
        while True:
            if self.show_hint and tip is None:
                tip = hint(view, self.hint_rng, self.args.hint_iters)
                self.show_tip(tip)
            if raw != "":  # a bare Enter does not print the options again
                self.show_options(view)
            raw = self.ask("> ")
            action = self.parse(raw, view)
            if action is None:
                continue
            try:
                game.apply(action)
                return
            except IllegalAction as err:
                self.say(f"  {err}")

    def parse(self, raw: str, view: View) -> Action | None:
        """Turn the input into an action; None means this input was not an action (already handled or answered)."""
        lg = view.legal
        if raw in ("q", "quit", "exit"):
            raise _Quit
        if raw in ("n", "new"):
            if self.ask("Start over? Chips will reset. y to confirm > ") == "y":
                raise _Restart
            return None
        if raw in ("?", "help", "\uff1f"):
            self.say(HELP)
            return None
        if raw == "t":
            self.show_hint = not self.show_hint
            self.say("  Hints " + ("on" if self.show_hint else "off"))
            return None
        if raw == "":
            return None
        if raw == "f":
            return FOLD
        if raw in ("c", "k"):
            return CHECK if lg.check else CALL
        if raw in ("a", "h", "p"):
            if not lg.raise_max:
                if raw == "a" and lg.call:
                    return CALL  # without the chips to raise, all-in is just a call
                self.say("  Can't raise now: not enough chips, or everyone else is already all-in")
                return None
            if raw == "a":
                return RAISE(lg.raise_max)
            return RAISE(self.pot_size(view, 0.5 if raw == "h" else 1.0))
        text = raw
        if text[0] in "rb":
            text = text[1:].strip()
        if text.isdigit():
            return RAISE(int(text))
        if raw in ("r", "b"):
            self.say("  A raise needs an amount, e.g. r 12")
            return None
        self.say(f"  Didn't understand '{raw}'. Type ? for all commands.")
        return None

    @staticmethod
    def pot_size(view: View, fraction: float) -> int:
        """Bet a fraction of the pot: first count the pot after my own call, then add that fraction of it."""
        lg = view.legal
        to = view.current_bet + round(fraction * (view.pot + lg.call))
        return max(lg.raise_min, min(to, lg.raise_max))

    # ---- Display ----

    def flush_events(self) -> None:
        """Print the new events from the engine."""
        game = self.game
        names = game.names
        for e in game.events[self.shown:]:
            kind = e["type"]
            if kind == "blind":
                label = "Small blind" if e["kind"] == "sb" else "Big blind"
                self.say(f"  {names[e['seat']]}: {label} {e['amount']}")
            elif kind == "action":
                self.say(f"  {names[e['seat']]}: {self.action_text(e)}")
            elif kind == "street":
                title = f"── {DEAL_NAMES[e['street']]}  {self.hand(e['board'])}  Pot {e['pot']} ──"
                self.say(title)
            elif kind == "refund":
                self.say(f"  Uncalled {e['amount']} returned to {names[e['seat']]}")
            elif kind == "showdown":
                self.say("  Showdown:")
                for seat, hole in e["hands"].items():
                    self.say(f"    {_pad(names[seat], 8)} {self.hand(hole)}  {describe(e['values'][seat])}")
            elif kind == "win":
                label = "pot" if len(game.result.pots) == 1 else ("main pot" if e["pot"] == 0 else f"side pot {e['pot']}")
                who = ", ".join(f"{names[s]} +{v}" for s, v in e["winners"].items())
                verb = "Split" if len(e["winners"]) > 1 else "Won"
                self.say(f"  {verb} {label} of {e['amount']}: {who}")
        self.shown = len(game.events)

    @staticmethod
    def action_text(e: dict) -> str:
        tail = " (all-in)" if e["allin"] else ""
        if e["kind"] == "fold":
            return "Fold"
        if e["kind"] == "check":
            return "Check"
        if e["kind"] == "call":
            return f"Call {e['paid']}{tail}"
        return f"{'Bet' if e['bet'] else 'Raise to'} {e['to']}{tail}"

    def show_table(self, view: View) -> None:
        game = self.game
        self.say()
        self.say(self.paint(f"Hand {view.hand_no} · {STREET_NAMES[view.street]}    Pot {view.pot}", "bold"))
        for seat, name in enumerate(view.names):
            if game.start_stacks[seat] == 0:
                continue
            tags = []
            if seat == view.button:
                tags.append("BTN")
            if seat == game.sb_seat:
                tags.append("SB")
            if seat == game.bb_seat:
                tags.append("BB")
            label = name + (f" · {self.styles[seat].name}" if seat else "")
            label += f" ({'/'.join(tags)})" if tags else ""
            if not view.in_hand[seat]:
                state = "folded"
            elif view.stacks[seat] == 0:
                state = f"all-in, {view.bets[seat]} this round"
            else:
                state = f"{view.bets[seat]} this round"
            mine = f"   {self.hand(view.hole)}" if seat == 0 else ""
            mark = "▶" if seat == 0 else " "
            self.say(f"{mark} {_pad(label, 34)} Chips {view.stacks[seat]:<5} {state}{mine}")
        self.say(f"  Board  {self.hand(view.board) if view.board else '(none yet)'}")

    def show_tip(self, tip: Hint) -> None:
        dim = lambda s: self.paint(s, "dim")
        who = "assuming the opponent holds random cards" if tip.n_opp == 1 else f"assuming the {tip.n_opp} opponents all hold random cards"
        if tip.to_call:
            ratio = (tip.pot / tip.to_call)
            self.say(dim(f"  Hint  Pot {tip.pot}, {tip.to_call} to call → pot odds {ratio:.1f}:1, "
                         f"you need at least {tip.need:.0%} equity to break even"))
            self.say(dim(f"        Estimated equity {tip.equity:.0%} ({who}) → EV of calling {tip.ev_call:+.1f}"))
        else:
            self.say(dim(f"  Hint  Pot {tip.pot}, nobody has bet, you can check for free"))
            self.say(dim(f"        Estimated equity {tip.equity:.0%} ({who})"))
        line = f"        Hand: {tip.made}"
        if tip.outs:
            groups = ", ".join(f"{name} ({count} out{'s' if count > 1 else ''})" for name, count in tip.outs)
            line += f" | the next card can improve it to: {groups} ({tip.outs_chance:.0%} chance)"
        self.say(dim(line))
        self.say(dim(f"        Advice: {tip.advice}. {tip.reason}"))

    def show_options(self, view: View) -> None:
        lg = view.legal
        stack = view.stacks[0]
        parts = []
        if lg.fold:
            parts.append("[f] fold")
        if lg.check:
            parts.append("[c] check")
        else:
            parts.append(f"[c] call {lg.call}" + (" (all-in)" if lg.call == stack else ""))
        if lg.raise_max:
            word = "bet" if view.current_bet == 0 else "raise to"
            if lg.raise_min == lg.raise_max:
                parts.append(f"[a] all-in {lg.raise_max}")
            else:
                parts.append(f"[r amount] {word} {lg.raise_min}-{lg.raise_max}")
                parts.append(f"[h] half pot {self.pot_size(view, 0.5)}")
                parts.append(f"[p] pot {self.pot_size(view, 1.0)}")
                parts.append(f"[a] all-in {lg.raise_max}")
        self.say("  " + "  ".join(parts))
        self.say(self.paint(f"  [t] {'hide' if self.show_hint else 'show'} hints  [n] start over  [q] quit  [?] help", "dim"))

    # ---- End of a hand / a game ----

    def finish_hand(self) -> None:
        game, result = self.game, self.game.result
        delta = result.deltas[0]
        self.stats["hands"] += 1
        if delta > 0:
            self.stats["won"] += 1
        self.stats["biggest"] = max(self.stats["biggest"], result.pot_total)
        if delta > 0:
            text = self.paint(f"You won {delta} this hand", "green")
        elif delta < 0:
            text = self.paint(f"You lost {-delta} this hand", "yellow")
        else:
            text = "You broke even this hand"
        chips = "  ".join(f"{game.names[i]} {game.stacks[i]}" for i in range(game.n))
        self.say(f"  {text}. Chips: {chips}")
        if self.log_path:
            record = game.record()
            record["time"] = datetime.now().isoformat(timespec="seconds")
            record["game"] = self.game_no
            record["players"] = ["human"] + [s.key for s in self.styles[1:]]
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary(self) -> None:
        st = self.stats
        if st["hands"] == 0:
            return
        start, now, bb = self.args.stack, self.game.stacks[0], self.args.bb
        net = now - start
        self.say()
        self.say(self.paint("── This game's results ──", "bold"))
        self.say(f"  Played {st['hands']} hand{'s' if st['hands'] > 1 else ''}, won {st['won']}, biggest pot {st['biggest']}")
        line = f"  Chips {start} → {now} ({net:+d}, {net / bb:+.1f} bb"
        if st["hands"] >= 20:  # with too few hands this number means nothing
            line += f", {net / bb / st['hands'] * 100:+.0f} bb/100 on average"
        self.say(line + ")")
        if self.log_path and self.log_path.exists():
            self.say(f"  Hand log: {self.log_path}")

    def run(self) -> None:
        self.say(self.paint("Texas hold'em · no-limit", "bold"))
        try:
            styles = self.choose_bots()
            while True:
                try:
                    self.play_game(styles)
                except _Restart:
                    continue
                raw = self.ask("n = another game, anything else = quit > ")
                if raw != "n":
                    break
        except (_Quit, EOFError, KeyboardInterrupt):
            pass
        self.say("Goodbye.")


def _default_log_dir() -> str:
    root = Path(__file__).resolve().parents[2]  # repo root
    if (root / "pyproject.toml").exists():
        return str(root / "data" / "hands")
    return str(Path.cwd() / "poker-hands")


AI = SimpleNamespace(key="a", name="Blueprint AI")  # the opponent trained in Phase 3, listed at the table next to the three styles
NET = SimpleNamespace(key="n", name="Network AI")  # Phase 4: the strategy table replaced by a neural network
SOLO = {"a": AI, "n": NET}                     # these two only play heads-up
PRO = SimpleNamespace(key="p", name="Pro clone")  # Phase 5: a network that copies the professionals of a hand-history file
MIXED = {**STYLES, "p": PRO}                   # these can share a table of any size


def _make_bot(key: str, seed: float):
    if key == "a":
        from .blueprint.bot import BlueprintBot  # read the blueprint file only when it is used
        return BlueprintBot.load(seed=seed)
    if key == "n":
        try:
            from .deepcfr.bot import NetBot  # load PyTorch only when it is used
        except ImportError:
            raise SystemExit("Network AI needs PyTorch: use pnpm poker:deep play (or uv run --group ml poker --bots n)") from None
        return NetBot.load(seed=seed)
    if key == "p":
        from .clone.bot import CloneBot  # plain Python, no PyTorch; reads the shipped weights only when it is used
        return CloneBot.load(seed=seed)
    return Bot(key, seed=seed)


def _bots_ok(text: str) -> bool:
    """c / t / l / p can be mixed freely; a (Blueprint AI) and n (Network AI) only play heads-up, so each must appear alone."""
    return text in SOLO or (1 <= len(text) <= 5 and all(ch in MIXED for ch in text))


def _bots_arg(text: str) -> str:
    text = text.lower()
    if not _bots_ok(text):
        raise argparse.ArgumentTypeError("1-5 letters, only c (Calling station) t (Tight-aggressive) l (Loose-aggressive) p (Pro clone), e.g. tl; "
                                         "or a single a (Blueprint AI) or n (Network AI), which only play heads-up")
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="poker", description="Command-line Texas hold'em: you against 1-5 rule-based bots")
    p.add_argument("--bots", type=_bots_arg,
                   help="bot styles, one letter each: c Calling station / t Tight-aggressive / l Loose-aggressive / p Pro clone (copies real professionals, needs PyTorch), e.g. tl; a = Blueprint AI, n = Network AI (both heads-up only)")
    p.add_argument("--stack", type=int, default=200, help="starting stack per player (default 200)")
    p.add_argument("--sb", type=int, default=1, help="small blind (default 1)")
    p.add_argument("--bb", type=int, default=2, help="big blind (default 2)")
    p.add_argument("--seed", type=int, help="fixed random seed: the same seed deals the same cards")
    p.add_argument("--no-hint", action="store_true", help="start without hints (press t during a hand to turn them back on)")
    p.add_argument("--hint-iters", type=int, default=4000, help="simulations for the equity in hints (default 4000)")
    p.add_argument("--fast", action="store_true", help="bots act without pausing")
    p.add_argument("--no-color", action="store_true", help="no colors")
    p.add_argument("--no-log", action="store_true", help="don't save a hand log")
    p.add_argument("--log-dir", default=_default_log_dir(), help="directory to save hand logs in")
    return p


def main(argv=None, input_fn=input, out=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stack < args.bb or args.sb <= 0 or args.bb < args.sb:
        parser.error("need 0 < small blind <= big blind <= starting stack")
    Table(args, input_fn=input_fn, out=out).run()


if __name__ == "__main__":
    main()
