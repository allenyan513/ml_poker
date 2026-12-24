"""Phase 5, step 1: imitation. A network that plays like the people in a hand-history file.

Phases 3 and 4 found a strategy by self-play (CFR): nobody showed the AI how to play. This is the other road,
plain supervised learning (the same kind as phase 4 step 1), usually called behavior cloning:

    public hand histories  ->  replay on our engine (holdem/phh.py)  ->  one example per decision:
        input   what the player saw (their View: cards, pot, stacks, position, the betting so far)
        label   what they did (fold / check-call / raise, and how big)
    ->  a network that, given a View, outputs how likely each action is  ->  CloneBot.act(view) samples from it

It learns "what would they do here", not "what wins", so it copies habits, good and bad. It plays at any table
size because it reads a View, not the heads-up betting tree. Bet sizes are not limited to an abstraction:
the network picks one of 8 size classes (as a fraction of the pot) or all-in, and the chips are drawn inside that class.

Data: the 10,000 six-player hands of Pluribus against professionals (Brown and Sandholm 2019), all hole cards visible.

    git clone --depth 1 https://github.com/uoftcprg/phh-dataset data/phh/phh-dataset
    uv run --group ml clone                        # what is there: the data, the trained models
    uv run --group ml clone --train [EPOCHS]       # train on the professionals (--who pluribus, or one name such as MrBlue)
    uv run --group ml clone --style [HANDS]        # style numbers: the real players next to six clones playing each other
    uv run --group ml clone --export               # write src/holdem/data/clone.json.gz, played without PyTorch (holdem/clone.py)

What a View becomes (encode, the output cells, realize) lives in holdem/clone.py, shared with the PyTorch-free bot.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn

from .. import clone as table
from .. import phh
from ..clone import (ALLIN, BORDERS, FIRST, NUMBERS, OUTPUTS, PASS, TOP, allowed, encode, fraction, label, numbers,  # noqa: F401
                     realize, span)
from ..game import PREFLOP, Action, Game, View
from .hunl import HoldemNet, load_reader
from .strength import default_dir as models_dir

KINDS = ("fold", "check/call", "raise")
HELD = 10                                          # every 10th hand is kept out of training, for the exam


# ---- Examples from the hand histories ----

def chooser(who: str):
    """Which players to learn from: "pros" = every human, "pluribus" = the bot, anything else = that one name."""
    key = who.lower()
    if key == "pros":
        return lambda name: name != "Pluribus"
    return lambda name: name.lower() == key


class Data:
    """Every decision of the chosen players as tensors, split by hand into train and held-out."""

    def __init__(self, hands, who: str = "pros"):
        keep = chooser(who)
        rows, cells, masks, held, context = [], [], [], [], []
        for index, (_, _, steps) in enumerate(hands):
            for view, action in steps:
                if keep(view.names[view.seat]):
                    rows.append(encode(view))
                    cells.append(label(view, action))
                    masks.append(allowed(view))
                    held.append(index % HELD == HELD - 1)
                    raises = sum(1 for street, _, kind, _ in view.history if street == view.street and kind == "raise")
                    context.append(view.street * 8 + (view.legal.call > 0) * 4 + min(raises, 3))
        if not rows:
            raise ValueError(f"No decisions by {who!r} in these hands")
        x, y = torch.tensor(rows, dtype=torch.float32), torch.tensor(cells)
        mask, ctx, held = torch.tensor(masks), torch.tensor(context), torch.tensor(held)
        self.who = who
        self.train = (x[~held], y[~held], mask[~held], ctx[~held])
        self.test = (x[held], y[held], mask[held], ctx[held])


def kind(cells: torch.Tensor) -> torch.Tensor:
    """Output cell -> 0 fold, 1 check/call, 2 raise (any size)."""
    return cells.clamp(max=2)


def score(probs: torch.Tensor, y: torch.Tensor) -> dict:
    """How well probabilities predict what was really done: loss (lower is better; 0 = always sure and right) and
    how often the most likely of fold / check-call / raise is the one played."""
    three = torch.stack([probs[:, 0], probs[:, PASS], probs[:, FIRST:].sum(1)], 1)
    return {"loss": -probs[torch.arange(len(y)), y].clamp_min(1e-9).log().mean().item(),
            "accuracy": (three.argmax(1) == kind(y)).float().mean().item()}


def baseline(data: Data) -> dict:
    """A player that never looks at its cards: it only counts how often each action was played in the same kind of spot
    (street, facing a bet or not, raises so far). What the network gains over this comes from cards and the finer details."""
    _, y, _, ctx = data.train
    counts = torch.full((32, OUTPUTS), 0.5)
    counts.index_put_((ctx, y), torch.ones(len(y)), accumulate=True)
    _, y, mask, ctx = data.test
    probs = counts[ctx] * mask
    return score(probs / probs.sum(1, keepdim=True), y)


def predict(net: nn.Module, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Probabilities of the legal output cells (illegal ones get 0)."""
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(x).masked_fill(~mask, -1e9), 1)


def fit(data: Data, epochs: int = 15, batch: int = 512, lr: float = 2e-3, seed: int = 1, reader: dict | None = None,
        width: int = 128, dim: int = 32, say=None) -> tuple[nn.Module, list[dict]]:
    """Train the clone. The card-reading half comes pre-trained and frozen when `reader` is given (phase 4 step 4):
    90,000 decisions are far too few to learn to read seven cards from scratch."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if reader:
        width, dim = reader["width"], reader["dim"]
    net = HoldemNet(OUTPUTS, NUMBERS, width, dim, reader)
    x, y, mask, _ = data.train
    steps = epochs * math.ceil(len(x) / batch)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    slower = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.02, steps)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(x), generator=generator)
        for i in range(0, len(x), batch):
            pick = order[i:i + batch]
            loss = nn.functional.cross_entropy(net(x[pick]).masked_fill(~mask[pick], -1e9), y[pick])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            slower.step()
        row = {"epoch": epoch, "train": score(predict(net, x, mask), y)["loss"],
               **score(predict(net, data.test[0], data.test[2]), data.test[1])}
        history.append(row)
        if say and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            say(f"  epoch {epoch:>3}   loss on training hands {row['train']:.3f}   on held-out hands {row['loss']:.3f}   "
                f"right kind of action {100 * row['accuracy']:.1f}%")
    return net.eval(), history


# ---- Model files ----

def model_path(who: str = "pros", folder: Path | None = None) -> Path:
    return (folder or models_dir()) / f"clone-{who.lower()}.pt"


def save(net: nn.Module, meta: dict, path: Path) -> None:
    """Self-contained: the card reader's weights are inside, reader.pt is not needed to load it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state": net.state_dict()}, path)


def load(path: Path) -> tuple[dict, nn.Module]:
    saved = torch.load(path, weights_only=True)
    meta = saved["meta"]
    if meta["outputs"] != OUTPUTS or meta["numbers"] != NUMBERS:
        raise ValueError(f"{path} was trained with other inputs or outputs; train it again: clone --train")
    net = HoldemNet(OUTPUTS, NUMBERS, meta["width"], meta["dim"])
    net.load_state_dict(saved["state"])
    return meta, net.eval()


def export(net: nn.Module, meta: dict, path: Path) -> None:
    """Write the network as plain numbers (gzipped JSON) for holdem/clone.py, which plays it without PyTorch.

    The three lookup tables (card, rank, suit) are added up into one vector per card id here, so playing needs one lookup.
    """
    state = {k: v.double() for k, v in net.state_dict().items()}
    ids = torch.arange(53)
    missing = ids == 52
    cards = (state["cards.card.weight"] + state["cards.rank.weight"][torch.where(missing, 13, ids >> 2)]
             + state["cards.suit.weight"][torch.where(missing, 4, ids & 3)])

    def digits(t: torch.Tensor):
        return json.loads(json.dumps(t.tolist()), parse_float=lambda text: float(f"{float(text):.6g}"))

    def layers(name: str, indices) -> list:
        return [[digits(state[f"{name}.{i}.weight"]), digits(state[f"{name}.{i}.bias"])] for i in indices]

    out = {"meta": {k: meta[k] for k in ("who", "outputs", "numbers", "width", "dim", "epochs", "decisions", "loss", "accuracy") if k in meta},
           "cards": digits(cards), "seen": layers("seen", (0, 2)), "bets": layers("bets", (0,))[0],
           "both": layers("both", (0, 2, 4))}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(out, separators=(",", ":")).encode())


# ---- At the table ----

_LOADED: dict = {}


class CloneBot(table.CloneBot):
    """A clone straight from a trained .pt file (any --who), computed with PyTorch. The shipped one, which needs no
    PyTorch, is holdem.clone.CloneBot; both share encode / allowed / realize and give the same probabilities."""

    def __init__(self, net: nn.Module, seed: int | float | None = None, who: str = "pros"):
        self.net, self.rng, self.who = net.eval(), random.Random(seed), who
        self.persona = table.PERSONAS["pro"]

    @classmethod
    def load(cls, who: str = "pros", seed=None, path: Path | None = None) -> "CloneBot":
        path = path or model_path(who)
        if path not in _LOADED:
            if not path.exists():
                raise FileNotFoundError(f"No model file: {path}. Train it first: clone --train --who {who}")
            torch.set_num_threads(1)
            _LOADED[path] = load(path)[1]
        return cls(_LOADED[path], seed, who)

    def probs(self, view: View) -> list[float]:
        x = torch.tensor([encode(view)], dtype=torch.float32)
        return predict(self.net, x, torch.tensor([allowed(view)]))[0].tolist()


# ---- Style: the yardstick for "does it play like them" ----

STYLE = (("vpip", "Plays the hand (puts chips in preflop by choice)", "%"),
         ("pfr", "Raises preflop", "%"),
         ("threebet", "Re-raises when facing one raise preflop (3-bet)", "%"),
         ("open", "Typical opening raise", "bb"),
         ("bet", "Bets when checked to, after the flop", "%"),
         ("fold", "Folds to a bet, after the flop", "%"),
         ("aggression", "Bets and raises per call, after the flop", "x"),
         ("betsize", "Typical bet after the flop", "pot"),
         ("overbet", "Bets bigger than the pot, share of bets after the flop", "%"),
         ("allin", "All-ins, share of all raises", "%"))


def style(hands, keep=lambda name: True) -> dict:
    """Style numbers of the chosen players over hands = [(names, [(view, action), ...]), ...]."""
    c = dict.fromkeys(("dealt", "vpip", "pfr", "spot3", "bet3", "checked", "bets", "faced", "folds", "calls",
                       "raises", "over", "all", "allin"), 0)
    opens, sizes = [], []
    for names, steps in hands:
        c["dealt"] += sum(keep(name) for name in names)
        played, raised, asked = set(), set(), set()
        for view, action in steps:
            me, lg = view.seat, view.legal
            if not keep(view.names[me]):
                continue
            is_raise = action.kind == "raise"
            c["all"] += is_raise
            c["allin"] += is_raise and action.amount >= lg.raise_max
            if view.street == PREFLOP:
                before = sum(1 for _, _, k, _ in view.history if k == "raise")
                if action.kind in ("call", "raise"):
                    played.add(me)
                if is_raise:
                    raised.add(me)
                    if before == 0:
                        opens.append(action.amount / view.bb)
                if before == 1 and me not in asked:
                    asked.add(me)
                    c["spot3"] += 1
                    c["bet3"] += is_raise
            elif lg.call == 0:
                c["checked"] += 1
                c["bets"] += is_raise
                if is_raise:
                    sizes.append(fraction(view, action.amount))
            else:
                c["faced"] += 1
                c["folds"] += action.kind == "fold"
                c["calls"] += action.kind == "call"
                c["raises"] += is_raise
        c["vpip"] += len(played)
        c["pfr"] += len(raised)

    def share(a, b):
        return 100 * a / b if b else 0.0

    def middle(values):
        return sorted(values)[len(values) // 2] if values else 0.0

    return {"hands": c["dealt"], "vpip": share(c["vpip"], c["dealt"]), "pfr": share(c["pfr"], c["dealt"]),
            "threebet": share(c["bet3"], c["spot3"]), "open": middle(opens),
            "bet": share(c["bets"], c["checked"]), "fold": share(c["folds"], c["faced"]),
            "aggression": (c["bets"] + c["raises"]) / max(c["calls"], 1), "betsize": middle(sizes),
            "overbet": share(sum(s > 1 for s in sizes), len(sizes)), "allin": share(c["allin"], c["all"])}


def selfplay(make, hands: int, seats: int = 6, seed: int = 1, stack: int = 10000, sb: int = 50, bb: int = 100) -> list:
    """Bots from make(seat, seed) play `hands` hands, stacks reset every hand (as in the Pluribus experiment).
    Returns the same shape style() reads. Chips are checked to be conserved."""
    rng = random.Random(seed)
    names = [f"clone{i + 1}" for i in range(seats)]
    bots = [make(i, rng.random()) for i in range(seats)]
    out = []
    for h in range(hands):
        game = Game(names, stack=stack, sb=sb, bb=bb, seed=rng.getrandbits(32), button=h % seats)
        game.start_hand()
        steps = []
        while not game.hand_over:
            view = game.view(game.to_act)
            action = bots[view.seat].act(view)
            game.apply(action)
            steps.append((view, action))
        assert sum(game.stacks) == seats * stack
        out.append((names, steps))
    return out


# ---- Command line ----

def _real(hands):
    return [(hand["players"], steps) for hand, _, steps in hands]


def show_style(say, columns: list[tuple[str, dict]]) -> None:
    say(f"  {'':<58}" + "".join(f"{title:>14}" for title, _ in columns))
    say(f"  {'Hands':<58}" + "".join(f"{s['hands']:>14,}" for _, s in columns))
    for key, text, unit in STYLE:
        cells = "".join(f"{(f'{s[key]:.1f}%' if unit == '%' else f'{s[key]:.2f} {unit}'):>14}" for _, s in columns)
        say(f"  {text:<58}{cells}")


def main(argv=None, out=None) -> None:
    p = argparse.ArgumentParser(prog="clone", description="Imitation: a network that plays like the players in a hand-history file")
    p.add_argument("--train", nargs="?", const=15, type=int, metavar="EPOCHS", help="train a clone (default 15 passes over the data)")
    p.add_argument("--style", nargs="?", const=3000, type=int, metavar="HANDS",
                   help="style numbers: the real players next to six clones playing HANDS hands against each other")
    p.add_argument("--personas", nargs="?", const=3000, type=int, metavar="HANDS",
                   help="style numbers of each character (holdem/clone.py PERSONAS): one of them at a table with five solid pros, HANDS hands each")
    p.add_argument("--export", action="store_true",
                   help="write the trained clone as src/holdem/data/clone.json.gz, the file the game ships and plays without PyTorch")
    p.add_argument("--who", default="pros", help="whom to copy: pros (all the humans, default), pluribus, or one name such as MrBlue")
    p.add_argument("--data", help="folder with .phh files (default data/phh/phh-dataset/data/pluribus)")
    p.add_argument("--scratch", action="store_true", help="do not use the pre-trained card reader (data/models/reader.pt)")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    out = out or sys.stdout

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    if args.personas:
        columns = []
        for key, persona in table.PERSONAS.items():
            played = selfplay(lambda seat, seed: table.CloneBot.load(seed, persona=key if seat == 0 else "pro"),
                              args.personas, seed=args.seed)
            columns.append((persona.name, style(played, lambda name: name == "clone1")))
        say(f"The shipped clone with each persona in seat 1, five solid pros in the other seats, {args.personas:,} hands each.")
        show_style(say, columns)
        return

    if args.export:
        path = model_path(args.who)
        if not path.exists():
            raise SystemExit(f"No model file: {path}. Train it first: clone --train --who {args.who}")
        meta, net = load(path)
        export(net, meta, table.shipped_path())
        say(f"Wrote {table.shipped_path()} ({table.shipped_path().stat().st_size / 1024:.0f} KB): the clone of {args.who}, "
            f"held-out loss {meta['loss']:.3f}.")
        return

    folder = Path(args.data) if args.data else phh.default_dir() / "pluribus"
    if not folder.exists():
        raise SystemExit(f"No hands at {folder}. Get them first:\n"
                         f"  git clone --depth 1 https://github.com/uoftcprg/phh-dataset data/phh/phh-dataset")
    hands, skipped = phh.load(folder)
    players = {}
    for hand, _, steps in hands:
        for name in hand["players"]:
            players.setdefault(name, [0, 0])[0] += 1
        for view, _ in steps:
            players[view.names[view.seat]][1] += 1
    say(f"{len(hands):,} hands replayed on our engine ({sum(skipped.values())} left out), "
        f"{sum(d for _, d in players.values()):,} decisions.")

    if args.train:
        reader = None if args.scratch else load_reader()
        data = Data(hands, args.who)
        base = baseline(data)
        say(f"Learning from {args.who}: {len(data.train[0]):,} decisions to train on, {len(data.test[0]):,} held out "
            f"(every {HELD}th hand). Card reader: {'pre-trained, frozen' if reader else 'learned from scratch'}.")
        say(f"  never looks at its cards    loss {base['loss']:.3f}   right kind of action {100 * base['accuracy']:.1f}%")
        started = time.perf_counter()
        net, history = fit(data, args.train, seed=args.seed, reader=reader, say=say)
        last = history[-1]
        meta = {"who": args.who, "outputs": OUTPUTS, "numbers": NUMBERS, "epochs": args.train,
                "width": net.seen[0].out_features, "dim": net.cards.card.embedding_dim, "reader": bool(reader),
                "decisions": len(data.train[0]), "held": len(data.test[0]), "baseline": base,
                "loss": last["loss"], "accuracy": last["accuracy"], "seconds": time.perf_counter() - started}
        save(net, meta, model_path(args.who))
        say(f"Saved {model_path(args.who)} ({meta['seconds']:.0f} s).")
        return

    if args.style:
        keep = chooser(args.who)
        columns = [(f"real {args.who}", style(_real(hands), keep))]
        if args.who.lower() != "pluribus":
            columns.append(("real Pluribus", style(_real(hands), chooser("pluribus"))))
        if model_path(args.who).exists():
            started = time.perf_counter()
            played = selfplay(lambda seat, seed: CloneBot.load(args.who, seed), args.style, seed=args.seed)
            columns.insert(1, ("six clones", style(played)))
            say(f"Six clones of {args.who} played {args.style:,} hands against each other ({time.perf_counter() - started:.0f} s).")
        else:
            say(f"No clone of {args.who} yet (clone --train --who {args.who}); showing the real players only.")
        show_style(say, columns)
        return

    say()
    say(f"  {'Player':<12}{'Hands':>8}{'Decisions':>11}   Trained clone")
    for name, (dealt, decisions) in sorted(players.items(), key=lambda kv: -kv[1][0]):
        path = model_path(name)
        note = f"loss {load(path)[0]['loss']:.3f}" if path.exists() else ""
        say(f"  {name:<12}{dealt:>8,}{decisions:>11,}   {note}")
    for who in ("pros", "pluribus"):
        path = model_path(who)
        if path.exists():
            m = load(path)[0]
            say(f"  clone of {who}: held-out loss {m['loss']:.3f} (never looking at cards: {m['baseline']['loss']:.3f}), "
                f"right kind of action {100 * m['accuracy']:.1f}% ({100 * m['baseline']['accuracy']:.1f}%), {m['epochs']} epochs")
    say()
    say("Train: clone --train [EPOCHS] [--who pros|pluribus|NAME]    Compare styles: clone --style [HANDS]")


if __name__ == "__main__":
    main()
