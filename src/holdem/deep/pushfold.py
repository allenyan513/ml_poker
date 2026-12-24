"""Push/fold, with the network reading the two real cards.

Phase 3's toy/pushfold.py first merges the 1326 two-card hands into 169 classes and then learns. The knowledge that
"suits have no order; only suited-or-not matters" was told to it by a person. Here it is not: the game deals two real cards, and the infoset's name is those two cards ("AsKd:" is the small blind,
"AsKd:p" is the big blind facing an all-in), 1326 × 2 = 2652 infosets. Which hands deserve the same treatment is left for the network to discover.

The algorithm is DeepCFR from deep/cfr.py, not one line changed; this file only provides three things:

    RawPushFold    the game dealing real cards (rules and payoffs are the same as toy/pushfold.py)
    CardEncoder    infoset -> network input, plus two card-reading networks (flat / cards)
    Yardstick      exploitability for the real-card version, computed exactly

    uv run --group ml deep pushfold --train              # train the cards network, 10 bb each
    uv run --group ml deep pushfold --train --model flat # for comparison: tell the network nothing
    uv run --group ml deep pushfold                      # the 13×13 chart, next to the published answer, and whether it learned "suits don't matter"
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from ..cards import card, code
from ..preflop import CLASSES, INDEX, hand_class
from ..toy.base import CHANCE, Strategy
from ..toy.pushfold import PushFold

# The 1326 two-card hands, higher card first. A hand's id is its position in this list.
COMBOS = [(a, b) for a in range(51, -1, -1) for b in range(a - 1, -1, -1)]
NAMES = [code(a) + code(b) for a, b in COMBOS]                    # "AcAd", "AcAh", ...
KIND = [INDEX[hand_class(a, b)] for a, b in COMBOS]               # which of the 169 classes each two-card hand belongs to
MODELS = ("cards", "flat")


class RawPushFold(PushFold):
    """Push/fold with two real cards. State = (small blind's two cards, big blind's two cards, action string).

    There are 1326 × 1225 = 1.62 million deals, too many to list, so only draw (sample one) is provided, no chance.
    Payoffs still come from the 169-class equity table: at showdown after a call, the average win is stack × (2 × equity − 1).
    """

    name = "rawpushfold"

    def __init__(self, stack: float = 10):
        super().__init__(stack)
        self.title = f"Push/fold, real cards ({stack:g} bb each)"
        self._kind = {combo: kind for combo, kind in zip(COMBOS, KIND)}

    def root(self):
        return (None, None, "")

    def player(self, s) -> int:
        return CHANCE if s[0] is None else len(s[2])

    def chance(self, s):
        raise NotImplementedError("there are 1.62 million deals; they can only be sampled (draw)")

    def draw(self, s, rng: random.Random):
        a, b, c, d = rng.sample(range(52), 4)
        return ((max(a, b), min(a, b)), (max(c, d), min(c, d)))

    def next(self, s, a):
        if s[0] is None:
            return (a[0], a[1], "")
        return (s[0], s[1], s[2] + a)

    def payoff(self, s) -> tuple[float, float]:
        return super().payoff((self._kind[s[0]], self._kind[s[1]], s[2]))

    def infoset(self, s) -> str:
        """What the current player sees: their own two cards and the actions so far. 'AsKd:' is the small blind, 'AsKd:p' the big blind facing an all-in."""
        a, b = s[len(s[2])]
        return f"{code(a)}{code(b)}:{s[2]}"

    def hand(self, s, player: int) -> str:
        a, b = s[player]
        return code(a) + code(b)


# ---- How the network reads cards ----

class Flat(nn.Module):
    """52 cells of 0/1 (which two cards are held) plus 1 cell for the seat. The network is told nothing: it must find out by itself that A♠ and A♥ share a rank."""

    def __init__(self, outputs: int, width: int = 64):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(53, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                    nn.Linear(width, outputs))

    def forward(self, x):
        seen = torch.zeros(len(x), 53).scatter_(1, x[:, :2].long(), 1.0)
        seen[:, 52] = x[:, 2]
        return self.layers(seen)


class Cards(nn.Module):
    """Each card = a rank vector and a suit vector (the lesson of step 1). The two cards are combined by adding, plus "the squared difference".

    Adding does not depend on which card comes first. The difference part is exactly 0 for equal ranks (a pair) or equal suits (suited), so the network sees it at a glance.
    With adding alone, "is it a pair" has to be learned rank by rank, and a hand like 22, rare and similar to other junk with a 2, is learned badly (measured, see docs/phase-4-deep-cfr.md).
    This only tells the network "cards are made of rank and suit, and two cards can be compared". That the four suits are interchangeable, and what pairs and suitedness are worth, it still learns by itself.
    """

    def __init__(self, outputs: int, width: int = 64, dim: int = 16):
        super().__init__()
        self.rank = nn.Embedding(13, dim)
        self.suit = nn.Embedding(4, dim)
        self.layers = nn.Sequential(nn.Linear(4 * dim + 1, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                    nn.Linear(width, outputs))

    def forward(self, x):
        cards = x[:, :2].long()
        rank, suit = self.rank(cards >> 2), self.suit(cards & 3)   # each is [hands, 2 cards, dim]
        together = [rank.sum(1), suit.sum(1), (rank[:, 0] - rank[:, 1]) ** 2, (suit[:, 0] - suit[:, 1]) ** 2]
        return self.layers(torch.cat(together + [x[:, 2:]], 1))


class CardEncoder:
    """Infoset "AsKd:p" -> 3 numbers: the two card ids (0-51), and "is this the big blind (facing an all-in)".

    Same interface as step 2's KeyEncoder (encode / width / actions), plus network: turning ids into vectors is the network's own job.
    """

    actions = ("c", "f", "p")
    width = 3

    def __init__(self, model: str = "cards"):
        if model not in MODELS:
            raise ValueError(f"no network called {model}; choose from: {' / '.join(MODELS)}")
        self.model = model
        self._rows: dict[str, np.ndarray] = {}

    def encode(self, key: str) -> np.ndarray:
        row = self._rows.get(key)
        if row is None:
            row = self._rows[key] = np.array([card(key[0:2]), card(key[2:4]), float(key.endswith("p"))],
                                             dtype=np.float32)
        return row

    def network(self, outputs: int, width: int) -> nn.Module:
        return Cards(outputs, width) if self.model == "cards" else Flat(outputs, width)


# ---- Yardstick ----

class Yardstick:
    """Exploitability for the real-card version, computed exactly, no sampling.

    A strategy is two columns of 1326 numbers: push[i] = how often the small blind goes all-in with hand i, call[j] = how often the big blind calls with hand j.
    Lay the 1326 × 1326 "I hold i, they hold j" combinations out as a big table (cells sharing a card do not count); the best exploiter picks, for each hand, whichever action earns more.
    The unit is bb, and it is the same quantity as toy/exploit.py's exploitability: when the strategy ignores suits, the two yardsticks read exactly the same (tested).
    """

    def __init__(self, game: PushFold):
        kind = np.array(KIND)
        equity = np.array(game.equity)[kind[:, None], kind[None, :]]   # equity of the row's hand against the column's hand
        held = np.zeros((len(COMBOS), 52))
        for i, (a, b) in enumerate(COMBOS):
            held[i, a] = held[i, b] = 1.0
        self.valid = (held @ held.T == 0).astype(np.float64)           # the two hands share no card
        self.showdown = game.stack * (2 * equity - 1) * self.valid     # how much the row's hand wins on average at showdown
        self.deals = self.valid.sum()                                  # 1326 × 1225

    def best_replies(self, push, call) -> tuple[float, float]:
        """(average win per hand for an opponent in the small blind exploiting call, average win per hand for an opponent in the big blind exploiting push)."""
        push, call = np.asarray(push, dtype=np.float64), np.asarray(call, dtype=np.float64)
        # They sit in the small blind with hand i: all-in, showdown if called, win 1 if not; folding loses 0.5
        shove = self.showdown @ call + self.valid @ (1 - call)
        small = np.maximum(shove, -0.5 * self.valid.sum(1)).sum() / self.deals
        # They sit in the big blind with hand j: when I go all-in, calling means showdown (what I win they lose), folding loses 1; when I fold they collect 0.5
        facing = np.maximum(-(push @ self.showdown), -(push @ self.valid)).sum()
        big = (facing + 0.5 * ((1 - push) @ self.valid).sum()) / self.deals
        return float(small), float(big)

    def exploitability(self, push, call) -> float:
        small, big = self.best_replies(push, call)
        return (small + big) / 2


SPOTS = {**{name + ":": ("f", "p") for name in NAMES}, **{name + ":p": ("f", "c") for name in NAMES}}


def vectors(strategy: Strategy) -> tuple[np.ndarray, np.ndarray]:
    """Real-card strategy table -> the two columns (push, call). Infosets missing from the table (never reached) count as fifty-fifty."""
    push = np.array([strategy.get(name + ":", {}).get("p", 0.5) for name in NAMES])
    call = np.array([strategy.get(name + ":p", {}).get("c", 0.5) for name in NAMES])
    return push, call


def expand(strategy: Strategy) -> tuple[np.ndarray, np.ndarray]:
    """169-class strategy table -> (push, call): every concrete hand in a class plays that class's strategy."""
    push = np.array([strategy[CLASSES[k] + ":"]["p"] for k in KIND])
    call = np.array([strategy[CLASSES[k] + ":p"]["c"] for k in KIND])
    return push, call


def by_class(push, call) -> Strategy:
    """(push, call) -> 169-class strategy table: each class takes the average over the concrete hands in it. Can be drawn directly as a 13×13 chart."""
    kind = np.array(KIND)
    out: Strategy = {}
    for k, name in enumerate(CLASSES):
        p, c = float(np.mean(push[kind == k])), float(np.mean(call[kind == k]))
        out[name + ":"] = {"f": 1 - p, "p": p}
        out[name + ":p"] = {"f": 1 - c, "c": c}
    return out


def spread(values) -> list[float]:
    """Within one class, how much the strategy differs between suits (max minus min), one number per class. All near 0 once "suits don't matter" is learned."""
    kind = np.array(KIND)
    values = np.asarray(values)
    return [float(values[kind == k].max() - values[kind == k].min()) for k in range(len(CLASSES))]


# ---- Command line ----

def suit_report(push, call) -> dict:
    """Did it learn "suits don't matter": how much the strategy differs between hands of one class that differ only in suits."""
    gaps = spread(push) + spread(call)
    return {"mean": float(np.mean(gaps)), "close": float(np.mean([g < 0.05 for g in gaps]))}


def train(stack: float, iterations: int, path, say, model: str = "cards", seed=None,
          traversals: int = 10_000, steps: int = 1000) -> dict:
    import json
    import time

    from ..toy.base import uniform
    from ..toy.mccfr import MCCFR
    from ..toy.play import _pad
    from .cfr import DeepCFR, parameters

    game = RawPushFold(stack)
    yard = Yardstick(game)
    solver = DeepCFR(game, encoder=CardEncoder(model), traversals=traversals, steps=steps,
                     capacity=1_000_000, seed=seed)
    size = parameters(solver._blank())
    say(f"Training {game.title} with Deep CFR; the network reads the two cards directly ({model}).")
    say(f"Infosets: 1326 two-card hands × 2 seats = 2652, not merged into 169 classes. Network: {size} parameters.")
    say(f"{iterations} iterations, {traversals} traversals per player per iteration. Exploitability is in bb; "
        f"random play is {yard.exploitability(np.full(1326, 0.5), np.full(1326, 0.5)):.3f}.")
    say()
    say(f"  {_pad('Iter', 6)}{_pad('Traversals', 12)}{_pad('Time', 10)}{_pad('Exploitability', 16)}"
        f"{_pad('SB pushes', 11)}{_pad('BB calls', 10)}Suit gap within a class")
    marks = sorted({max(1, iterations // 10), max(1, iterations // 3), iterations})
    spent = 0.0
    history = []
    for mark in marks:
        started = time.perf_counter()
        solver.run(mark - solver.iterations)
        spent += time.perf_counter() - started
        push, call = vectors(solver.ask(solver.average_net(), SPOTS))
        history.append([mark, yard.exploitability(push, call), mark * traversals, spent])
        say(f"  {mark:<6}{mark * traversals:<12}{_pad(f'{spent:.1f} s', 10)}{history[-1][1]:<16.4f}"
            f"{_pad(f'{push.mean():.1%}', 10)}{_pad(f'{call.mean():.1%}', 10)}{suit_report(push, call)['mean']:.1%}")

    # For comparison: two tables, same number of traversals. One on real cards (2652 cells, each learned on its own), one on the hand-merged 169 classes (338 cells)
    say()
    say("For comparison: tabular sampled CFR, same number of traversals.")
    say(f"  {_pad('Traversals', 12)}{_pad('Real cards, 2652 cells', 24)}{_pad('169 classes, 338 cells', 24)}Suit gap in the real-card table")
    classes = PushFold(stack)  # the game hand-merged into 169 classes
    raw_table, class_table = MCCFR(game, seed), MCCFR(classes, seed)
    references = []
    for mark in marks:
        walks = mark * traversals
        raw_table.run(walks - raw_table.iterations)
        class_table.run(walks - class_table.iterations)
        raw = vectors(raw_table.average())
        row = [walks, yard.exploitability(*raw),
               yard.exploitability(*expand({**uniform(classes), **class_table.average()})), suit_report(*raw)["mean"]]
        references.append(row)
        say(f"  {walks:<12}{row[1]:<24.4f}{row[2]:<24.4f}{row[3]:.1%}")

    saved = {"game": "pushfold", "algo": "deep", "model": model, "stack": stack, "iterations": iterations,
             "traversals": traversals, "steps": steps, "exploitability": history[-1][1], "history": history,
             "seconds": spent, "parameters": size, "references": references,
             "raw": {"push": [round(float(v), 4) for v in push], "call": [round(float(v), 4) for v in call]},
             "strategy": by_class(push, call)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    say()
    say(f"Training took {spent:.1f} s. The learned strategy was saved to {path}")
    flags = (f" --stack {stack:g}" if stack != 10 else "") + (f" --model {model}" if model != "cards" else "")
    say(f"See what it learned: pnpm poker:deep pushfold{flags}")
    return saved


def show(saved: dict, say, other: dict | None = None) -> None:
    from ..toy import play

    pad = play._pad
    game = PushFold(saved["stack"])
    push, call = np.array(saved["raw"]["push"]), np.array(saved["raw"]["call"])
    walks, raw_table, class_table, raw_gap = saved["references"][-1]
    report = suit_report(push, call)
    say(f"{game.title}: the network reads the two real cards (1326 hands × 2 seats = 2652 infosets); nobody told it about the 169 classes.")
    say(f"With the same {walks} traversals, exploitability (in bb, lower is better):")
    say()
    say(f"  {pad('', 50)}{pad('Exploitability', 16)}Average strategy gap between suits within a class")
    rows = [(f"Network {saved['model']} ({saved['parameters']} parameters)", saved["exploitability"], report["mean"])]
    if other and other["references"][-1][0] == walks:
        gap = suit_report(np.array(other["raw"]["push"]), np.array(other["raw"]["call"]))["mean"]
        rows.append((f"Network {other['model']} ({other['parameters']} parameters)", other["exploitability"], gap))
    rows += [("Table, real cards: 2652 cells, each on its own", raw_table, raw_gap), ("Table, hand-merged into 169 classes (338 cells)", class_table, 0.0)]
    for label, cost, gap in rows:
        say(f"  {pad(label, 50)}{cost:<16.4f}{gap:.1%}")
    say()
    say(f"Did it learn \"suits don't matter\": in {report['close']:.0%} of the 169 classes × 2 seats, hands differing only in suits play within 5% of each other.")
    say("Actual numbers for a few classes (every suit combination in the class, probability of going all-in):")
    for name in ("AKs", "72o", "Q5s", "Q5o"):
        mine = [push[i] for i, k in enumerate(KIND) if CLASSES[k] == name]
        say(f"  {pad(name, 5)}{len(mine):>2} combos: {' '.join(f'{v:.0%}' for v in mine)}")
    say("  The gap between suited (Q5s) and offsuit (Q5o) is something it learned by itself; classes with a large gap inside are all borderline hands where all-in and fold are about equally good.")
    say()
    say("Averaging the hands of each class into a 13×13 chart gives the same kind of chart as Phase 3 and the published answer:")
    play._pushfold_show(game, saved["strategy"], say)
    say()
    say("Training history:")
    say(f"  {pad('Traversals', 12)}{pad('Network', 10)}{pad('Table, real cards', 20)}Table, 169 classes")
    for (_, cost, walks, _), (_, raw_cost, class_cost, _) in zip(saved["history"], saved["references"]):
        say(f"  {walks:<12}{cost:<10.4f}{raw_cost:<20.4f}{class_cost:.4f}")


def main(argv=None, out=None) -> None:
    import argparse
    import json
    import sys
    from pathlib import Path

    from ..toy import play

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep pushfold", description="Push/fold: the network reads the two real cards")
    parser.add_argument("--train", nargs="?", const=30, type=int, metavar="ITERATIONS", help="train and save the strategy (default 30 iterations)")
    parser.add_argument("--model", choices=MODELS, default="cards",
                        help="how the network reads cards: cards = rank vector + suit vector per card (default), flat = 52 cells of 0/1")
    parser.add_argument("--stack", type=float, default=10, metavar="BB", help="how many bb each player has (default 10)")
    parser.add_argument("--traversals", type=int, default=10_000, metavar="N", help="traversals per iteration, per player")
    parser.add_argument("--steps", type=int, default=1000, metavar="STEPS", help="steps per regret-network training")
    parser.add_argument("--strategy-file", help="where the strategy is saved (default data/strategies/pushfold<bb>-deep.json)")
    parser.add_argument("--seed", type=int, help="fix the random seed")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    if args.stack <= 1:
        parser.error("--stack must be more than 1 bb")

    def default(model: str) -> Path:
        return play._default_dir() / f"pushfold{args.stack:g}-deep{'' if model == 'cards' else '-' + model}.json"

    path = Path(args.strategy_file) if args.strategy_file else default(args.model)
    if args.train is not None:
        if min(args.train, args.traversals, args.steps) < 1:
            parser.error("iterations, traversals and training steps must each be at least 1")
        torch.set_num_threads(1)  # the network is tiny; more threads only slow it down
        train(args.stack, args.train, path, say, args.model, args.seed, args.traversals, args.steps)
        return
    flags = (f" --stack {args.stack:g}" if args.stack != 10 else "") + (f" --model {args.model}" if args.model != "cards" else "")
    if not path.exists():
        parser.error(f"No trained strategy yet ({path}). Run first: pnpm poker:deep pushfold --train{flags}")
    other = default("flat" if args.model == "cards" else "cards")
    show(json.loads(path.read_text(encoding="utf-8")), say,
         json.loads(other.read_text(encoding="utf-8")) if not args.strategy_file and other.exists() else None)
