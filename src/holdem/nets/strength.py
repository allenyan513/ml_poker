"""Phase 4, step 1: the first neural network, guessing hand strength from the cards.

This step has nothing to do with CFR; it is only for learning the PyTorch basics: data, network, loss, training loop, validating on unseen data.

The task: given two hole cards and 3-5 board cards, guess hand strength (equity against one random opponent, the number abstraction.strength computes).
The samples are ready-made: each deal in the deal pool has two players and three streets, so 400,000 deals = 2.4 million "cards → hand strength" samples.
The last 10% of the deals are not seen in training and are kept for the exam: on unseen cards, how far the guess is from the answer on average (the "average error").

Two ways of handing the cards to the network, compared:

- flat: 104 cells of 0/1. The first 52 mark which two hole cards, the last 52 mark the board. The network must find out by itself that "A♠ and A♥ have the same rank".
- cards: each card gets a learnable vector = the card's vector + its rank's vector + its suit's vector.
  Rank and suit vectors are shared by all cards, which tells the network up front that "cards have ranks and suits". Hole cards, flop, and turn plus river are each summed, then passed to the later layers.

    uv run --group ml net                     # trained models: training curve, error per street, a few example hands
    uv run --group ml net --train             # train cards (24 passes over the data, about 2 minutes)
    uv run --group ml net --train 12 --model flat
    uv run --group ml net --hand "9h 8h" "7h 6h 2c"    # one hand: the network's guess next to the computed value
    uv run --group ml net --truth             # how accurate the answers themselves are: compared with exact strength from 20,000 samples
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn

from ..blueprint.abstraction import SAMPLES, Pool, default_pool_path, strength
from ..cards import cards as parse_cards
from ..cards import pretty

NONE = 52                       # "this card has not been dealt yet": pads the board when it has fewer than 5 cards
STREETS = ("Flop", "Turn", "River")
HELD = 0.1                      # share of deals held out for the exam
MODELS = ("flat", "cards")
LABELS = {"flat": "flat (104 cells of 0/1)", "cards": "cards (one vector per card)"}


def encode(hole, board) -> list[int]:
    """One hand → 7 numbers: 2 hole cards + 5 board positions (52 for cards not dealt)."""
    return list(hole) + list(board) + [NONE] * (5 - len(board))


def examples(pool: Pool, lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deals lo to hi of the deal pool → (x, y). Each deal gives 6 samples: two players × three streets.
    x is an N×7 integer table (one hand per row, in encode's format), y is N hand strengths between 0 and 1."""
    n = hi - lo
    deals = torch.frombuffer(bytearray(pool.cards[9 * lo:9 * hi]), dtype=torch.uint8).view(n, 9).long()
    values = torch.tensor(pool.values[6 * lo:6 * hi].tolist(), dtype=torch.float32).view(n, 6) / 10000
    xs, ys = [], []
    for street in range(3):
        for seat in (0, 1):
            x = torch.full((n, 7), NONE, dtype=torch.long)
            x[:, :2] = deals[:, 2 * seat:2 * seat + 2]
            x[:, 2:5 + street] = deals[:, 4:7 + street]
            xs.append(x)
            ys.append(values[:, 3 * seat + street])
    return torch.cat(xs), torch.cat(ys)


class Data:
    """Samples for training and samples for the exam. Split by deal: the six samples of one deal never end up half on each side."""

    def __init__(self, pool: Pool, held: float = HELD):
        cut = int(pool.n * (1 - held))
        self.train = examples(pool, 0, cut)
        self.test = examples(pool, cut, pool.n)
        self.samples = pool.samples


class Flat(nn.Module):
    """104 cells of 0/1 → two layers of 256 neurons each → 1 number."""

    def __init__(self, width: int = 256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(104, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hot = torch.zeros(len(x), 2 * 53)
        hot.scatter_(1, x[:, :2], 1.0)                      # hole cards: mark 1 in their own 53 cells
        hot.scatter_(1, x[:, 2:] + 53, 1.0)                 # board: mark 1 in the last 53 cells (cell 53 = not dealt, dropped below)
        hot = torch.cat([hot[:, :52], hot[:, 53:105]], 1)
        return torch.sigmoid(self.layers(hot)).squeeze(1)   # sigmoid squeezes any number into 0-1


class CardNet(nn.Module):
    """Each card first becomes a 64-dim vector, the three groups of cards are each summed (3×64 numbers) → three layers of 256 neurons each → 1 number."""

    def __init__(self, dim: int = 64, width: int = 256):
        super().__init__()
        self.card = nn.Embedding(53, dim, padding_idx=NONE)      # one vector per card for 52 cards; "not dealt" is always 0
        self.rank = nn.Embedding(14, dim, padding_idx=13)        # one per rank for 13 ranks, shared by all cards of that rank
        self.suit = nn.Embedding(5, dim, padding_idx=4)          # one per suit for 4 suits
        self.layers = nn.Sequential(
            nn.Linear(3 * dim, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        missing = x == NONE
        rank = torch.where(missing, 13, x >> 2)
        suit = torch.where(missing, 4, x & 3)
        v = self.card(x) + self.rank(rank) + self.suit(suit)     # N×7×64: one vector per card
        groups = [v[:, :2].sum(1), v[:, 2:5].sum(1), v[:, 5:].sum(1)]   # hole cards, flop, turn plus river
        return torch.sigmoid(self.layers(torch.cat(groups, 1))).squeeze(1)


def make(name: str) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"no such model: {name} (choose from {', '.join(MODELS)})")
    return Flat() if name == "flat" else CardNet()


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def predict(model: nn.Module, x: torch.Tensor, batch: int = 65536) -> torch.Tensor:
    """Compute only, no learning: no gradients, done in batches."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def measure(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    """Average error: how far the guess is from the answer (absolute value, averaged). One per street, plus the overall one."""
    miss = (predict(model, x) - y).abs()
    street = (x[:, 2:] != NONE).sum(1) - 3
    out = {"all": miss.mean().item()}
    for s in range(3):
        out[STREETS[s]] = miss[street == s].mean().item()
    return out


def fit(model: nn.Module, data: Data, epochs: int = 24, batch: int = 4096, lr: float = 1e-3,
        seed: int = 1, say=None) -> list[dict]:
    """The training loop. One pass (epoch) = going through all training samples once, batch at a time:
    guess → compute how far off (the loss) → compute which way each parameter should move (the gradient) → move a small step. After every pass, one exam on the held-out samples."""
    torch.manual_seed(seed)
    x, y = data.train
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x))                          # reshuffle every pass
        total = 0.0
        for i in range(0, len(x), batch):
            pick = order[i:i + batch]
            miss = model(x[pick]) - y[pick]
            loss = (miss ** 2).mean()                           # loss: the squared difference, averaged
            optimizer.zero_grad()
            loss.backward()                                     # gradient: each parameter's effect on the loss
            optimizer.step()                                    # move a small step in the direction that lowers the loss
            total += miss.detach().abs().sum().item()
        row = {"epoch": epoch, "seconds": round(time.perf_counter() - start, 1),
               "train": total / len(x), "test": measure(model, *data.test)}
        history.append(row)
        if say:
            t = row["test"]
            say(f"  Epoch {epoch:>2}  {row['seconds']:>5.0f} s   training avg error {row['train'] * 100:5.2f}   "
                f"exam avg error {t['all'] * 100:5.2f}  (flop {t['Flop'] * 100:.2f}  turn {t['Turn'] * 100:.2f}  river {t['River'] * 100:.2f})")
    return history


def guess(model: nn.Module, hole, board) -> float:
    return predict(model, torch.tensor([encode(hole, board)])).item()


def default_dir() -> Path:
    return default_pool_path().parent / "models"


def model_path(name: str, folder: Path | None = None) -> Path:
    return (folder or default_dir()) / "nets" / f"strength-{name}.pt"


def save(model: nn.Module, name: str, history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "state": model.state_dict(), "history": history}, path)


def load(path: Path) -> tuple[nn.Module, list[dict]]:
    if not path.exists():
        raise FileNotFoundError(f"No trained model yet: {path} (run uv run --group ml net --train first)")
    blob = torch.load(path, weights_only=True)
    model = make(blob["name"])
    model.load_state_dict(blob["state"])
    return model, blob["history"]


def truth(model: nn.Module, data: Data, n: int = 300, samples: int = 20000, workers: int | None = None) -> dict:
    """Flop and turn answers are estimated from 500 samples, so they are inexact themselves. Pick n exam samples, compute a far more exact strength from samples samples,
    and see how far two things are from it: the answer in the deal pool, and the network's guess."""
    import multiprocessing

    x, y = data.test
    street = (x[:, 2:] != NONE).sum(1) - 3
    index = torch.nonzero(street < 2).squeeze(1)
    index = index[torch.randperm(len(index), generator=torch.Generator().manual_seed(7))[:n]]
    hands = [[c for c in row if c != NONE] for row in x[index].tolist()]
    jobs = [(h[:2], h[2:], samples) for h in hands]
    if workers == 1:
        exact = [strength(*job) for job in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as p:
            exact = p.starmap(strength, jobs)
    exact = torch.tensor(exact, dtype=torch.float32)
    return {"n": len(index), "samples": samples,
            "label": (y[index] - exact).abs().mean().item(),
            "net": (predict(model, x[index]) - exact).abs().mean().item()}


SPOTS = (("As Ad", "Kh 7c 2d"), ("As Ad", "Kh 7c 2d 9s 4h"), ("9h 8h", "7h 6h 2c"), ("9h 8h", "7h 6h 2c Ks Ad"),
         ("Ah Kh", "Qh 7h 2c"), ("7c 2d", "Ah Ks Qd"), ("Qs Qd", "Qh 8c 8d"), ("6s 5s", "Ah Kd 9c 4s 3s"))


def show(say, folder: Path | None = None) -> None:
    found = [(name, *load(model_path(name, folder))) for name in MODELS if model_path(name, folder).exists()]
    if not found:
        say("No trained model yet. Run first: uv run --group ml net --train")
        return
    say("Guessing hand strength from the cards: on unseen cards, how many points the guess is off on average (100 points = equity from 0 to 1)")
    say()
    say(f"  {'Model':<30}{'Parameters':>12}{'Epochs':>9}{'All':>9}{'Flop':>9}{'Turn':>9}{'River':>9}")
    for name, model, history in found:
        last = history[-1]
        t = last["test"]
        say(f"  {LABELS[name]:<30}{parameters(model):>12,}{len(history):>9}{t['all'] * 100:>9.2f}"
            f"{t['Flop'] * 100:>9.2f}{t['Turn'] * 100:>9.2f}{t['River'] * 100:>9.2f}")
    say()
    say("  Learning nothing and always guessing the mean (about 50%) gives an average error of 21 points.")
    say(f"  Flop and turn answers are estimated from {SAMPLES} samples and carry about 1.7 points of error themselves, so these two streets can never reach 0; river answers are exact.")
    say()
    say("Training curve (exam average error after each pass over the data, in points)")
    for name, _, history in found:
        marks = [h for h in history if h["epoch"] in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32) or h is history[-1]]
        say(f"  {name:<6}" + "  ".join(f"epoch {h['epoch']}: {h['test']['all'] * 100:.2f}" for h in marks))
    say()
    say("A few hands: computed vs the network's guess")
    say(f"  {'Hole':<12}{'Board':<23}{'Computed':>8}" + "".join(f"{name:>8}" for name, _, _ in found))
    for hole_text, board_text in SPOTS:
        hole, board = parse_cards(hole_text), parse_cards(board_text)
        line = f"  {' '.join(pretty(c) for c in hole):<12}{' '.join(pretty(c) for c in board):<25}{strength(hole, board) * 100:>5.1f}%"
        say(line + "".join(f"{guess(model, hole, board) * 100:>7.1f}%" for _, model, _ in found))


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="net", description="The first neural network: guessing hand strength from the cards")
    p.add_argument("--train", nargs="?", const=24, type=int, metavar="EPOCHS", help="train (default 24 passes over the data)")
    p.add_argument("--model", default="cards", choices=MODELS, help="how the cards are handed to the network (default cards)")
    p.add_argument("--hand", nargs=2, metavar=("HOLE", "BOARD"), help='one hand, e.g. --hand "9h 8h" "7h 6h 2c"')
    p.add_argument("--truth", nargs="?", const=300, type=int, metavar="HANDS", help="compare with exact strength from 20,000 samples (default 300 hands)")
    p.add_argument("--pool", type=Path, default=None, help="deal pool file (default data/deal_pool.bin)")
    p.add_argument("--dir", type=Path, default=None, help="where models are saved (default data/models/)")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    out = out or sys.stdout

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    def data() -> Data:
        path = args.pool or default_pool_path()
        if not path.exists():
            raise SystemExit(f"No deal pool: {path} (run uv run buckets --build 400000 first)")
        return Data(Pool.load(path))

    path = model_path(args.model, args.dir)
    if args.train:
        d = data()
        torch.manual_seed(args.seed)
        model = make(args.model)
        say(f"Training {LABELS[args.model]}: {parameters(model):,} parameters, {len(d.train[1]):,} samples, "
            f"plus {len(d.test[1]):,} held out for the exam")
        say("  Unit: points (1 point = 0.01 of equity)")
        history = fit(model, d, args.train, seed=args.seed, say=say)
        save(model, args.model, history, path)
        say(f"Saved to {path}")
    elif args.hand:
        hole, board = parse_cards(args.hand[0]), parse_cards(args.hand[1])
        if len(hole) != 2 or not 3 <= len(board) <= 5 or len(set(hole + board)) != len(hole + board):
            raise SystemExit("need 2 hole cards and 3-5 board cards, with no repeated card")
        model, _ = load(path)
        say(f"{' '.join(pretty(c) for c in hole)} | {' '.join(pretty(c) for c in board)}")
        say(f"  Computed hand strength {strength(hole, board) * 100:.1f}%    network ({args.model}) guesses {guess(model, hole, board) * 100:.1f}%")
    elif args.truth:
        model, _ = load(path)
        r = truth(model, data(), args.truth)
        say(f"{r['n']} flop and turn exam samples, compared with exact strength from {r['samples']:,} samples (in points)")
        say(f"  The deal pool's answer ({SAMPLES} samples) is off by {r['label'] * 100:.2f} on average")
        say(f"  The network's ({args.model}) guess is off by {r['net'] * 100:.2f} on average")
    else:
        show(say, args.dir)


if __name__ == "__main__":
    main()
