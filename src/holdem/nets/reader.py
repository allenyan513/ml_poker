"""The network every neural AI in this project shares: it reads the cards, reads a row of numbers about the betting, and gives one number per action.

    CardReader   7 card ids -> numbers describing "what is in hand and on the board"
    HoldemNet    CardReader + a short part for the betting numbers + two layers together
    train_reader teach the card-reading half first, on the quiz of strength.py (guess hand strength from the cards);
                 the result is saved to data/models/nets/reader.pt and loaded frozen by every network built later

Used by Deep CFR (deepcfr/), the clone of professionals (clone/train.py) and reinforcement learning (rl/train.py).
Why card reading is taught first, and the numbers: docs/phase-4-deep-cfr.md, step 4.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .. import preflop
from ..preflop import INDEX, hand_class

NONE = 52            # "this card has not been dealt yet"
CARD_SLOTS = 7       # 2 hole cards + 5 board cards


class CardReader(nn.Module):
    """7 card ids -> a string of numbers describing "what is in hand and on the board" (the front half of step 1's CardNet).

    Each card's vector = the card + its rank + its suit (rank and suit vectors are shared by all cards).
    The four groups (hole cards, flop, turn, river) are each summed (order within a group does not matter).
    """

    def __init__(self, dim: int = 32):
        super().__init__()
        self.card = nn.Embedding(53, dim, padding_idx=NONE)     # "not dealt" is always 0
        self.rank = nn.Embedding(14, dim, padding_idx=13)
        self.suit = nn.Embedding(5, dim, padding_idx=4)
        self.out = 4 * dim

    def forward(self, cards: torch.Tensor) -> torch.Tensor:
        missing = cards == NONE
        rank = torch.where(missing, 13, cards >> 2)
        suit = torch.where(missing, 4, cards & 3)
        v = self.card(cards) + self.rank(rank) + self.suit(suit)                     # [rows, 7 cards, dim]
        return torch.cat([v[:, :2].sum(1), v[:, 2:5].sum(1), v[:, 5], v[:, 6]], 1)   # hole cards, flop, turn, river


class HoldemNet(nn.Module):
    """A row of numbers -> one number per action. Cards and bets each go through a short part, then two layers together.

    The card-reading part (cards + seen) can be pre-trained (reader, see train_reader): once loaded it is frozen and training leaves it alone.
    Size: `width` is the card-reading part's (fixed by the reader when one is loaded); `trunk` is the width of the
    betting part and of the layers after the two are joined (default: the same as width), `depth` how many such layers.
    """

    def __init__(self, outputs: int, bets: int, width: int = 128, dim: int = 32, reader: dict | None = None,
                 trunk: int | None = None, depth: int = 2):
        super().__init__()
        trunk = trunk or width
        self.size = {"width": width, "dim": dim, "trunk": trunk, "depth": depth}      # what a file must keep to rebuild it
        self.inputs = bets                                                            # ... and how many numbers follow the cards
        self.cards = CardReader(dim)
        self.seen = nn.Sequential(nn.Linear(self.cards.out, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        if reader:
            self.cards.load_state_dict(reader["cards"])
            self.seen.load_state_dict(reader["seen"])
            for part in (*self.cards.parameters(), *self.seen.parameters()):
                part.requires_grad_(False)
        self.bets = nn.Sequential(nn.Linear(bets, trunk), nn.ReLU())
        layers = [nn.Linear(width + trunk, trunk), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(trunk, trunk), nn.ReLU()]
        self.both = nn.Sequential(*layers, nn.Linear(trunk, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seen = self.seen(self.cards(x[:, :CARD_SLOTS].long()))
        return self.both(torch.cat([seen, self.bets(x[:, CARD_SLOTS:])], 1))


def sized(saved: dict) -> dict:
    """The size arguments of HoldemNet from what a model file kept (older files only have width and dim)."""
    return {"width": saved["width"], "dim": saved["dim"], "trunk": saved.get("trunk"), "depth": saved.get("depth", 2)}


# ---- Teach card reading first (pre-training) ----

def reader_path(folder: Path | None = None) -> Path:
    from .strength import default_dir
    return (folder or default_dir()) / "nets" / "reader.pt"


def train_reader(pool, steps: int = 10_000, dim: int = 32, width: int = 128, batch: int = 2048, seed: int = 1) -> dict:
    """Teach card reading first: attach a temporary output to the card-reading half (CardReader + two layers) and train on step 1's quiz, "guess hand strength from the cards".

    Afterwards the temporary output is thrown away and the front half is kept: it outputs width numbers describing "how good this hand is", much richer than a single strength number.
    Samples come from the deal pool (flop, turn, river). Preflop has no board and is not in the pool, so 1326 hands from the preflop equity table are added, one eighth of every batch.
    """
    from .. import preflop
    from .strength import Data

    data = Data(pool)
    x, y = data.train
    equity, ways = preflop.load()
    against_any = [sum(e * w for e, w in zip(row, count)) / sum(count) for row, count in zip(equity, ways)]
    pairs = [(a, b) for a in range(52) for b in range(a)]
    early = torch.full((len(pairs), CARD_SLOTS), NONE, dtype=torch.long)
    early[:, :2] = torch.tensor(pairs)
    early_y = torch.tensor([against_any[INDEX[hand_class(a, b)]] for a, b in pairs], dtype=torch.float32)

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    cards = CardReader(dim)
    seen = nn.Sequential(nn.Linear(cards.out, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
    net = nn.Sequential(cards, seen, nn.Linear(width, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    slower = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.02, steps)
    few = batch // 8
    for _ in range(steps):
        pick = torch.randint(0, len(x), (batch - few,), generator=generator)
        more = torch.randint(0, len(early), (few,), generator=generator)
        guess = torch.sigmoid(net(torch.cat([x[pick], early[more]])).squeeze(1))
        loss = ((guess - torch.cat([y[pick], early_y[more]])) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        slower.step()
    net.eval()
    with torch.no_grad():   # the exam: held-out deals never seen, and all preflop hands
        late = (torch.sigmoid(net(data.test[0]).squeeze(1)) - data.test[1]).abs().mean().item()
        before = (torch.sigmoid(net(early).squeeze(1)) - early_y).abs().mean().item()
    return {"dim": dim, "width": width, "steps": steps, "cards": cards.state_dict(), "seen": seen.state_dict(),
            "error": {"postflop": late, "preflop": before}}


def save_reader(reader: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reader, path)


def load_reader(path: Path | None = None) -> dict | None:
    """Load the pre-trained card reader. Returns None if the file is missing (then everything is learned from scratch)."""
    path = path or reader_path()
    return torch.load(path, weights_only=True) if path.exists() else None
