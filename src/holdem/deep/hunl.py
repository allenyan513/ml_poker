"""Phase 4, step 4: turn one hold'em infoset into a row of numbers the network can read, and measure how fast training will be.

The game is still the scaled-down heads-up hold'em of hunl.py (real cards, a few fixed bet sizes), but cards in the infoset are no longer bucketed:
every visible card is written in as is, e.g. "AsKd7h6h2c:pc/xh" = holding A♠K♦, flop 7♥6♥2♣,
preflop the small blind raised pot and the big blind called, on the flop the big blind checked and the small blind bet half pot, and now the big blind is to act.

There is an astronomical number of such infosets (about 10^15 for hp/3); no table can hold them, so they go to a network. The row has two parts:

    Cards  7 ids: 2 hole cards + 5 board positions, 52 for cards not dealt yet (the step 1 format).
           Turning ids into vectors is the network's job: each card = the card's vector + its rank's vector + its suit's vector,
           summed separately for hole cards, flop, turn and river. Step 3's "compare every pair" was tried here and did not help (numbers in docs/phase-4-deep-cfr.md).
    Bets   the action string split by position into 0/1 (step 2's method: which action is the n-th on which street), losing nothing;
           plus a few ready-made numbers: which street, which seat, pot size, what fraction of the pot a call costs, how much stack is left.

Two things this step measured (numbers in docs/phase-4-deep-cfr.md):

1. Asking the network takes tens of microseconds, dozens of times a table lookup, and one traversal asks dozens of times. The fix is batching (DeepCFR's batched=True):
   many traversals go down together, each level gathers the infosets to ask about into one batch and asks once.
2. Deep CFR trains the regret network from scratch every iteration, and "reading 7 cards" alone takes long to learn, longer still from few, noisy regret samples.
   The fix is to teach card reading first (train_reader): train the card-reading half of the network on step 1's quiz (guess hand strength from the cards), save it,
   and let every iteration's new network use that half as is (frozen), learning from scratch only "how to play once the cards are understood".

    uv run --group ml deep holdem                         # how one infoset becomes a row of numbers; how big the network is
    uv run --group ml deep holdem --spot "As Kd" "7h 6h 2c" pc/xp
    uv run --group ml deep holdem --reader                # teach card reading first (about 20 s), saved to data/models/reader.pt
    uv run --group ml deep holdem --speed                 # how long sampling and training take; one-at-a-time vs batched asking
    uv run --group ml deep holdem --try 30                # a small 30-iteration trial run, then 10,000 hands each vs random play and the tabular AI
    uv run --group ml deep holdem --try 30 --scratch      # for comparison: no pre-trained card reader, learn everything from scratch
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..betting import ACTION_NAMES, STREET_NAMES, Rules, Tree
from ..cards import card, code, pretty
from ..hunl import SHOWN, HeadsUp, describe_rules
from ..preflop import INDEX, hand_class

NONE = 52            # "this card has not been dealt yet"
CARD_SLOTS = 7       # 2 hole cards + 5 board cards
_CODE = {code(c): c for c in range(52)}


def raw_cards(hole, board) -> str:
    """No buckets: every visible card goes into the infoset. Higher hole card first, board cards in the order dealt."""
    a, b = hole
    if a < b:
        a, b = b, a
    return code(a) + code(b) + "".join(code(c) for c in board)


def raw_game(rules: Rules = Rules()) -> HeadsUp:
    game = HeadsUp(rules, cards=raw_cards)
    game.title += ", cards not bucketed"
    return game


class StateEncoder:
    """Infoset "AsKd7h6h2c:pc/xh" -> a row of numbers: 7 card ids, then the betting part.

    Same interface as the encoders of the previous two steps (encode / width / actions / network). The betting part
    depends only on the action string, and the same string is reached many times (with different cards), so it is computed once and remembered.
    """

    def __init__(self, rules: Rules = Rules(), width: int = 128, dim: int = 32, reader: dict | None = None):
        if reader:                                                  # pre-trained card reader: the network's size follows it
            width, dim = reader["width"], reader["dim"]
        self.reader = reader
        self.rules = rules
        self.tree = Tree(rules)
        self.actions = ("f", "x", "c", *rules.sizes, "a")          # which action each network output cell is
        self.letters = {a: i for i, a in enumerate(self.actions[1:])}   # letters that can appear in an action string (no infoset after a fold)
        self.per_street = rules.cap + 2                             # most actions on one street before someone has to decide
        self.numbers = 8                                            # 4 cells for "which street" + seat + pot + cost to call + remaining stack
        self.bets = 4 * self.per_street * len(self.letters) + self.numbers
        self.width = CARD_SLOTS + self.bets
        self.hidden, self.dim = width, dim
        self._bets: dict[str, np.ndarray] = {}

    def bet_part(self, history: str) -> np.ndarray:
        part = self._bets.get(history)
        if part is None:
            part = self._bets[history] = np.zeros(self.bets, dtype=np.float32)
            block = len(self.letters)
            for street, done in enumerate(history.split("/")):
                for i, a in enumerate(done):                        # action i on street number street is a
                    part[(street * self.per_street + i) * block + self.letters[a]] = 1.0
            node = self.tree.at(history)
            st, stack = node.state, self.rules.stack
            mine, theirs = (st[1], st[2]) if node.player == 0 else (st[2], st[1])
            owe, pot = theirs - mine, st[1] + st[2]
            tail = part[-self.numbers:]
            tail[node.street] = 1.0
            tail[4] = float(node.player)                            # 0 small blind (acts last postflop), 1 big blind
            tail[5] = math.log(pot / self.rules.bb) / math.log(2 * stack / self.rules.bb)   # pot, log-scaled into 0-1
            tail[6] = owe / (pot + owe)                             # the call as a fraction of the pot after calling (pot odds)
            tail[7] = (stack - mine) / stack                        # how much stack is left
        return part

    def encode(self, key: str) -> np.ndarray:
        seen, _, history = key.partition(":")
        row = np.empty(self.width, dtype=np.float32)
        row[:CARD_SLOTS] = NONE
        for i in range(0, len(seen), 2):
            row[i >> 1] = _CODE[seen[i:i + 2]]
        row[CARD_SLOTS:] = self.bet_part(history)
        return row

    def network(self, outputs: int, width: int | None = None) -> nn.Module:
        return HoldemNet(outputs, self.bets, self.hidden, self.dim, self.reader)

    def describe(self, key: str) -> list[str]:
        """For people: what each part of this row of numbers is."""
        row = self.encode(key)
        seen, _, history = key.partition(":")
        node = self.tree.at(history)
        block, tail = len(self.letters), row[-self.numbers:]
        ids = [int(v) for v in row[:CARD_SLOTS]]
        lines = [f"Cards (7 ids, 52 = not dealt yet): {ids}",
                 "  that is " + " ".join(pretty(c) if c != NONE else "--" for c in ids)]
        letters = "".join(self.letters)
        lines.append(f"Betting (4 streets × {self.per_street} positions per street × {block} actions {letters} = "
                     f"{4 * self.per_street * block} 0/1 cells), cells set to 1:")
        for street, done in enumerate(history.split("/")):
            marks = ", ".join(f"action {i + 1} is {a} ({ACTION_NAMES[a]})" for i, a in enumerate(done)) or "no actions yet"
            lines.append(f"  {STREET_NAMES[street]}: {marks}")
        pot = node.put[0] + node.put[1]
        lines.append(f"Ready-made numbers ({self.numbers}):")
        lines.append(f"  street {[int(v) for v in tail[:4]]} ({STREET_NAMES[node.street]}), "
                     f"seat {int(tail[4])} ({'big blind' if node.player else 'small blind'})")
        lines.append(f"  pot {tail[5]:.3f} ({pot / self.rules.bb:g} bb, log-scaled), "
                     f"cost to call {tail[6]:.3f}, remaining stack {tail[7]:.3f}")
        lines.append(f"{self.width} numbers in total. The network outputs {len(self.actions)} numbers, one per action: "
                     f"{' '.join(self.actions)}; legal here: {' '.join(self.tree.expand(node).actions)}.")
        return lines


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
    """

    def __init__(self, outputs: int, bets: int, width: int = 128, dim: int = 32, reader: dict | None = None):
        super().__init__()
        self.cards = CardReader(dim)
        self.seen = nn.Sequential(nn.Linear(self.cards.out, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        if reader:
            self.cards.load_state_dict(reader["cards"])
            self.seen.load_state_dict(reader["seen"])
            for part in (*self.cards.parameters(), *self.seen.parameters()):
                part.requires_grad_(False)
        self.bets = nn.Sequential(nn.Linear(bets, width), nn.ReLU())
        self.both = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                  nn.Linear(width, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seen = self.seen(self.cards(x[:, :CARD_SLOTS].long()))
        return self.both(torch.cat([seen, self.bets(x[:, CARD_SLOTS:])], 1))


# ---- Teach card reading first ----

def reader_path(folder: Path | None = None) -> Path:
    from .strength import default_dir
    return (folder or default_dir()) / "reader.pt"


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


# ---- Two strategies play each other (one sees real cards, one sees bucketed cards, at the same table) ----

def table_player(strategy: dict):
    """Tabular AI: looks up the bucketed infoset in its table. Returns None for an unseen infoset (play then picks at random)."""
    return lambda game, s: strategy.get(game.infoset(s))


class NetPlayer:
    """Network: sees the real cards, asks the policy network, returns each action's probability."""

    def __init__(self, policy: nn.Module, encoder: StateEncoder):
        self.policy, self.encoder = policy.eval(), encoder
        self.slot = {a: i for i, a in enumerate(encoder.actions)}

    def ask(self, key: str, acts) -> dict[str, float]:
        """How often to play each of the legal actions acts at infoset key (sums to 1)."""
        with torch.no_grad():
            out = self.policy(torch.from_numpy(self.encoder.encode(key))[None])[0]
        return dict(zip(acts, torch.softmax(out[[self.slot[a] for a in acts]], 0).tolist()))

    def __call__(self, game, s) -> dict[str, float]:
        deal, node = s
        p = node.player
        key = raw_cards(deal[2 * p:2 * p + 2], deal[4:4 + SHOWN[node.street]]) + ":" + node.history
        return self.ask(key, game.actions(s))


def play(game, seats, rng: random.Random, deal) -> tuple[float, float]:
    """Two strategies each take a seat and play one hand. If a strategy is None, or cannot answer this infoset, a legal action is picked at random."""
    s = game.next(game.root(), deal)
    while not game.is_over(s):
        player = seats[s[1].player]
        probs = player(game, s) if player else None
        if probs:
            a = rng.choices(list(probs), weights=list(probs.values()))[0]
        else:
            a = rng.choice(game.actions(s))
        s = game.next(s, a)
    return game.payoff(s)


def duel(game, a, b, deals: int, rng: random.Random) -> tuple[float, float]:
    """a against b. Each deal is played twice with seats swapped to cancel card luck. Returns a's average win per hand in bb, and its standard error."""
    root = game.root()
    total = squares = 0.0
    for _ in range(deals):
        deal = game.draw(root, rng)
        won = (play(game, (a, b), rng, deal)[0] + play(game, (b, a), rng, deal)[1]) / 2
        total += won
        squares += won * won
    mean = total / deals
    return mean, math.sqrt(max(0.0, squares / deals - mean * mean) / deals)


# ---- Command line ----

EXAMPLE = ("As Kd", "7h 6h 2c", "pc/xp")   # holding A♠K♦, flop 7♥6♥2♣; preflop raise called, on the flop the big blind checks, the small blind bets pot, big blind to act


def spot_key(encoder: StateEncoder, hole_text: str, board_text: str, history: str) -> str:
    """A hand given on the command line -> the infoset's name. Raises ValueError if the cards or action string are wrong."""
    from ..cards import cards as parse

    hole, board = parse(hole_text), parse(board_text)
    if len(hole) != 2 or len(set(hole + board)) != len(hole) + len(board):
        raise ValueError("need 2 hole cards, and no card may repeat")
    try:
        node = encoder.tree.at(history)
    except KeyError:
        raise ValueError(f"betting scheme {describe_rules(encoder.rules)} has no action string {history!r}") from None
    if node.over:
        raise ValueError(f"the hand is over after action string {history!r}; there is no infoset")
    if len(board) != SHOWN[node.street]:
        raise ValueError(f"action string {history!r} reaches the {STREET_NAMES[node.street].lower()}, which needs {SHOWN[node.street]} board cards, got {len(board)}")
    return raw_cards(hole, board) + ":" + history


def trainable(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def show(rules: Rules, say, spot=EXAMPLE, reader: dict | None = None) -> None:
    from .cfr import parameters

    encoder = StateEncoder(rules, reader=reader)
    key = spot_key(encoder, *spot)
    counts = encoder.tree.count()["decisions"]
    say(f"{raw_game(rules).title}.")
    say(f"There are {sum(counts):,} betting situations; times the visible cards, no table can hold that many infosets, so they go to a network.")
    say()
    say(f"One infoset {key!r} becomes the network's input:")
    for line in encoder.describe(key):
        say("  " + line)
    net = encoder.network(len(encoder.actions))
    say()
    say(f"Network ({parameters(net):,} parameters):")
    say(f"  Cards: a {encoder.dim}-dim vector per card (the card + rank + suit), summed separately for hole cards, flop, turn and river, then two layers of {encoder.hidden}")
    say(f"  Bets: {encoder.bets} numbers, through one layer of {encoder.hidden}")
    say(f"  Both joined, through two more layers of {encoder.hidden}, output {len(encoder.actions)} numbers (each action's regret, or the strategy)")
    with torch.no_grad():
        out = net(torch.from_numpy(encoder.encode(key))[None])[0].tolist()
    say(f"  Before training, the output at this infoset is {' '.join(f'{a} {v:+.2f}' for a, v in zip(encoder.actions, out))} (random, meaningless)")
    say()
    if reader:
        say(f"The card-reading part is pre-trained (guessing hand strength from cards, {reader['steps']} steps; off by "
            f"{100 * reader['error']['postflop']:.2f} points on average on unseen cards). It is frozen,")
        say(f"so only {trainable(net):,} parameters are trained from scratch each iteration.")
    else:
        say("There is no pre-trained card reader yet, so every iteration learns card reading from scratch (slow, and it learns poorly). Run first: pnpm poker:deep holdem --reader")


def _per(seconds: float, count: int) -> float:
    return 1e6 * seconds / max(count, 1)


def speed(rules: Rules, say, seed: int = 1, quick: bool = False, reader: dict | None = None) -> dict:
    """How fast sampling and training are: asking the network one at a time, batched, and the table version; time per training step; where an iteration's time goes.

    quick=True is for tests only: a very rough measurement, with no comparison to the table version.
    """
    import time

    from ..abstraction import Abstracted, Pool, default_pool_path
    from ..toy.mccfr import MCCFR
    from .cfr import DeepCFR, fit

    game, encoder = raw_game(rules), StateEncoder(rules, reader=reader)
    few = 10 if quick else 1   # in tests, just a few of each
    solver = DeepCFR(game, encoder=encoder, traversals=2000 // few, steps=300 // few, capacity=200_000,
                     seed=seed, batched=True)
    solver.run(1)   # one iteration first, so both regret networks exist (iteration 1 has no network yet and plays uniformly)
    say(f"{game.title}.")
    say("Both players' regret networks exist (one iteration was run first); three ways of walking are compared on the same pair of networks:")
    say()
    say(f"  {'Method':<24}{'per traversal':>14}{'traversals/s':>14}{'states/traversal':>18}{'per state':>12}")
    result = {}

    def line(label: str, name: str, seconds: float, walks: int, nodes: int) -> None:
        result[name] = _per(seconds, nodes)   # microseconds per state
        say(f"  {label}{_per(seconds, walks):>11.0f} µs{walks / seconds:>14,.0f}{nodes / walks:>18.0f}"
            f"{_per(seconds, nodes):>9.1f} µs")

    before, started = solver.nodes, time.perf_counter()
    for me in (0, 1):
        for _ in range(300 // few):
            solver._walk(game.root(), me, 2)
        solver._now = {}
    line("Network, one at a time  ", "single", time.perf_counter() - started, 600 // few, solver.nodes - before)
    before, started = solver.nodes, time.perf_counter()
    for me in (0, 1):
        for _ in range(3):
            solver._sweep(me, 2, 1000 // few)
    line("Network, batched        ", "batched", time.perf_counter() - started, 6000 // few, solver.nodes - before)
    if default_pool_path().exists() and not quick:
        table = MCCFR(Abstracted(rules, 10, Pool.load(default_pool_path())), seed)
        table.run(2000)
        before, started = table.nodes, time.perf_counter()
        table.run(5000)
        line("Table (10 card buckets) ", "table", time.perf_counter() - started, 10000, table.nodes - before)
    say('  (States per traversal depend on the current strategy: the more random the play, the deeper it goes, so the three rows differ; read the "per state" column.)')

    memory = solver.regrets[0]
    started = time.perf_counter()
    fit(solver._blank(), memory, 300 // few, solver.batch, solver.lr, solver.generator)
    step = (time.perf_counter() - started) / (300 // few)
    row = torch.from_numpy(memory.x[:1].copy())
    net = solver.nets[0]
    with torch.no_grad():
        started = time.perf_counter()
        for _ in range(2000 // few):
            net(row)
        one = (time.perf_counter() - started) / (2000 // few)
        many = row.repeat(1000, 1)
        started = time.perf_counter()
        for _ in range(20):
            net(many)
        thousand = (time.perf_counter() - started) / 20
    result.update(step=step, one=one, thousand=thousand)
    say()
    say(f"Asking the network: 1 infoset at a time {1e6 * one:.0f} µs; 1000 at a time {1e3 * thousand:.1f} ms ({1e3 * thousand:.1f} µs each on average).")
    say(f"Training the network: one step ({solver.batch} samples) {1e3 * step:.1f} ms"
        + (" (the card reader is frozen and not trained)." if reader else " (including learning card reading from scratch)."))
    say()
    if "table" in result:
        say(f"Per state: batched asking is {result['single'] / result['batched']:.1f}x faster than one at a time; "
            f"the table version runs no network and stores no samples, and is another {result['batched'] / result['table']:.1f}x faster.")
    say("For how an iteration's time splits between sampling and training, see the output of --try.")
    return result


def blueprint_for(rules: Rules):
    """The tabular AI for the same betting scheme (shipped with the code, or trained on this machine). Returns None if there is none."""
    from ..agent import SHIPPED
    from ..blueprint import default_dir, load_strategy

    for path in (default_dir(rules, 10) / "strategy.json.gz", SHIPPED):
        if path.exists():
            meta, strategy = load_strategy(path)
            if (meta.get("sizes"), meta.get("cap"), meta.get("k")) == (rules.sizes, rules.cap, 10):
                return meta, strategy
    return None


def try_training(rules: Rules, iterations: int, say, traversals: int = 3000, steps: int = 1000,
                 deals: int = 10000, seed: int = 1, pool=None, reader: dict | None = None, **settings) -> dict:
    """A small trial run: train Deep CFR for a few dozen iterations, then play deals hands each against random play and the tabular AI (each deal twice with seats swapped)."""
    import time

    from ..abstraction import Abstracted, Pool, default_pool_path
    from ..toy.mccfr import MCCFR
    from .cfr import DeepCFR, parameters

    arena = Abstracted(rules, 10, pool or Pool.load(default_pool_path()))   # the table for the matches: deals carry buckets, so the tabular AI can look them up
    found = blueprint_for(rules)
    rival = table_player(found[1]) if found else None
    game, encoder = raw_game(rules), StateEncoder(rules, reader=reader, **settings)
    solver = DeepCFR(game, encoder=encoder, traversals=traversals, steps=steps, capacity=1_000_000,
                     seed=seed, batched=True)
    say(f"Small trial run: {game.title}.")
    blank = solver._blank()
    say(f"Network: {parameters(blank):,} parameters, " + (f"of which the card reader is pre-trained and frozen; {trainable(blank):,} to train."
                                              if reader else "all learned from scratch (including card reading)."))
    say(f"{iterations} iterations, {traversals} traversals per player per iteration, regret network trained from scratch for {steps} steps each time.")
    if found:
        say(f"Opponents: random play; the tabular AI (10 card buckets, trained for {found[0].get('iterations', 0):,} iterations).")
    say()
    say(f"  {'Iter':<8}{'Traversals':<14}{'Time':>7}{'sampling':>12}{'training':>12}     Regret samples")
    marks = sorted({max(1, iterations // 3), iterations})
    started = time.perf_counter()
    for mark in marks:
        solver.run(mark - solver.iterations)
        say(f"  {mark:<8}{mark * traversals:<14}{time.perf_counter() - started:>5.0f} s{solver.clock[0]:>10.0f} s"
            f"{solver.clock[1]:>10.0f} s     {solver.regrets[0].seen + solver.regrets[1].seen:,}")
    spent = time.perf_counter() - started
    policy = solver.average_net()
    table = MCCFR(arena, seed)
    table.run(iterations * traversals)

    def versus(player) -> list[tuple[float, float]]:
        results = [duel(arena, player, None, deals, random.Random(seed + 1))]
        if rival:
            results.append(duel(arena, player, rival, deals, random.Random(seed + 2)))
        return results

    rows = [("Network, real cards" + ("" if reader else ", card reading from scratch"), versus(NetPlayer(policy, encoder))),
            (f"Table (10 buckets), same {iterations * traversals} traversals", versus(table_player(table.average())))]
    say()
    say(f"Training took {spent:.0f} s. {deals} hands against each (each deal twice with seats swapped), average bb won per hand:")
    say()
    say(f"  {'':<50}{'vs random':<18}" + ("vs tabular AI" if rival else ""))
    from ..toy.play import _pad
    for label, results in rows:
        say(f"  {_pad(label, 50)}" + "".join(_pad(f"{mean:+.2f} ±{error:.2f}", 18) for mean, error in results))
    return {"seconds": spent, "walk": solver.clock[0], "fit": solver.clock[1],
            "net": rows[0][1], "table": rows[1][1], "solver": solver, "policy": policy}


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep holdem", description="How hold'em infosets are fed to the network, and how fast training will be")
    parser.add_argument("--sizes", default="p", help="allowed bet sizes: t third pot, h half pot, q three-quarter pot, p pot, d double pot (default p)")
    parser.add_argument("--cap", type=int, default=3, help="max sized bets / raises per street (default 3)")
    parser.add_argument("--spot", nargs=3, metavar=("HOLE", "BOARD", "HISTORY"),
                        help='show what numbers this infoset becomes, e.g. --spot "As Kd" "7h 6h 2c" pc/xp (preflop has no board: write "")')
    parser.add_argument("--speed", action="store_true", help="measure sampling and training speed")
    parser.add_argument("--try", dest="attempt", nargs="?", const=20, type=int, metavar="ITERATIONS",
                        help="small trial run (default 20 iterations), then play random play and the tabular AI")
    parser.add_argument("--traversals", type=int, default=3000, metavar="N", help="trial run: traversals per player per iteration")
    parser.add_argument("--steps", type=int, default=1000, metavar="STEPS", help="trial run: steps per regret-network training")
    parser.add_argument("--reader", nargs="?", const=10_000, type=int, metavar="STEPS",
                        help='teach card reading first: train "guess hand strength from the cards" (default 10,000 steps, about 20 s) and save the card-reading half of the network')
    parser.add_argument("--scratch", action="store_true", help="no pre-trained card reader, learn everything from scratch (for comparison)")
    parser.add_argument("--pool", type=Path, default=None, help="deal pool file (default data/deal_pool.bin)")
    parser.add_argument("--dir", type=Path, default=None, help="where the card reader is saved (default data/models/)")
    parser.add_argument("--deals", type=int, default=10000, metavar="HANDS", help="hands to play after the trial run")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    from ..abstraction import Pool, default_pool_path

    torch.set_num_threads(1)   # the network is small; more threads only slow it down
    pool_path = args.pool or default_pool_path()
    path = reader_path(args.dir)

    def pool():
        if not pool_path.exists():
            parser.error(f"No deal pool: {pool_path} (run pnpm poker:buckets --build 400000 first)")
        return Pool.load(pool_path)

    if args.reader is not None:
        if args.reader < 1:
            parser.error("steps must be at least 1")
        say(f'Teaching card reading first: training "guess hand strength from the cards" for {args.reader} steps...')
        reader = train_reader(pool(), args.reader, seed=args.seed)
        save_reader(reader, path)
        say(f"On unseen cards, the guess is off from the answer by {100 * reader['error']['postflop']:.2f} points on average"
            f" (preflop {100 * reader['error']['preflop']:.2f}). The card-reading half was saved to {path}")
        return
    reader = None if args.scratch else load_reader(path)
    if args.speed:
        speed(rules, say, args.seed, reader=reader)
    elif args.attempt is not None:
        if min(args.attempt, args.traversals, args.steps, args.deals) < 1:
            parser.error("iterations, traversals, training steps and hands must each be at least 1")
        try_training(rules, args.attempt, say, args.traversals, args.steps, args.deals, args.seed,
                     pool=pool(), reader=reader)
    else:
        spot = args.spot or EXAMPLE
        if not args.spot and rules.sizes != "p":   # the example's action string is written for pot-sized bets; other schemes walk to a random infoset
            spot = random_spot(rules, args.seed)
        try:
            show(rules, say, tuple(spot), reader)
        except ValueError as err:
            parser.error(str(err))


def random_spot(rules: Rules, seed: int) -> tuple[str, str, str]:
    """Walk to some infoset on the flop at random, to use as an example."""
    game, rng = raw_game(rules), random.Random(seed)
    while True:
        s = game.next(game.root(), game.draw(game.root(), rng))
        while not game.is_over(s) and not (s[1].street == 1 and len(s[1].history) >= 5):
            s = game.next(s, rng.choice([a for a in game.actions(s) if a not in "fa"] or game.actions(s)))
        if not game.is_over(s):
            deal, node = s
            p = node.player
            return (" ".join(code(c) for c in deal[2 * p:2 * p + 2]), " ".join(code(c) for c in deal[4:7]), node.history)


if __name__ == "__main__":
    main()
