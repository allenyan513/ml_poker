"""第四阶段第 4 步：把德州的一个决策点变成网络看得懂的一行数，并量一量训练会有多快。

游戏还是 hunl.py 的缩小版单挑德州（真的牌、几种固定的下注尺寸），只是决策点里的牌不再分档：
看得到的每一张牌原样写进去，比如 "AsKd7h6h2c:pc/xh" = 手里 A♠K♦，翻牌 7♥6♥2♣，
翻前小盲加注满池、大盲跟注，翻牌大盲过牌、小盲下注半池，现在轮到大盲。

这样的决策点多到天文数字（hp/3 约 10 的 15 次方个），没有哪张表装得下，只能交给网络。一行数分两段：

    牌     7 个编号：2 张底牌 + 5 个公共牌的位置，没发的填 52（第 1 步的格式）。
           编号怎么变成向量由网络管：每张牌 = 这张牌的向量 + 点数的向量 + 花色的向量，
           底牌、翻牌、转牌、河牌各自加起来。第 3 步那种“两两比一比”在这里试过，没有用（数字见 README）。
    下注   动作串按位置拆成 0/1（第 2 步的办法：第几条街的第几个动作是什么），不丢信息；
           再加几个现成的数：在第几条街、坐哪个位置、底池多大、跟注要付底池的几分之几、手里还剩多少。

这一步量出来的两件事（数字见 README）：

1. 网络问一次约几十微秒，是查表的几十倍，一次抽样要问几十次。办法是攒着问（DeepCFR 的 batched=True）：
   很多次抽样一起往下走，每一层把要问的决策点攒成一批，一次问完。
2. Deep CFR 每一轮都从头训练遗憾网络，而“看懂 7 张牌”本身就要练很久，从又少又吵的遗憾样本里学更慢。
   办法是先教会看牌（train_reader）：用第 1 步的考题（看牌猜牌力）把网络看牌的那半截练好、存下来，
   以后每一轮的新网络直接用这半截（冻住不动），只从头学“看懂了牌以后怎么打”。

    uv run --group ml deep holdem                         # 一个决策点怎么变成一行数；网络多大
    uv run --group ml deep holdem --spot "As Kd" "7h 6h 2c" pc/xp
    uv run --group ml deep holdem --reader                # 先教会看牌（约 20 秒），存到 data/models/reader.pt
    uv run --group ml deep holdem --speed                 # 抽样、训练各要多久；一个个问和攒着问差多少
    uv run --group ml deep holdem --try 30                # 小规模试训练 30 轮，和乱打、和表格 AI 各打一万手
    uv run --group ml deep holdem --try 30 --scratch      # 对照：不用先练好的看牌部分，全部从头学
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

NONE = 52            # “这张牌还没发”
CARD_SLOTS = 7       # 2 张底牌 + 5 张公共牌
_CODE = {code(c): c for c in range(52)}


def raw_cards(hole, board) -> str:
    """不分档：看得到的每一张牌都写进决策点。底牌大的在前，公共牌按发出来的顺序。"""
    a, b = hole
    if a < b:
        a, b = b, a
    return code(a) + code(b) + "".join(code(c) for c in board)


def raw_game(rules: Rules = Rules()) -> HeadsUp:
    game = HeadsUp(rules, cards=raw_cards)
    game.title += "，牌不分档"
    return game


class StateEncoder:
    """决策点 "AsKd7h6h2c:pc/xh" -> 一行数：7 个牌的编号，后面是下注的那一段。

    接口和前两步的编码器一样（encode / width / actions / network）。下注那一段只和动作串有关，
    同一个动作串会被走到很多次（牌不同而已），所以算一次就记下来。
    """

    def __init__(self, rules: Rules = Rules(), width: int = 128, dim: int = 32, reader: dict | None = None):
        if reader:                                                  # 先练好的看牌部分：网络的大小跟着它走
            width, dim = reader["width"], reader["dim"]
        self.reader = reader
        self.rules = rules
        self.tree = Tree(rules)
        self.actions = ("f", "x", "c", *rules.sizes, "a")          # 网络输出的每一格是哪个动作
        self.letters = {a: i for i, a in enumerate(self.actions[1:])}   # 动作串里会出现的字母（弃牌之后就没有决策点了）
        self.per_street = rules.cap + 2                             # 一条街里，轮到谁做决定之前最多已经有几个动作
        self.numbers = 8                                            # 4 格“第几条街” + 位置 + 底池 + 跟注的代价 + 剩余筹码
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
                for i, a in enumerate(done):                        # 第 street 条街的第 i 个动作是 a
                    part[(street * self.per_street + i) * block + self.letters[a]] = 1.0
            node = self.tree.at(history)
            st, stack = node.state, self.rules.stack
            mine, theirs = (st[1], st[2]) if node.player == 0 else (st[2], st[1])
            owe, pot = theirs - mine, st[1] + st[2]
            tail = part[-self.numbers:]
            tail[node.street] = 1.0
            tail[4] = float(node.player)                            # 0 小盲（翻牌后后说话），1 大盲
            tail[5] = math.log(pot / self.rules.bb) / math.log(2 * stack / self.rules.bb)   # 底池，取对数压到 0～1
            tail[6] = owe / (pot + owe)                             # 跟注要付的钱占跟完以后底池的几分之几（底池赔率）
            tail[7] = (stack - mine) / stack                        # 手里还剩多少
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
        """给人看：这一行数的每一段是什么。"""
        row = self.encode(key)
        seen, _, history = key.partition(":")
        node = self.tree.at(history)
        block, tail = len(self.letters), row[-self.numbers:]
        ids = [int(v) for v in row[:CARD_SLOTS]]
        lines = [f"牌（7 个编号，52 = 还没发）：{ids}",
                 "  也就是 " + " ".join(pretty(c) if c != NONE else "--" for c in ids)]
        letters = "".join(self.letters)
        lines.append(f"下注过程（4 条街 × 每条街 {self.per_street} 个位置 × {block} 种动作 {letters} = "
                     f"{4 * self.per_street * block} 格 0/1），写成 1 的格子：")
        for street, done in enumerate(history.split("/")):
            marks = "，".join(f"第 {i + 1} 个动作是 {a}（{ACTION_NAMES[a]}）" for i, a in enumerate(done)) or "还没有动作"
            lines.append(f"  {STREET_NAMES[street]}：{marks}")
        pot = node.put[0] + node.put[1]
        lines.append(f"现成的数（{self.numbers} 个）：")
        lines.append(f"  第几条街 {[int(v) for v in tail[:4]]}（{STREET_NAMES[node.street]}），"
                     f"位置 {int(tail[4])}（{'大盲' if node.player else '小盲'}）")
        lines.append(f"  底池 {tail[5]:.3f}（{pot / self.rules.bb:g} 个大盲，取对数），"
                     f"跟注的代价 {tail[6]:.3f}，剩余筹码 {tail[7]:.3f}")
        lines.append(f"合计 {self.width} 个数。网络的输出是 {len(self.actions)} 个数，每个动作一个："
                     f"{' '.join(self.actions)}；这里能做的是 {' '.join(self.tree.expand(node).actions)}。")
        return lines


class CardReader(nn.Module):
    """7 个牌的编号 -> 一串描述“手里和桌上是什么牌”的数（第 1 步的 CardNet 的前半截）。

    每张牌的向量 = 这张牌 + 它的点数 + 它的花色（点数、花色的向量所有牌共用）。
    底牌、翻牌、转牌、河牌四组各自加起来（组内谁先谁后无关）。
    """

    def __init__(self, dim: int = 32):
        super().__init__()
        self.card = nn.Embedding(53, dim, padding_idx=NONE)     # “没发”恒为 0
        self.rank = nn.Embedding(14, dim, padding_idx=13)
        self.suit = nn.Embedding(5, dim, padding_idx=4)
        self.out = 4 * dim

    def forward(self, cards: torch.Tensor) -> torch.Tensor:
        missing = cards == NONE
        rank = torch.where(missing, 13, cards >> 2)
        suit = torch.where(missing, 4, cards & 3)
        v = self.card(cards) + self.rank(rank) + self.suit(suit)                     # [几行, 7 张, dim]
        return torch.cat([v[:, :2].sum(1), v[:, 2:5].sum(1), v[:, 5], v[:, 6]], 1)   # 底牌、翻牌、转牌、河牌


class HoldemNet(nn.Module):
    """一行数 -> 每个动作一个数。牌和下注各走一小段，合起来再过两层。

    看牌的那一段（cards + seen）可以用先练好的（reader，见 train_reader）：装进来以后冻住，训练时不动它。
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


# ---- 先教会看牌 ----

def reader_path(folder: Path | None = None) -> Path:
    from .strength import default_dir
    return (folder or default_dir()) / "reader.pt"


def train_reader(pool, steps: int = 10_000, dim: int = 32, width: int = 128, batch: int = 2048, seed: int = 1) -> dict:
    """先教会看牌：把网络看牌的那半截（CardReader + 两层）接上一个临时的输出，练第 1 步的考题“看牌猜牌力”。

    练完把临时的输出扔掉，留下前半截：它的输出是 width 个数，描述“这手牌怎么样”，比一个牌力数字丰富得多。
    例子来自牌池（翻牌、转牌、河牌）。翻前没有公共牌，牌池里没有，另从翻前胜率表取 1326 手补上，每批掺八分之一。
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
    with torch.no_grad():   # 考试：留着没看过的牌局，和全部翻前的牌
        late = (torch.sigmoid(net(data.test[0]).squeeze(1)) - data.test[1]).abs().mean().item()
        before = (torch.sigmoid(net(early).squeeze(1)) - early_y).abs().mean().item()
    return {"dim": dim, "width": width, "steps": steps, "cards": cards.state_dict(), "seen": seen.state_dict(),
            "error": {"postflop": late, "preflop": before}}


def save_reader(reader: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reader, path)


def load_reader(path: Path | None = None) -> dict | None:
    """读先练好的看牌部分。没有这个文件就返回 None（那就全部从头学）。"""
    path = path or reader_path()
    return torch.load(path, weights_only=True) if path.exists() else None


# ---- 两个打法对打（一个看真牌，一个看分档的牌，坐在同一张桌上）----

def table_player(strategy: dict):
    """表格 AI：按分了档的决策点查表。没见过的决策点返回 None（由 play 随便挑）。"""
    return lambda game, s: strategy.get(game.infoset(s))


class NetPlayer:
    """网络：看真牌，问打法网络，各动作的概率。"""

    def __init__(self, policy: nn.Module, encoder: StateEncoder):
        self.policy, self.encoder = policy.eval(), encoder
        self.slot = {a: i for i, a in enumerate(encoder.actions)}

    def ask(self, key: str, acts) -> dict[str, float]:
        """决策点 key 上，acts 这几个能做的动作各出多少（加起来是 1）。"""
        with torch.no_grad():
            out = self.policy(torch.from_numpy(self.encoder.encode(key))[None])[0]
        return dict(zip(acts, torch.softmax(out[[self.slot[a] for a in acts]], 0).tolist()))

    def __call__(self, game, s) -> dict[str, float]:
        deal, node = s
        p = node.player
        key = raw_cards(deal[2 * p:2 * p + 2], deal[4:4 + SHOWN[node.street]]) + ":" + node.history
        return self.ask(key, game.actions(s))


def play(game, seats, rng: random.Random, deal) -> tuple[float, float]:
    """两个打法各坐一个位置打一手。打法是 None，或者这个决策点它答不上来，就在能做的动作里随便挑。"""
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
    """a 对 b。每手牌打两遍，换位置各坐一次，抵消牌运。返回 a 平均每手赢多少个大盲，和这个数的标准误差。"""
    root = game.root()
    total = squares = 0.0
    for _ in range(deals):
        deal = game.draw(root, rng)
        won = (play(game, (a, b), rng, deal)[0] + play(game, (b, a), rng, deal)[1]) / 2
        total += won
        squares += won * won
    mean = total / deals
    return mean, math.sqrt(max(0.0, squares / deals - mean * mean) / deals)


# ---- 命令行 ----

EXAMPLE = ("As Kd", "7h 6h 2c", "pc/xp")   # 手里 A♠K♦，翻牌 7♥6♥2♣；翻前加注被跟，翻牌大盲过牌、小盲下注满池，轮到大盲


def spot_key(encoder: StateEncoder, hole_text: str, board_text: str, history: str) -> str:
    """命令行给的一手牌 -> 决策点的名字。牌或动作串不对就报 ValueError。"""
    from ..cards import cards as parse

    hole, board = parse(hole_text), parse(board_text)
    if len(hole) != 2 or len(set(hole + board)) != len(hole) + len(board):
        raise ValueError("要 2 张底牌，而且所有的牌不能重复")
    try:
        node = encoder.tree.at(history)
    except KeyError:
        raise ValueError(f"下注方案 {describe_rules(encoder.rules)} 里没有 {history!r} 这个动作串") from None
    if node.over:
        raise ValueError(f"动作串 {history!r} 之后牌局已经结束，没有决策点")
    if len(board) != SHOWN[node.street]:
        raise ValueError(f"动作串 {history!r} 走到了{STREET_NAMES[node.street]}，要 {SHOWN[node.street]} 张公共牌，给了 {len(board)} 张")
    return raw_cards(hole, board) + ":" + history


def trainable(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def show(rules: Rules, say, spot=EXAMPLE, reader: dict | None = None) -> None:
    from .cfr import parameters

    encoder = StateEncoder(rules, reader=reader)
    key = spot_key(encoder, *spot)
    counts = encoder.tree.count()["decisions"]
    say(f"{raw_game(rules).title}。")
    say(f"下注局面有 {sum(counts):,} 个；乘上看得到的牌，决策点多到没有表装得下，所以交给网络。")
    say()
    say(f"一个决策点 {key!r} 变成网络的输入：")
    for line in encoder.describe(key):
        say("  " + line)
    net = encoder.network(len(encoder.actions))
    say()
    say(f"网络（{parameters(net):,} 个参数）：")
    say(f"  牌：每张牌一个 {encoder.dim} 维的向量（这张牌 + 点数 + 花色），底牌、翻牌、转牌、河牌各自加起来，过两层 {encoder.hidden}")
    say(f"  下注：{encoder.bets} 个数，过一层 {encoder.hidden}")
    say(f"  两边接在一起，再过两层 {encoder.hidden}，输出 {len(encoder.actions)} 个数（每个动作的遗憾，或者打法）")
    with torch.no_grad():
        out = net(torch.from_numpy(encoder.encode(key))[None])[0].tolist()
    say(f"  还没训练时，这个决策点的输出是 {' '.join(f'{a} {v:+.2f}' for a, v in zip(encoder.actions, out))}（随机的，没有意义）")
    say()
    if reader:
        say(f"看牌的那一段用的是先练好的（看牌猜牌力，{reader['steps']} 步；在没见过的牌上平均差 "
            f"{100 * reader['error']['postflop']:.2f} 个点）。它冻住不动，")
        say(f"所以每一轮要从头训练的只有 {trainable(net):,} 个参数。")
    else:
        say("看牌的那一段还没有先练好的，每一轮都得从头学看牌（慢，而且学不好）。先运行：pnpm poker:deep holdem --reader")


def _per(seconds: float, count: int) -> float:
    return 1e6 * seconds / max(count, 1)


def speed(rules: Rules, say, seed: int = 1, quick: bool = False, reader: dict | None = None) -> dict:
    """抽样和训练各有多快：一个个问网络、攒着问、表格版；训练一步多久；一轮下来时间花在哪。

    quick=True 只为测试：量得很粗，也不和表格版比。
    """
    import time

    from ..abstraction import Abstracted, Pool, default_pool_path
    from ..toy.mccfr import MCCFR
    from .cfr import DeepCFR, fit

    game, encoder = raw_game(rules), StateEncoder(rules, reader=reader)
    few = 10 if quick else 1   # 测试时每样少量几次
    solver = DeepCFR(game, encoder=encoder, traversals=2000 // few, steps=300 // few, capacity=200_000,
                     seed=seed, batched=True)
    solver.run(1)   # 先打一轮，让两个遗憾网络存在（第 1 轮还没有网络，是平均出）
    say(f"{game.title}。")
    say("两个玩家的遗憾网络都已经在（先练了一轮），用同一对网络比三种走法：")
    say()
    say(f"  {'走法':<16}{'每次抽样':>10}{'每秒抽样':>12}{'每次走的局面':>14}{'每个局面':>12}")
    result = {}

    def line(label: str, name: str, seconds: float, walks: int, nodes: int) -> None:
        result[name] = _per(seconds, nodes)   # 每个局面多少微秒
        say(f"  {label}{_per(seconds, walks):>8.0f} 微秒{walks / seconds:>12,.0f}{nodes / walks:>14.0f}"
            f"{_per(seconds, nodes):>10.1f} 微秒")

    before, started = solver.nodes, time.perf_counter()
    for me in (0, 1):
        for _ in range(300 // few):
            solver._walk(game.root(), me, 2)
        solver._now = {}
    line("网络，一个个问    ", "single", time.perf_counter() - started, 600 // few, solver.nodes - before)
    before, started = solver.nodes, time.perf_counter()
    for me in (0, 1):
        for _ in range(3):
            solver._sweep(me, 2, 1000 // few)
    line("网络，攒着问      ", "batched", time.perf_counter() - started, 6000 // few, solver.nodes - before)
    if default_pool_path().exists() and not quick:
        table = MCCFR(Abstracted(rules, 10, Pool.load(default_pool_path())), seed)
        table.run(2000)
        before, started = table.nodes, time.perf_counter()
        table.run(5000)
        line("表格（牌分 10 档）", "table", time.perf_counter() - started, 10000, table.nodes - before)
    say("  （每次走多少局面取决于当时的打法：越乱打走得越深，所以三行的局面数不一样，看“每个局面”那一列。）")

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
    say(f"问网络：一次问 1 个决策点 {1e6 * one:.0f} 微秒；一次问 1000 个 {1e3 * thousand:.1f} 毫秒（平均每个 {1e3 * thousand:.1f} 微秒）。")
    say(f"训练网络：一步（{solver.batch} 个例子）{1e3 * step:.1f} 毫秒"
        + ("（看牌的部分冻住了，不用练）。" if reader else "（包括从头学看牌）。"))
    say()
    if "table" in result:
        say(f"按每个局面算：攒着问比一个个问快 {result['single'] / result['batched']:.1f} 倍；"
            f"表格版不用算网络、不用存样本，还要再快 {result['batched'] / result['table']:.1f} 倍。")
    say("一轮下来抽样和训练各占多少时间，看 --try 的输出。")
    return result


def blueprint_for(rules: Rules):
    """同一个下注方案的表格 AI（随代码带的，或者本机训练过的）。没有就返回 None。"""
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
    """小规模试一次：Deep CFR 练几十轮，然后和乱打的对手、和表格 AI 各打 deals 手牌（每手换位置打两遍）。"""
    import time

    from ..abstraction import Abstracted, Pool, default_pool_path
    from ..toy.mccfr import MCCFR
    from .cfr import DeepCFR, parameters

    arena = Abstracted(rules, 10, pool or Pool.load(default_pool_path()))   # 对打用的桌子：牌里带着分档，表格 AI 查得到
    found = blueprint_for(rules)
    rival = table_player(found[1]) if found else None
    game, encoder = raw_game(rules), StateEncoder(rules, reader=reader, **settings)
    solver = DeepCFR(game, encoder=encoder, traversals=traversals, steps=steps, capacity=1_000_000,
                     seed=seed, batched=True)
    say(f"小规模试训练：{game.title}。")
    blank = solver._blank()
    say(f"网络 {parameters(blank):,} 个参数，" + (f"其中看牌的部分是先练好的，冻住不动；要练的 {trainable(blank):,} 个。"
                                              if reader else "全部从头学（包括看牌）。"))
    say(f"{iterations} 轮，每轮两个玩家各抽样 {traversals} 次，遗憾网络每次从头训练 {steps} 步。")
    if found:
        say(f"对手：乱打的；表格 AI（牌分 10 档，训练了 {found[0].get('iterations', 0):,} 轮）。")
    say()
    say(f"  {'轮数':<6}{'抽样次数':<10}{'用时':<10}{'其中抽样':<10}{'其中训练':<10}遗憾样本")
    marks = sorted({max(1, iterations // 3), iterations})
    started = time.perf_counter()
    for mark in marks:
        solver.run(mark - solver.iterations)
        say(f"  {mark:<8}{mark * traversals:<14}{time.perf_counter() - started:>5.0f} 秒{solver.clock[0]:>9.0f} 秒"
            f"{solver.clock[1]:>11.0f} 秒     {solver.regrets[0].seen + solver.regrets[1].seen:,}")
    spent = time.perf_counter() - started
    policy = solver.average_net()
    table = MCCFR(arena, seed)
    table.run(iterations * traversals)

    def versus(player) -> list[tuple[float, float]]:
        results = [duel(arena, player, None, deals, random.Random(seed + 1))]
        if rival:
            results.append(duel(arena, player, rival, deals, random.Random(seed + 2)))
        return results

    rows = [("网络，看真牌" + ("" if reader else "，从头学看牌"), versus(NetPlayer(policy, encoder))),
            (f"表格（10 档），同样抽样 {iterations * traversals} 次", versus(table_player(table.average())))]
    say()
    say(f"训练用时 {spent:.0f} 秒。各打 {deals} 手牌（每手换位置打两遍），平均每手赢多少个大盲：")
    say()
    say(f"  {'':<34}{'对乱打':<18}" + ("对表格 AI" if rival else ""))
    from ..toy.play import _pad
    for label, results in rows:
        say(f"  {_pad(label, 36)}" + "".join(_pad(f"{mean:+.2f} ±{error:.2f}", 18) for mean, error in results))
    return {"seconds": spent, "walk": solver.clock[0], "fit": solver.clock[1],
            "net": rows[0][1], "table": rows[1][1], "solver": solver, "policy": policy}


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep holdem", description="德州的决策点怎么交给网络，训练会有多快")
    parser.add_argument("--sizes", default="p", help="允许的下注尺寸：t 三分之一池 h 半池 q 四分之三池 p 满池 d 两倍池（默认 p）")
    parser.add_argument("--cap", type=int, default=3, help="每条街最多几次带尺寸的下注 / 加注（默认 3）")
    parser.add_argument("--spot", nargs=3, metavar=("底牌", "公共牌", "动作串"),
                        help='看这个决策点变成什么数，例如 --spot "As Kd" "7h 6h 2c" pc/xp（翻前没有公共牌，写 ""）')
    parser.add_argument("--speed", action="store_true", help="量抽样和训练的速度")
    parser.add_argument("--try", dest="attempt", nargs="?", const=20, type=int, metavar="轮数",
                        help="小规模试训练（默认 20 轮），再和乱打、和表格 AI 对打")
    parser.add_argument("--traversals", type=int, default=3000, metavar="次数", help="试训练时每一轮每个玩家抽样几次")
    parser.add_argument("--steps", type=int, default=1000, metavar="步数", help="试训练时每次训练遗憾网络走几步")
    parser.add_argument("--reader", nargs="?", const=10_000, type=int, metavar="步数",
                        help="先教会看牌：练“看牌猜牌力”（默认 1 万步，约 20 秒），存下看牌的那半截网络")
    parser.add_argument("--scratch", action="store_true", help="不用先练好的看牌部分，全部从头学（对照用）")
    parser.add_argument("--pool", type=Path, default=None, help="牌池文件（默认 data/deal_pool.bin）")
    parser.add_argument("--dir", type=Path, default=None, help="看牌部分存在哪（默认 data/models/）")
    parser.add_argument("--deals", type=int, default=10000, metavar="手数", help="试训练后对打几手牌")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    from ..abstraction import Pool, default_pool_path

    torch.set_num_threads(1)   # 网络小，多线程反而慢
    pool_path = args.pool or default_pool_path()
    path = reader_path(args.dir)

    def pool():
        if not pool_path.exists():
            parser.error(f"没有牌池：{pool_path}（先运行 pnpm poker:buckets --build 400000）")
        return Pool.load(pool_path)

    if args.reader is not None:
        if args.reader < 1:
            parser.error("步数至少是 1")
        say(f"先教会看牌：练“看牌猜牌力”{args.reader} 步……")
        reader = train_reader(pool(), args.reader, seed=args.seed)
        save_reader(reader, path)
        say(f"在没见过的牌上，猜的和答案平均差 {100 * reader['error']['postflop']:.2f} 个点"
            f"（翻前 {100 * reader['error']['preflop']:.2f}）。看牌的那半截存到了 {path}")
        return
    reader = None if args.scratch else load_reader(path)
    if args.speed:
        speed(rules, say, args.seed, reader=reader)
    elif args.attempt is not None:
        if min(args.attempt, args.traversals, args.steps, args.deals) < 1:
            parser.error("轮数、抽样次数、训练步数、手数都至少是 1")
        try_training(rules, args.attempt, say, args.traversals, args.steps, args.deals, args.seed,
                     pool=pool(), reader=reader)
    else:
        spot = args.spot or EXAMPLE
        if not args.spot and rules.sizes != "p":   # 例子里的动作串是按满池写的；别的方案就随机走到一个决策点
            spot = random_spot(rules, args.seed)
        try:
            show(rules, say, tuple(spot), reader)
        except ValueError as err:
            parser.error(str(err))


def random_spot(rules: Rules, seed: int) -> tuple[str, str, str]:
    """随便走到翻牌上的一个决策点，拿来当例子。"""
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
