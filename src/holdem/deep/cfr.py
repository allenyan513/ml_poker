"""Deep CFR 的最小版：把遗憾表换成神经网络。先在 Kuhn、Leduc 上做，因为这两个游戏量得出可剥削度。

和 toy/mccfr.py 比，抽样的走法一模一样（发牌抽一种、对手抽一个动作、自己每个动作都试），
遗憾的算法也一模一样。变的只有“遗憾记在哪”：

    表格版：每个决策点一格，算出一份遗憾就加进去。决策点多到装不下（德州）就没法用。
    网络版：算出的遗憾不进表，而是当成一个例子（决策点 -> 各动作的遗憾）丢进样本池；
            每一轮结束，训练一个网络去拟合池子里的例子。下一轮要用遗憾时，问网络。

网络学到的是“这个决策点上，各动作的遗憾平均是多少”，正好是表里那个数除以轮数；
而 regret matching 只看比例，所以效果一样。好处是网络能举一反三：没见过的决策点，
只要和见过的相似，也能给出像样的遗憾。

最后要的是所有轮次的平均打法（和表格版一样）。办法相同：每一轮的打法也当成例子存进另一个池子，
训练结束后再训练一个“打法网络”去拟合它。

和论文（Brown 等，2019）一致的地方：外部抽样、蓄水池样本池、例子按轮数加权（越靠后的轮次越重要）、
遗憾网络每轮从头训练、都不后悔时出遗憾最大的动作。只依赖 toy/base.py 的接口。

后两条，加上“学习率逐步减小”，是实验里量出来必须要有的（数字见 README）。三件事对付的是同一个问题：
网络给的遗憾有误差，而打法接近最优时，各动作的遗憾都在 0 附近，一点误差就会改变打法。

    uv run --group ml deep kuhn --train         # 训练并存下策略
    uv run --group ml deep leduc --train 300    # 指定轮数
    uv run --group ml deep leduc                # 看学到了什么，和表格版对照
    uv run --group ml deep pushfold --train     # 第 3 步：全下或弃牌，网络直接看两张真牌（见 pushfold.py）
    uv run --group ml deep holdem --speed       # 第 4 步：德州的决策点怎么交给网络、速度（见 hunl.py）
    uv run --group ml deep train 16             # 第 5 步：在德州上正式训练 16 分钟（见 train.py）
    uv run --group ml deep arena                # 第 6 步：网络上真牌桌，对规则机器人和表格 AI（见 agent.py）
    uv run --group ml deep play                 # 第 6 步：你自己和网络单挑
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch
from torch import nn

from ..toy.base import CHANCE, Strategy, draw, infosets, sample


SWEEP = 1000  # 攒着走时，一批最多几次抽样（再多只是更占内存）


class KeyEncoder:
    """决策点的名字 -> 一行 0/1，给网络看。

    名字是“牌:动作串”，比如 Leduc 的 "KQ:bc/x"。按位置拆开：第 1 张牌是什么、第 2 张牌是什么、
    第 1 个动作是什么……每个位置一组格子，是哪个字符就把哪一格写成 1。
    两个决策点如果牌相同、或者前几个动作相同，它们的输入就有一部分相同。网络靠这个举一反三。
    """

    def __init__(self, game):
        sets = infosets(game)
        self.keys = sorted(sets)
        self.actions = tuple(sorted({a for _, acts in sets.values() for a in acts}))  # 输出的每一格是哪个动作
        self.slots: dict[tuple[int, int, str], int] = {}  # (牌还是动作, 第几位, 字符) -> 第几格
        for key in self.keys:
            for slot in self._parts(key):
                self.slots.setdefault(slot, len(self.slots))
        self.width = len(self.slots)
        self._rows: dict[str, np.ndarray] = {}

    @staticmethod
    def _parts(key: str):
        seen, _, history = key.partition(":")
        return [(0, i, ch) for i, ch in enumerate(seen)] + [(1, i, ch) for i, ch in enumerate(history)]

    def encode(self, key: str) -> np.ndarray:
        row = self._rows.get(key)
        if row is None:
            row = self._rows[key] = np.zeros(self.width, dtype=np.float32)
            for slot in self._parts(key):
                row[self.slots[slot]] = 1.0
        return row


class Memory:
    """样本池。每个例子：输入的一行、每个动作的目标值、哪些动作能做、是第几轮产生的。

    装满以后，新例子随机顶掉一个旧的（蓄水池抽样）：不管总共见过多少例子，
    池子里留下的始终是它们的一个公平抽样，早期和后期的轮次都有。
    """

    def __init__(self, capacity: int, width: int, actions: int, rng: random.Random):
        self.x = np.zeros((capacity, width), dtype=np.float32)
        self.y = np.zeros((capacity, actions), dtype=np.float32)
        self.legal = np.zeros((capacity, actions), dtype=np.float32)
        self.t = np.zeros(capacity, dtype=np.float32)
        self.size = 0  # 池子里现在有几个
        self.seen = 0  # 一共见过几个
        self.rng = rng

    def add(self, x, slots, values, t: int) -> None:
        self.seen += 1
        if self.size < len(self.t):
            i = self.size
            self.size += 1
        else:
            i = self.rng.randrange(self.seen)
            if i >= len(self.t):
                return  # 这个新例子没被抽中，不进池子
            self.y[i] = 0.0
            self.legal[i] = 0.0
        self.x[i] = x
        self.y[i, slots] = values
        self.legal[i, slots] = 1.0
        self.t[i] = t

    def state(self) -> dict:
        """存盘用：只存装了东西的那一段。"""
        n = self.size
        return {"x": self.x[:n].copy(), "y": self.y[:n].copy(), "legal": self.legal[:n].copy(),
                "t": self.t[:n].copy(), "seen": self.seen}

    def restore(self, state: dict) -> None:
        n = self.size = len(state["t"])
        self.x[:n], self.y[:n], self.legal[:n], self.t[:n] = state["x"], state["y"], state["legal"], state["t"]
        self.seen = state["seen"]


def network(inputs: int, outputs: int, width: int = 64) -> nn.Module:
    """输入一个决策点，输出每个动作一个数。两层隐藏层。"""
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, outputs))


def match(regret) -> list[float]:
    """遗憾 -> 打法：只看正的遗憾，按比例分。和表格版的 regret matching 只差最后一句：

    都不后悔时，表格版是平均出，这里是只出遗憾最大的那个动作（论文的做法）。
    原因：网络的输出总有一点误差。遗憾在 0 附近时，-0.01 和 +0.01 本来没什么区别，
    按“平均出”的规则却会得到完全不同的打法；改成“出最大的”，小误差就只带来小变化。
    """
    positive = [r if r > 0 else 0.0 for r in regret]
    total = sum(positive)
    if total > 0:
        return [r / total for r in positive]
    best = max(range(len(regret)), key=regret.__getitem__)
    return [1.0 if i == best else 0.0 for i in range(len(regret))]


def fit(net, memory: Memory, steps: int, batch: int, lr: float, generator, strategy: bool = False):
    """训练网络 net 去拟合样本池，就是第 1 步那个训练循环。

    strategy=True 时学的是打法：输出过 softmax，各动作概率加起来是 1。
    学习率从 lr 匀速降到接近 0：一开始步子大、学得快，最后步子小、停得稳。
    遗憾样本本身运气成分很大，步子一直那么大的话，网络会跟着最后几批样本晃。
    """
    n = memory.size
    x, y = torch.from_numpy(memory.x[:n]), torch.from_numpy(memory.y[:n])
    legal = torch.from_numpy(memory.legal[:n])
    weight = torch.from_numpy(memory.t[:n])
    weight = weight / weight.mean()  # 第 t 轮的例子权重是 t：越靠后的轮次越重要
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)  # 冻住的部分不练
    slower = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.02, steps)
    net.train()
    for _ in range(steps):
        pick = torch.randint(0, n, (batch,), generator=generator)
        out = net(x[pick])
        if strategy:
            out = torch.softmax(out.masked_fill(legal[pick] == 0, -1e9), dim=1)
        miss = (out - y[pick]) * legal[pick]             # 不能做的动作不算
        loss = (weight[pick] * (miss ** 2).sum(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        slower.step()
    return net.eval()


class DeepCFR:
    def __init__(self, game, encoder=None, traversals: int = 300, width: int = 64, steps: int = 1000,
                 batch: int = 512, lr: float = 3e-3, capacity: int = 200_000, seed: int | None = None,
                 batched: bool = False):
        self.game = game
        self.encoder = encoder or KeyEncoder(game)
        self.traversals = traversals  # 每一轮、每个玩家抽样走几次
        self.batched = batched        # True：很多次抽样一起走，问网络时攒成一批（见 _sweep）
        self.width, self.steps, self.batch, self.lr = width, steps, batch, lr
        self.rng = random.Random(seed)
        self.generator = torch.Generator()
        if seed is not None:
            torch.manual_seed(seed)
            self.generator.manual_seed(seed)
        self.slot = {a: i for i, a in enumerate(self.encoder.actions)}
        size = self.encoder.width, len(self.slot)
        self.regrets = [Memory(capacity, *size, self.rng) for _ in (0, 1)]  # 遗憾的样本池，两人各一个
        self.played = Memory(capacity, *size, self.rng)                     # 每一轮打法的样本池
        self.nets: list[nn.Module | None] = [None, None]                    # 遗憾网络。None = 还没训练，平均出
        self.iterations = 0
        self.nodes = 0
        self.clock = [0.0, 0.0]  # 时间花在哪：抽样走了多少秒，训练遗憾网络多少秒
        self._now: dict[str, list[float]] = {}  # 这一轮每个决策点的打法（网络没变就不用重复问）

    def step(self) -> None:
        """打一轮：两个玩家各当一次学习的人，各自抽样走很多次，然后重新训练自己的遗憾网络。"""
        t = self.iterations + 1
        for me in (0, 1):
            started = time.perf_counter()
            if self.batched:
                for start in range(0, self.traversals, SWEEP):
                    self._sweep(me, t, min(SWEEP, self.traversals - start))
            else:
                for _ in range(self.traversals):
                    self._walk(self.game.root(), me, t)
            walked = time.perf_counter()
            # 每一轮都从一个全新的网络开始训练（论文的做法），不接着上一轮的练：
            # 这样每一轮的误差互不相干，平均起来会抵消；接着练的话，同一个偏差会一直带下去
            self.nets[me] = fit(self._blank(), self.regrets[me], self.steps, self.batch, self.lr, self.generator)
            self._now = {}
            self.clock[0] += walked - started
            self.clock[1] += time.perf_counter() - walked
        self.iterations = t

    def state(self) -> dict:
        """训练现场：三个样本池、两个遗憾网络、随机数的状态。存下来以后能原样接着练（见 restore）。"""
        return {"iterations": self.iterations, "nodes": self.nodes, "clock": list(self.clock),
                "regrets": [m.state() for m in self.regrets], "played": self.played.state(),
                "nets": [None if net is None else net.state_dict() for net in self.nets],
                "rng": self.rng.getstate(), "generator": self.generator.get_state(), "torch": torch.get_rng_state()}

    def restore(self, state: dict) -> None:
        self.iterations, self.nodes, self.clock = state["iterations"], state["nodes"], list(state["clock"])
        for memory, saved in zip((*self.regrets, self.played), (*state["regrets"], state["played"])):
            memory.restore(saved)
        for p, weights in enumerate(state["nets"]):
            self.nets[p] = None
            if weights is not None:
                self.nets[p] = self._blank().eval()
                self.nets[p].load_state_dict(weights)
        self.rng.setstate(state["rng"])
        self.generator.set_state(state["generator"])
        torch.set_rng_state(state["torch"])
        self._now = {}

    def _blank(self):
        """一个全新的网络。编码器可以自带网络（比如把牌变成向量的那种）；没有就用普通的两层网络。"""
        if hasattr(self.encoder, "network"):
            return self.encoder.network(len(self.slot), self.width)
        return network(self.encoder.width, len(self.slot), self.width)

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.step()

    def current(self, p: int, key: str, acts) -> list[float]:
        """这一轮在决策点 key 上的打法：问遗憾网络，再做 regret matching。"""
        probs = self._now.get(key)
        if probs is None:
            net = self.nets[p]
            if net is None:
                probs = [1 / len(acts)] * len(acts)
            else:
                with torch.no_grad():
                    out = net(torch.from_numpy(self.encoder.encode(key))[None])[0].tolist()
                probs = match([out[self.slot[a]] for a in acts])
            self._now[key] = probs
        return probs

    def _walk(self, s, me: int, t: int) -> float:
        """和 toy/mccfr.py 的 _walk 同一个走法。区别只在两处“存样本”。"""
        game = self.game
        self.nodes += 1
        if game.is_over(s):
            return game.payoff(s)[me]
        p = game.player(s)
        if p == CHANCE:  # 发牌：只抽一种
            return self._walk(game.next(s, draw(game, s, self.rng)), me, t)

        key = game.infoset(s)
        acts = game.actions(s)
        probs = self.current(p, key, acts)
        slots = [self.slot[a] for a in acts]

        if p != me:  # 对手：把他这一轮的打法存成样本，然后只抽一个动作
            self.played.add(self.encoder.encode(key), slots, probs, t)
            return self._walk(game.next(s, sample(list(zip(acts, probs)), self.rng)), me, t)

        # 自己：每个动作都走一遍，算出遗憾，存成样本（表格版在这里是 regret[a] += ...）
        gain = [self._walk(game.next(s, a), me, t) for a in acts]
        node = sum(pr * g for pr, g in zip(probs, gain))
        self.regrets[me].add(self.encoder.encode(key), slots, [g - node for g in gain], t)
        return node

    def _sweep(self, me: int, t: int, count: int) -> None:
        """count 次抽样一起走。算出来的东西和 _walk 走 count 次一样，只是问网络的方式不同。

        _walk 每到一个决策点就单独问一次网络，一次几十微秒，是查表的几十倍。
        网络一次算 1000 行并不比算 1 行慢多少，所以这里一层一层往下走：
        同一层里所有轮到对手的局面攒成一批，问一次网络，各抽一个动作，再走下一层。
        自己的决策点，打法只在最后算遗憾时才用到，所以全部走完以后一批问完。

        等回音的地方用 (哪个自己的决策点, 它的第几个动作) 记着：对手的局面只是路过，
        回音的去处原样传给他抽中的那个后继；走到结局，就把输赢填回那个位置。
        """
        game, rng, encode = self.game, self.rng, self.encoder.encode
        root = game.root()
        frontier = [(root, -1, 0)] * count          # (局面, 回音填到哪个决策点, 填到它的第几个动作)
        rows, slots, gains, back = [], [], [], []   # 自己的决策点：输入的一行、能做的动作、各动作的输赢、自己的回音去处
        while frontier:
            waiting, following = [], []
            for s, parent, pos in frontier:
                self.nodes += 1
                while game.player(s) == CHANCE and not game.is_over(s):   # 发牌：只抽一种
                    s = game.next(s, draw(game, s, rng))
                    self.nodes += 1
                if game.is_over(s):
                    if parent >= 0:
                        gains[parent][pos] = game.payoff(s)[me]
                elif game.player(s) == me:           # 自己：每个动作都要走
                    acts = game.actions(s)
                    rows.append(encode(game.infoset(s)))
                    slots.append([self.slot[a] for a in acts])
                    gains.append([0.0] * len(acts))
                    back.append((parent, pos))
                    here = len(rows) - 1
                    following.extend((game.next(s, a), here, i) for i, a in enumerate(acts))
                else:                                # 对手：先攒着
                    waiting.append((s, parent, pos))
            if waiting:
                keys = [encode(game.infoset(s)) for s, _, _ in waiting]
                acts = [game.actions(s) for s, _, _ in waiting]
                asked = [[self.slot[a] for a in group] for group in acts]
                for (s, parent, pos), x, group, where, probs in zip(waiting, keys, acts, asked,
                                                                    self._ask(1 - me, keys, asked)):
                    self.played.add(x, where, probs, t)
                    following.append((game.next(s, sample(list(zip(group, probs)), rng)), parent, pos))
            frontier = following
        if not rows:
            return
        # 往回算：后走到的决策点在后面，所以倒着来，每个决策点的输赢算好了再填给它的上家
        for i, probs in zip(range(len(rows) - 1, -1, -1), reversed(self._ask(me, rows, slots))):
            node = sum(pr * g for pr, g in zip(probs, gains[i]))
            self.regrets[me].add(rows[i], slots[i], [g - node for g in gains[i]], t)
            parent, pos = back[i]
            if parent >= 0:
                gains[parent][pos] = node

    def _ask(self, p: int, rows, slots) -> list[list[float]]:
        """一批决策点在这一轮的打法：一次问完遗憾网络，再各自做 regret matching。"""
        net = self.nets[p]
        if net is None:
            return [[1 / len(where)] * len(where) for where in slots]
        with torch.no_grad():
            out = net(torch.from_numpy(np.stack(rows))).tolist()
        return [match([row[i] for i in where]) for row, where in zip(out, slots)]

    def average_net(self, steps: int | None = None, batch: int | None = None):
        """所有轮次的平均打法，以网络的形式：训练打法网络去拟合打法样本池。

        只在最后训练一次，所以练得久一点（默认是遗憾网络的 10 倍步数）；batch 是每一步看几个例子。
        """
        self.policy = fit(self._blank(), self.played, steps or 10 * self.steps, batch or self.batch, self.lr,
                          self.generator, strategy=True)
        return self.policy

    def average(self, steps: int | None = None) -> Strategy:
        """平均打法写成策略表：把每个决策点问一遍。只适合决策点数得过来的小游戏。"""
        sets = infosets(self.game)
        return self.ask(self.average_net(steps), {key: acts for key, (_, acts) in sets.items()})

    def ask(self, policy, spots: dict[str, tuple[str, ...]]) -> Strategy:
        """拿一批决策点（名字 -> 能做的动作）去问打法网络。"""
        keys = list(spots)
        with torch.no_grad():
            out = policy(torch.from_numpy(np.stack([self.encoder.encode(k) for k in keys])))
        strategy = {}
        for key, row in zip(keys, out):
            acts = spots[key]
            probs = torch.softmax(row[[self.slot[a] for a in acts]], dim=0).tolist()
            strategy[key] = dict(zip(acts, probs))
        return strategy


# ---- 命令行 ----

def checkpoints(total: int) -> list[int]:
    """训练中途在哪些轮数停下来量一次：10、30、100、300……最后一轮。"""
    marks, n = [], 10
    while n < total:
        marks.append(n)
        if 3 * n < total:
            marks.append(3 * n)
        n *= 10
    return marks + [total]


def parameters(net) -> int:
    return sum(p.numel() for p in net.parameters())


def train(game, iterations: int, path, say, seed=None, **settings) -> dict:
    import json
    import time

    from ..toy.base import expected_value, uniform
    from ..toy.exploit import exploitability
    from ..toy.mccfr import MCCFR
    from ..toy.play import _pad

    solver = DeepCFR(game, seed=seed, **settings)
    encoder = solver.encoder
    cells = sum(len(acts) for _, acts in infosets(game).values())
    size = parameters(network(encoder.width, len(encoder.actions), solver.width))
    say(f"用 Deep CFR 训练 {game.title}：{iterations} 轮。每一轮，两个玩家各抽样走 {solver.traversals} 次，"
        "把算出的遗憾存进样本池，再训练遗憾网络。")
    say(f"网络：输入 {encoder.width} 格 0/1，输出 {len(encoder.actions)} 个动作，{size} 个参数。"
        f"这个游戏有 {len(encoder.keys)} 个决策点，表格版只要记 {cells} 个数。")
    say(f"可剥削度越接近 0 越好，乱打是 {exploitability(game, uniform(game)):.3f}；{game.value_note}。")
    say()
    say(f"  {_pad('轮数', 8)}{_pad('用时', 12)}{_pad('遗憾样本', 12)}{_pad('可剥削度', 12)}先手平均每手")
    spent = 0.0  # 只算训练的时间，不算中途训练打法网络、量可剥削度的时间
    history = []
    for mark in checkpoints(iterations):
        started = time.perf_counter()
        solver.run(mark - solver.iterations)
        spent += time.perf_counter() - started
        avg = solver.average()
        history.append([mark, exploitability(game, avg), expected_value(game, avg)[0], spent])
        say(f"  {mark:<8}{_pad(f'{spent:.1f} 秒', 12)}{solver.regrets[0].seen + solver.regrets[1].seen:<12}"
            f"{history[-1][1]:<12.5f}{history[-1][2]:+.5f}")

    # 对照：表格版的抽样 CFR，走同样多次
    walks = iterations * solver.traversals
    started = time.perf_counter()
    table = MCCFR(game, seed)
    table.run(walks)
    table_seconds = time.perf_counter() - started
    table_cost = exploitability(game, {**uniform(game), **table.average()})
    saved = {"game": game.name, "algo": "deep", "iterations": iterations, "traversals": solver.traversals,
             "steps": solver.steps,
             "exploitability": history[-1][1], "history": history, "seconds": spent, "parameters": size,
             "table": {"walks": walks, "exploitability": table_cost, "seconds": table_seconds}, "strategy": avg}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    say()
    say(f"对照：表格版抽样 CFR 同样走 {walks} 次，可剥削度 {table_cost:.5f}，用时 {table_seconds:.1f} 秒。")
    say(f"训练用时 {spent:.1f} 秒。学到的策略存到了 {path}")
    say(f"看它学到了什么：pnpm poker:deep {game.name}    和它打一局：pnpm poker:{game.name} --opponent cfr --algo deep")
    return saved


def show(game, saved: dict, say, everything: bool = False) -> None:
    from ..toy import play
    from ..toy.base import uniform
    from ..toy.exploit import exploitability

    table = saved["table"]
    say(f"Deep CFR 和表格版，在 {game.title} 上对照（可剥削度越小越好）：")
    say()
    pad = play._pad
    walks = f"{saved['iterations']} 轮 × 每人 {saved['traversals']} 次抽样"
    say(f"  {pad('', 18)}{pad('训练量', 30)}{pad('可剥削度', 12)}用时")
    say(f"  {pad('乱打', 18)}{pad('', 30)}{exploitability(game, uniform(game)):<12.4f}")
    say(f"  {pad('网络版 Deep CFR', 18)}{pad(walks, 30)}{saved['exploitability']:<12.4f}{saved['seconds']:.0f} 秒")
    same = f"同样走 {table['walks']} 次"
    say(f"  {pad('表格版抽样 CFR', 18)}{pad(same, 30)}{table['exploitability']:<12.4f}{table['seconds']:.1f} 秒")
    say(f"  网络有 {saved['parameters']} 个参数；表格版只要记 "
        f"{sum(len(probs) for probs in saved['strategy'].values())} 个数。")
    say()
    say("小游戏上网络版又慢又不如表格准：这一步只为确认“用网络代替表”这条路走得通。")
    say("网络的用处在表装不下的时候，那是后面几步的事。")
    say()
    play.show(game, saved, say, everything)


def main(argv=None, out=None) -> None:
    import argparse
    import json
    import sys
    from pathlib import Path

    from ..toy import play

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["pushfold"]:  # 第 3 步：网络直接看两张真牌，有自己的一套参数
        from . import pushfold
        return pushfold.main(argv[1:], out)
    if argv[:1] == ["holdem"]:    # 第 4 步：德州的决策点怎么交给网络、速度
        from . import hunl
        return hunl.main(argv[1:], out)
    if argv[:1] == ["train"]:     # 第 5 步：在德州上正式训练，存模型、画曲线
        from . import train as formal
        return formal.main(argv[1:], out)
    if argv[:1] == ["arena"]:     # 第 6 步：网络上真牌桌，和规则机器人、表格 AI 对打
        from .. import arena
        return arena.main(argv[1:], out, hero="net", vs="c,t,l,bp")
    if argv[:1] == ["play"]:      # 第 6 步：你自己和网络单挑
        from .. import cli
        return cli.main(["--bots", "n", *argv[1:]], out=out)
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep", description="Deep CFR 的最小版：在小游戏上用神经网络代替遗憾表。"
                                     "另有 deep pushfold（全下或弃牌，网络直接看两张真牌）、deep holdem"
                                     "（德州的决策点怎么交给网络、速度）、deep train（在德州上正式训练）、"
                                     "deep arena（网络上真牌桌对打）和 deep play（你和网络单挑），"
                                     "各有自己的 --help")
    parser.add_argument("game", nargs="?", default="kuhn", choices=("kuhn", "leduc"))
    parser.add_argument("--train", nargs="?", const=0, type=int, metavar="轮数", help="训练并存下策略")
    parser.add_argument("--traversals", type=int, metavar="次数", help="每一轮每个玩家抽样走几次")
    parser.add_argument("--steps", type=int, metavar="步数", help="每次训练遗憾网络走几步（越多越准、越慢）")
    parser.add_argument("--all", action="store_true", help="决策点很多时也全部列出")
    parser.add_argument("--strategy-file", help="策略存在哪（默认 data/strategies/<游戏>-deep.json）")
    parser.add_argument("--seed", type=int, help="固定随机种子")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    game = play.GAMES[args.game]()
    path = Path(args.strategy_file) if args.strategy_file else play._default_dir() / f"{game.name}-deep.json"
    defaults = DEFAULTS[game.name]
    if args.train is not None:
        if args.train < 0 or any(v is not None and v < 1 for v in (args.traversals, args.steps)):
            parser.error("轮数、抽样次数、训练步数都至少是 1")
        torch.set_num_threads(1)  # 网络很小，多线程反而慢
        train(game, args.train or defaults["iterations"], path, say, args.seed,
              traversals=args.traversals or defaults["traversals"], steps=args.steps or defaults["steps"])
        return
    if not path.exists():
        parser.error(f"还没有训练出来的策略（{path}）。先运行：pnpm poker:deep {game.name} --train")
    show(game, json.loads(path.read_text(encoding="utf-8")), say, args.all)


# 每个游戏默认训练多少：轮数、每轮每人抽样走几次、每次训练遗憾网络走几步
DEFAULTS = {"kuhn": {"iterations": 300, "traversals": 100, "steps": 300},
            "leduc": {"iterations": 300, "traversals": 300, "steps": 1000}}

if __name__ == "__main__":
    main()
