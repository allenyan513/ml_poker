"""全下或弃牌，网络直接看两张真牌。

第三阶段的 toy/pushfold.py 先把 1326 种两张牌并成 169 类再学。“花色本身没有大小，只有是不是同花有意义”
这条知识是人告诉它的。这里不告诉：游戏发真的两张牌，决策点的名字就是这两张牌（"AsKd:" 是小盲，
"AsKd:p" 是大盲面对全下），1326 × 2 = 2652 个决策点。哪些牌该一样对待，让网络自己去发现。

算法就是 deep/cfr.py 的 DeepCFR，一行没改；这里只提供三样东西：

    RawPushFold    发真牌的游戏（规则、输赢都和 toy/pushfold.py 一样）
    CardEncoder    决策点 -> 网络的输入，外加两种看牌的网络（flat / cards）
    Yardstick      真牌版的可剥削度，精确算

    uv run --group ml deep pushfold --train              # 训练 cards 网络，每人 10 个大盲
    uv run --group ml deep pushfold --train --model flat # 对照：什么都不告诉网络
    uv run --group ml deep pushfold                      # 13×13 的表、和公开答案对照、它有没有学会“花色不重要”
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

# 1326 种两张牌，大的那张写在前面。编号就是在这个列表里的位置。
COMBOS = [(a, b) for a in range(51, -1, -1) for b in range(a - 1, -1, -1)]
NAMES = [code(a) + code(b) for a, b in COMBOS]                    # "AcAd"、"AcAh"……
KIND = [INDEX[hand_class(a, b)] for a, b in COMBOS]               # 每种两张牌属于 169 类里的哪一类
MODELS = ("cards", "flat")


class RawPushFold(PushFold):
    """全下或弃牌，牌是真的两张牌。状态 = (小盲的两张牌, 大盲的两张牌, 动作串)。

    发法有 1326 × 1225 = 162 万种，列不完，所以只提供 draw（抽一种），没有 chance。
    输赢仍然查 169 类的胜率表：跟注后摊牌，平均赢 stack × (2 × 胜率 − 1)。
    """

    name = "rawpushfold"

    def __init__(self, stack: float = 10):
        super().__init__(stack)
        self.title = f"全下或弃牌，真牌（每人 {stack:g} 个大盲）"
        self._kind = {combo: kind for combo, kind in zip(COMBOS, KIND)}

    def root(self):
        return (None, None, "")

    def player(self, s) -> int:
        return CHANCE if s[0] is None else len(s[2])

    def chance(self, s):
        raise NotImplementedError("发法有 162 万种，只能抽样（draw）")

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
        """当前玩家看得到的：自己的两张牌，和之前的动作。'AsKd:' 是小盲，'AsKd:p' 是大盲面对全下。"""
        a, b = s[len(s[2])]
        return f"{code(a)}{code(b)}:{s[2]}"

    def hand(self, s, player: int) -> str:
        a, b = s[player]
        return code(a) + code(b)


# ---- 网络怎么看牌 ----

class Flat(nn.Module):
    """52 格 0/1（手里是哪两张）加 1 格座位。什么都不告诉网络：它得自己发现 A♠ 和 A♥ 是同一个点数。"""

    def __init__(self, outputs: int, width: int = 64):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(53, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                    nn.Linear(width, outputs))

    def forward(self, x):
        seen = torch.zeros(len(x), 53).scatter_(1, x[:, :2].long(), 1.0)
        seen[:, 52] = x[:, 2]
        return self.layers(seen)


class Cards(nn.Module):
    """每张牌 = 点数的向量、花色的向量（第 1 步的经验）。两张牌合起来的办法：相加，再配上“相减后平方”。

    相加和哪张牌在前无关。相减的那一截，点数相同（对子）或花色相同（同花）时正好是 0，网络一眼就能看到。
    只相加的话，“是不是对子”得每个点数分别去学，22 这种少见、又和别的带 2 的烂牌长得像的牌就学不好（量过，见 README）。
    这只告诉网络“牌由点数和花色组成，两张牌之间可以比一比”。四种花色可以互换、对子和同花值多少，仍然要它自己学。
    """

    def __init__(self, outputs: int, width: int = 64, dim: int = 16):
        super().__init__()
        self.rank = nn.Embedding(13, dim)
        self.suit = nn.Embedding(4, dim)
        self.layers = nn.Sequential(nn.Linear(4 * dim + 1, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                    nn.Linear(width, outputs))

    def forward(self, x):
        cards = x[:, :2].long()
        rank, suit = self.rank(cards >> 2), self.suit(cards & 3)   # 各是 [几手牌, 2 张, dim]
        together = [rank.sum(1), suit.sum(1), (rank[:, 0] - rank[:, 1]) ** 2, (suit[:, 0] - suit[:, 1]) ** 2]
        return self.layers(torch.cat(together + [x[:, 2:]], 1))


class CardEncoder:
    """决策点 "AsKd:p" -> 3 个数：两张牌的编号（0～51），和“是不是大盲（面对全下）”。

    和第 2 步的 KeyEncoder 接口相同（encode / width / actions），多一个 network：编号怎么变成向量由网络自己管。
    """

    actions = ("c", "f", "p")
    width = 3

    def __init__(self, model: str = "cards"):
        if model not in MODELS:
            raise ValueError(f"没有叫 {model} 的网络，可选：{' / '.join(MODELS)}")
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


# ---- 量尺 ----

class Yardstick:
    """真牌版的可剥削度，精确算，不抽样。

    一套打法就是两列数，各 1326 个：push[i] = 小盲拿第 i 种牌时全下的概率，call[j] = 大盲拿第 j 种牌时跟注的概率。
    把“我拿 i、他拿 j”的 1326 × 1326 种组合排成大表（撞牌的格子不算），最会针对的对手在每种牌上挑赚得多的那个动作。
    单位是大盲，和 toy/exploit.py 的可剥削度是同一个量：打法不看花色时，两把尺子的读数完全一样（有测试）。
    """

    def __init__(self, game: PushFold):
        kind = np.array(KIND)
        equity = np.array(game.equity)[kind[:, None], kind[None, :]]   # 行的牌对列的牌的胜率
        held = np.zeros((len(COMBOS), 52))
        for i, (a, b) in enumerate(COMBOS):
            held[i, a] = held[i, b] = 1.0
        self.valid = (held @ held.T == 0).astype(np.float64)           # 两手牌不撞牌
        self.showdown = game.stack * (2 * equity - 1) * self.valid     # 摊牌时行的牌平均赢多少
        self.deals = self.valid.sum()                                  # 1326 × 1225

    def best_replies(self, push, call) -> tuple[float, float]:
        """（对手坐小盲针对 call 平均每手赢多少，对手坐大盲针对 push 平均每手赢多少）。"""
        push, call = np.asarray(push, dtype=np.float64), np.asarray(call, dtype=np.float64)
        # 他坐小盲、拿第 i 种牌：全下，被跟就摊牌，没被跟就赢 1；弃牌输 0.5
        shove = self.showdown @ call + self.valid @ (1 - call)
        small = np.maximum(shove, -0.5 * self.valid.sum(1)).sum() / self.deals
        # 他坐大盲、拿第 j 种牌：我全下时，他跟注就摊牌（我赢的就是他输的），弃牌输 1；我弃牌时他白拿 0.5
        facing = np.maximum(-(push @ self.showdown), -(push @ self.valid)).sum()
        big = (facing + 0.5 * ((1 - push) @ self.valid).sum()) / self.deals
        return float(small), float(big)

    def exploitability(self, push, call) -> float:
        small, big = self.best_replies(push, call)
        return (small + big) / 2


SPOTS = {**{name + ":": ("f", "p") for name in NAMES}, **{name + ":p": ("f", "c") for name in NAMES}}


def vectors(strategy: Strategy) -> tuple[np.ndarray, np.ndarray]:
    """真牌的策略表 -> (push, call) 两列数。表里没有的决策点（没走到过）按一半一半算。"""
    push = np.array([strategy.get(name + ":", {}).get("p", 0.5) for name in NAMES])
    call = np.array([strategy.get(name + ":p", {}).get("c", 0.5) for name in NAMES])
    return push, call


def expand(strategy: Strategy) -> tuple[np.ndarray, np.ndarray]:
    """169 类的策略表 -> (push, call)：同一类的每种具体的牌都照这一类的打法。"""
    push = np.array([strategy[CLASSES[k] + ":"]["p"] for k in KIND])
    call = np.array([strategy[CLASSES[k] + ":p"]["c"] for k in KIND])
    return push, call


def by_class(push, call) -> Strategy:
    """(push, call) -> 169 类的策略表：每一类取它包含的那些具体的牌的平均。可以直接画成 13×13。"""
    kind = np.array(KIND)
    out: Strategy = {}
    for k, name in enumerate(CLASSES):
        p, c = float(np.mean(push[kind == k])), float(np.mean(call[kind == k]))
        out[name + ":"] = {"f": 1 - p, "p": p}
        out[name + ":p"] = {"f": 1 - c, "c": c}
    return out


def spread(values) -> list[float]:
    """同一类里，不同花色的牌打法差多少（最大减最小），169 类各一个数。学会了“花色不重要”就都接近 0。"""
    kind = np.array(KIND)
    values = np.asarray(values)
    return [float(values[kind == k].max() - values[kind == k].min()) for k in range(len(CLASSES))]


# ---- 命令行 ----

def suit_report(push, call) -> dict:
    """它有没有学会“花色不重要”：同一类里不同花色的牌，打法差多少。"""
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
    say(f"用 Deep CFR 训练 {game.title}，网络直接看两张牌（{model}）。")
    say(f"决策点：1326 种两张牌 × 2 个座位 = 2652 个，没有并成 169 类。网络 {size} 个参数。")
    say(f"{iterations} 轮，每轮两个玩家各抽样走 {traversals} 次。可剥削度的单位是大盲，"
        f"乱打是 {yard.exploitability(np.full(1326, 0.5), np.full(1326, 0.5)):.3f}。")
    say()
    say(f"  {_pad('轮数', 6)}{_pad('抽样次数', 10)}{_pad('用时', 10)}{_pad('可剥削度', 10)}"
        f"{_pad('小盲全下', 10)}{_pad('大盲跟注', 10)}同类不同花色的差")
    marks = sorted({max(1, iterations // 10), max(1, iterations // 3), iterations})
    spent = 0.0
    history = []
    for mark in marks:
        started = time.perf_counter()
        solver.run(mark - solver.iterations)
        spent += time.perf_counter() - started
        push, call = vectors(solver.ask(solver.average_net(), SPOTS))
        history.append([mark, yard.exploitability(push, call), mark * traversals, spent])
        say(f"  {mark:<6}{mark * traversals:<10}{_pad(f'{spent:.1f} 秒', 10)}{history[-1][1]:<10.4f}"
            f"{_pad(f'{push.mean():.1%}', 10)}{_pad(f'{call.mean():.1%}', 10)}{suit_report(push, call)['mean']:.1%}")

    # 对照：两种表格，走同样多次。一种在真牌上（2652 格，各学各的），一种在人工并好的 169 类上（338 格）
    say()
    say("对照：表格版抽样 CFR，走同样多次。")
    say(f"  {_pad('抽样次数', 10)}{_pad('真牌 2652 格', 16)}{_pad('169 类 338 格', 16)}真牌表格同类不同花色的差")
    classes = PushFold(stack)  # 人工并成 169 类的那个游戏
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
        say(f"  {walks:<10}{row[1]:<16.4f}{row[2]:<16.4f}{row[3]:.1%}")

    saved = {"game": "pushfold", "algo": "deep", "model": model, "stack": stack, "iterations": iterations,
             "traversals": traversals, "steps": steps, "exploitability": history[-1][1], "history": history,
             "seconds": spent, "parameters": size, "references": references,
             "raw": {"push": [round(float(v), 4) for v in push], "call": [round(float(v), 4) for v in call]},
             "strategy": by_class(push, call)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    say()
    say(f"训练用时 {spent:.1f} 秒。学到的策略存到了 {path}")
    flags = (f" --stack {stack:g}" if stack != 10 else "") + (f" --model {model}" if model != "cards" else "")
    say(f"看它学到了什么：pnpm poker:deep pushfold{flags}")
    return saved


def show(saved: dict, say, other: dict | None = None) -> None:
    from ..toy import play

    pad = play._pad
    game = PushFold(saved["stack"])
    push, call = np.array(saved["raw"]["push"]), np.array(saved["raw"]["call"])
    walks, raw_table, class_table, raw_gap = saved["references"][-1]
    report = suit_report(push, call)
    say(f"{game.title}：网络直接看两张真牌（1326 种 × 2 个座位 = 2652 个决策点），没有人告诉它 169 类。")
    say(f"同样抽样 {walks} 次，可剥削度（单位：大盲，越小越好）：")
    say()
    say(f"  {pad('', 34)}{pad('可剥削度', 10)}同一类里不同花色的牌，打法平均差多少")
    rows = [(f"网络 {saved['model']}（{saved['parameters']} 个参数）", saved["exploitability"], report["mean"])]
    if other and other["references"][-1][0] == walks:
        gap = suit_report(np.array(other["raw"]["push"]), np.array(other["raw"]["call"]))["mean"]
        rows.append((f"网络 {other['model']}（{other['parameters']} 个参数）", other["exploitability"], gap))
    rows += [("表格，真牌 2652 格（各学各的）", raw_table, raw_gap), ("表格，人工并成 169 类（338 格）", class_table, 0.0)]
    for label, cost, gap in rows:
        say(f"  {pad(label, 34)}{cost:<10.4f}{gap:.1%}")
    say()
    say(f"它学会“花色不重要”了吗：169 类 × 2 个座位里，{report['close']:.0%} 的类，不同花色的牌打法相差不到 5%。")
    say("几类牌的具体数字（每一类列出它包含的所有花色组合，全下的概率）：")
    for name in ("AKs", "72o", "Q5s", "Q5o"):
        mine = [push[i] for i, k in enumerate(KIND) if CLASSES[k] == name]
        say(f"  {pad(name, 5)}{len(mine):>2} 种：{' '.join(f'{v:.0%}' for v in mine)}")
    say("  同花（Q5s）和不同花（Q5o）差一截，是它自己学到的；同一类内部差得多的，都是全下和弃牌差不多一样好的边界牌。")
    say()
    say("把同一类的牌取平均，排成 13×13，和第三阶段、公开答案是同一种表：")
    play._pushfold_show(game, saved["strategy"], say)
    say()
    say("训练过程：")
    say(f"  {pad('抽样次数', 10)}{pad('网络', 10)}{pad('表格，真牌', 14)}表格，169 类")
    for (_, cost, walks, _), (_, raw_cost, class_cost, _) in zip(saved["history"], saved["references"]):
        say(f"  {walks:<10}{cost:<10.4f}{raw_cost:<14.4f}{class_cost:.4f}")


def main(argv=None, out=None) -> None:
    import argparse
    import json
    import sys
    from pathlib import Path

    from ..toy import play

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep pushfold", description="全下或弃牌：网络直接看两张真牌")
    parser.add_argument("--train", nargs="?", const=30, type=int, metavar="轮数", help="训练并存下策略（默认 30 轮）")
    parser.add_argument("--model", choices=MODELS, default="cards",
                        help="网络怎么看牌：cards 每张牌 = 点数向量 + 花色向量（默认），flat 52 格 0/1")
    parser.add_argument("--stack", type=float, default=10, metavar="大盲数", help="每人有几个大盲（默认 10）")
    parser.add_argument("--traversals", type=int, default=10_000, metavar="次数", help="每一轮每个玩家抽样走几次")
    parser.add_argument("--steps", type=int, default=1000, metavar="步数", help="每次训练遗憾网络走几步")
    parser.add_argument("--strategy-file", help="策略存在哪（默认 data/strategies/pushfold<大盲数>-deep.json）")
    parser.add_argument("--seed", type=int, help="固定随机种子")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    if args.stack <= 1:
        parser.error("--stack 要大于 1 个大盲")

    def default(model: str) -> Path:
        return play._default_dir() / f"pushfold{args.stack:g}-deep{'' if model == 'cards' else '-' + model}.json"

    path = Path(args.strategy_file) if args.strategy_file else default(args.model)
    if args.train is not None:
        if min(args.train, args.traversals, args.steps) < 1:
            parser.error("轮数、抽样次数、训练步数都至少是 1")
        torch.set_num_threads(1)  # 网络很小，多线程反而慢
        train(args.stack, args.train, path, say, args.model, args.seed, args.traversals, args.steps)
        return
    flags = (f" --stack {args.stack:g}" if args.stack != 10 else "") + (f" --model {args.model}" if args.model != "cards" else "")
    if not path.exists():
        parser.error(f"还没有训练出来的策略（{path}）。先运行：pnpm poker:deep pushfold --train{flags}")
    other = default("flat" if args.model == "cards" else "cards")
    show(json.loads(path.read_text(encoding="utf-8")), say,
         json.loads(other.read_text(encoding="utf-8")) if not args.strategy_file and other.exists() else None)
