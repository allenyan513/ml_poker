"""第四阶段第 1 步：第一个神经网络——看牌猜牌力。

这一步和 CFR 无关，只为学会 PyTorch 的基本功：数据、网络、损失、训练循环、在没见过的数据上验证。

题目：给两张底牌和 3～5 张公共牌，猜牌力（对一个随机对手的胜率，abstraction.strength 算的那个数）。
例子是现成的：牌池里每手牌有两个人、三条街，40 万手牌 = 240 万个“牌 → 牌力”。
最后 10% 的牌局训练时不看，留着考试：在没见过的牌上，猜的和答案平均差多少（“平均误差”）。

两种把牌交给网络的写法，比一比：

- flat：104 个 0/1。前 52 个标出底牌是哪两张，后 52 个标出公共牌。网络得自己发现“♠A 和 ♥A 点数一样”。
- cards：每张牌一个可以学的向量 = 这张牌的向量 + 它点数的向量 + 它花色的向量。
  点数、花色的向量是所有牌共用的，等于提前告诉网络“牌有点数和花色”。底牌、翻牌、转牌和河牌各自加起来，再交给后面几层。

    uv run --group ml net                     # 训练过的模型：训练曲线、每条街的误差、几手牌的例子
    uv run --group ml net --train             # 训练 cards（24 遍数据，约 2 分钟）
    uv run --group ml net --train 12 --model flat
    uv run --group ml net --hand "9h 8h" "7h 6h 2c"    # 一手牌：网络猜的 和 算出来的
    uv run --group ml net --truth             # 答案本身有多准：和抽 2 万次的精确牌力比
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn

from ..abstraction import SAMPLES, Pool, default_pool_path, strength
from ..cards import cards as parse_cards
from ..cards import pretty

NONE = 52                       # “这张牌还没发”：公共牌不满 5 张时用它补齐
STREETS = ("翻牌", "转牌", "河牌")
HELD = 0.1                      # 留着考试的牌局占多少
MODELS = ("flat", "cards")
LABELS = {"flat": "flat（104 个 0/1）", "cards": "cards（每张牌一个向量）"}


def encode(hole, board) -> list[int]:
    """一手牌 → 7 个数：2 张底牌 + 5 个公共牌的位置（没发的填 52）。"""
    return list(hole) + list(board) + [NONE] * (5 - len(board))


def examples(pool: Pool, lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    """牌池里第 lo～hi 手牌 → (x, y)。每手牌出 6 个例子：两个人 × 三条街。
    x 是 N×7 的整数表（一行一手牌，encode 的格式），y 是 N 个 0～1 的牌力。"""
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
    """训练用的例子和考试用的例子。按牌局切开：同一手牌的六个例子不会一边一半。"""

    def __init__(self, pool: Pool, held: float = HELD):
        cut = int(pool.n * (1 - held))
        self.train = examples(pool, 0, cut)
        self.test = examples(pool, cut, pool.n)
        self.samples = pool.samples


class Flat(nn.Module):
    """104 个 0/1 → 两层各 256 个神经元 → 1 个数。"""

    def __init__(self, width: int = 256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(104, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hot = torch.zeros(len(x), 2 * 53)
        hot.scatter_(1, x[:, :2], 1.0)                      # 底牌：在自己的 53 格里标 1
        hot.scatter_(1, x[:, 2:] + 53, 1.0)                 # 公共牌：在后 53 格里标 1（第 53 格 = 没发，下面丢掉）
        hot = torch.cat([hot[:, :52], hot[:, 53:105]], 1)
        return torch.sigmoid(self.layers(hot)).squeeze(1)   # sigmoid 把任意的数压到 0～1 之间


class CardNet(nn.Module):
    """每张牌先变成一个 64 维的向量，三组牌各自加起来（3×64 个数）→ 三层各 256 个神经元 → 1 个数。"""

    def __init__(self, dim: int = 64, width: int = 256):
        super().__init__()
        self.card = nn.Embedding(53, dim, padding_idx=NONE)      # 52 张牌各一个向量；“没发”恒为 0
        self.rank = nn.Embedding(14, dim, padding_idx=13)        # 13 种点数各一个，所有同点数的牌共用
        self.suit = nn.Embedding(5, dim, padding_idx=4)          # 4 种花色各一个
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
        v = self.card(x) + self.rank(rank) + self.suit(suit)     # N×7×64：每张牌一个向量
        groups = [v[:, :2].sum(1), v[:, 2:5].sum(1), v[:, 5:].sum(1)]   # 底牌、翻牌、转牌和河牌
        return torch.sigmoid(self.layers(torch.cat(groups, 1))).squeeze(1)


def make(name: str) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"没有这个模型：{name}（可选 {'、'.join(MODELS)}）")
    return Flat() if name == "flat" else CardNet()


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def predict(model: nn.Module, x: torch.Tensor, batch: int = 65536) -> torch.Tensor:
    """只算不学：不记梯度，分批算完。"""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def measure(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    """平均误差：猜的和答案差多少（取绝对值再平均）。分三条街各算一个，再算总的。"""
    miss = (predict(model, x) - y).abs()
    street = (x[:, 2:] != NONE).sum(1) - 3
    out = {"all": miss.mean().item()}
    for s in range(3):
        out[STREETS[s]] = miss[street == s].mean().item()
    return out


def fit(model: nn.Module, data: Data, epochs: int = 24, batch: int = 4096, lr: float = 1e-3,
        seed: int = 1, say=None) -> list[dict]:
    """训练循环。一遍（epoch）= 把训练用的例子全过一次，每次拿 batch 个：
    猜 → 算差多少（损失）→ 算每个参数该往哪边挪（梯度）→ 挪一小步。每遍结束后在留着的例子上考一次。"""
    torch.manual_seed(seed)
    x, y = data.train
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x))                          # 每遍打乱顺序
        total = 0.0
        for i in range(0, len(x), batch):
            pick = order[i:i + batch]
            miss = model(x[pick]) - y[pick]
            loss = (miss ** 2).mean()                           # 损失：差的平方，平均
            optimizer.zero_grad()
            loss.backward()                                     # 梯度：每个参数对损失的影响
            optimizer.step()                                    # 沿着让损失变小的方向挪一小步
            total += miss.detach().abs().sum().item()
        row = {"epoch": epoch, "seconds": round(time.perf_counter() - start, 1),
               "train": total / len(x), "test": measure(model, *data.test)}
        history.append(row)
        if say:
            t = row["test"]
            say(f"  第 {epoch:>2} 遍  {row['seconds']:>5.0f} 秒   训练时平均误差 {row['train'] * 100:5.2f}   "
                f"考试平均误差 {t['all'] * 100:5.2f}  （翻牌 {t['翻牌'] * 100:.2f}  转牌 {t['转牌'] * 100:.2f}  河牌 {t['河牌'] * 100:.2f}）")
    return history


def guess(model: nn.Module, hole, board) -> float:
    return predict(model, torch.tensor([encode(hole, board)])).item()


def default_dir() -> Path:
    return default_pool_path().parent / "models"


def model_path(name: str, folder: Path | None = None) -> Path:
    return (folder or default_dir()) / f"strength-{name}.pt"


def save(model: nn.Module, name: str, history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "state": model.state_dict(), "history": history}, path)


def load(path: Path) -> tuple[nn.Module, list[dict]]:
    if not path.exists():
        raise FileNotFoundError(f"还没有训练过的模型：{path}（先运行 uv run --group ml net --train）")
    blob = torch.load(path, weights_only=True)
    model = make(blob["name"])
    model.load_state_dict(blob["state"])
    return model, blob["history"]


def truth(model: nn.Module, data: Data, n: int = 300, samples: int = 20000, workers: int | None = None) -> dict:
    """翻牌、转牌的答案是抽 500 次估出来的，本身就不准。挑 n 个考试的例子，抽 samples 次算出精确得多的牌力，
    看两样东西离它多远：牌池里的答案，和网络猜的。"""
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
        say("还没有训练过的模型。先运行：uv run --group ml net --train")
        return
    say("看牌猜牌力：在没见过的牌上，猜的和答案平均差多少个点（100 个点 = 胜率从 0 到 1）")
    say()
    say(f"  {'模型':<24}{'参数个数':>8}{'训练':>8}{'总的':>8}{'翻牌':>7}{'转牌':>7}{'河牌':>7}")
    for name, model, history in found:
        last = history[-1]
        t = last["test"]
        say(f"  {LABELS[name]:<24}{parameters(model):>10,}{len(history):>6} 遍{t['all'] * 100:>9.2f}"
            f"{t['翻牌'] * 100:>9.2f}{t['转牌'] * 100:>9.2f}{t['河牌'] * 100:>9.2f}")
    say()
    say("  什么都不学、永远猜平均数（约 50%）的话，平均误差是 21 个点。")
    say(f"  翻牌、转牌的答案是抽 {SAMPLES} 次估出来的，自己就有约 1.7 个点的误差，所以这两条街再练也到不了 0；河牌的答案是精确的。")
    say()
    say("训练曲线（每遍数据之后的考试平均误差，单位：点）")
    for name, _, history in found:
        marks = [h for h in history if h["epoch"] in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32) or h is history[-1]]
        say(f"  {name:<6}" + "  ".join(f"第{h['epoch']}遍 {h['test']['all'] * 100:.2f}" for h in marks))
    say()
    say("几手牌：算出来的 和 网络猜的")
    say(f"  {'底牌':<10}{'公共牌':<22}{'算的':>6}" + "".join(f"{name:>8}" for name, _, _ in found))
    for hole_text, board_text in SPOTS:
        hole, board = parse_cards(hole_text), parse_cards(board_text)
        line = f"  {' '.join(pretty(c) for c in hole):<12}{' '.join(pretty(c) for c in board):<25}{strength(hole, board) * 100:>5.1f}%"
        say(line + "".join(f"{guess(model, hole, board) * 100:>7.1f}%" for _, model, _ in found))


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="net", description="第一个神经网络：看牌猜牌力")
    p.add_argument("--train", nargs="?", const=24, type=int, metavar="遍数", help="训练（默认 24 遍数据）")
    p.add_argument("--model", default="cards", choices=MODELS, help="把牌交给网络的写法（默认 cards）")
    p.add_argument("--hand", nargs=2, metavar=("底牌", "公共牌"), help='一手牌，例如 --hand "9h 8h" "7h 6h 2c"')
    p.add_argument("--truth", nargs="?", const=300, type=int, metavar="手数", help="和抽 2 万次的精确牌力比（默认 300 手）")
    p.add_argument("--pool", type=Path, default=None, help="牌池文件（默认 data/deal_pool.bin）")
    p.add_argument("--dir", type=Path, default=None, help="模型存在哪（默认 data/models/）")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    out = out or sys.stdout

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    def data() -> Data:
        path = args.pool or default_pool_path()
        if not path.exists():
            raise SystemExit(f"没有牌池：{path}（先运行 uv run buckets --build 400000）")
        return Data(Pool.load(path))

    path = model_path(args.model, args.dir)
    if args.train:
        d = data()
        torch.manual_seed(args.seed)
        model = make(args.model)
        say(f"训练 {LABELS[args.model]}：{parameters(model):,} 个参数，{len(d.train[1]):,} 个例子，"
            f"另留 {len(d.test[1]):,} 个考试用")
        say("  单位：点（1 个点 = 胜率差 0.01）")
        history = fit(model, d, args.train, seed=args.seed, say=say)
        save(model, args.model, history, path)
        say(f"存到 {path}")
    elif args.hand:
        hole, board = parse_cards(args.hand[0]), parse_cards(args.hand[1])
        if len(hole) != 2 or not 3 <= len(board) <= 5 or len(set(hole + board)) != len(hole + board):
            raise SystemExit("要 2 张底牌和 3～5 张公共牌，不能有重复的牌")
        model, _ = load(path)
        say(f"{' '.join(pretty(c) for c in hole)} | {' '.join(pretty(c) for c in board)}")
        say(f"  算出来的牌力 {strength(hole, board) * 100:.1f}%    网络（{args.model}）猜 {guess(model, hole, board) * 100:.1f}%")
    elif args.truth:
        model, _ = load(path)
        r = truth(model, data(), args.truth)
        say(f"{r['n']} 手翻牌、转牌的考试例子，和抽 {r['samples']:,} 次的精确牌力比（单位：点）")
        say(f"  牌池里的答案（抽 {SAMPLES} 次）离它平均 {r['label'] * 100:.2f}")
        say(f"  网络（{args.model}）猜的离它平均 {r['net'] * 100:.2f}")
    else:
        show(say, args.dir)


if __name__ == "__main__":
    main()
