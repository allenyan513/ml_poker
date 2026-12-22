"""训练：在“下注抽象 + 牌的抽象”的缩小版德州上跑抽样 CFR，把学到的打法存成一张表（蓝图）。

训练器就是 toy/mccfr.py，一行没改。这个文件管的是训练器外面的事：

- 按时间训练，训练到 15 秒、30 秒、1 分钟、2 分钟……（每次翻倍）各存一份当时的打法（快照）。
- 每到一个快照同时存一份完整的训练现场（遗憾表），下次可以接着练。
- 量尺。小游戏里用的可剥削度要把整棵树走遍，这里走不动，换一个办法：
  把蓝图**固定住**，另外训练一个专门针对它的对手（Exploiter），看这个对手平均每手能赢多少。
  蓝图越接近均衡，针对它的对手能赢的就越少。这个数是“至少能被赢这么多”：
  针对者练得不够久时会低估，但每个快照都给针对者同样多的轮数，所以可以互相比。

文件都在 apps/poker/data/blueprints/<方案>/ 下（不进 git）：
strategy.json.gz 最新的打法，snapshots/ 历次快照，checkpoint.pkl 训练现场，curve.json 量出来的曲线。

    uv run blueprint                     # 看训练到哪了、学到的打法
    uv run blueprint --train 16          # 再训练 16 分钟（有训练现场就接着练；--fresh 从头来）
    uv run blueprint --curve             # 给每个快照训练一个针对它的对手，画训练曲线
    uv run blueprint --sizes p --cap 3   # 换下注方案（-k 换档数），每个方案各存各的
"""

from __future__ import annotations

import gzip
import json
import math
import pickle
import random
import time
from pathlib import Path

from .abstraction import Abstracted, Pool, default_pool_path, play_hand
from .betting import ACTION_NAMES, Rules
from .hunl import describe_rules
from .preflop import CLASSES
from .toy.cfr import regret_matching
from .toy.mccfr import MCCFR

MARKS = tuple(15 * 2 ** i for i in range(20))  # 训练到第几秒存快照：15、30、60、120……


def tag(rules: Rules, k: int) -> str:
    return f"{rules.sizes or 'a'}{rules.cap}-k{k}"


def default_dir(rules: Rules, k: int) -> Path:
    return default_pool_path().parent / "blueprints" / tag(rules, k)


# ---- 打法存成文件 ----

def pack(strategy: dict) -> dict:
    """概率换成千分之几的整数，0 不存：文件小，读回来直接当权重用。"""
    out = {}
    for key, probs in strategy.items():
        row = {a: round(1000 * p) for a, p in probs.items()}
        out[key] = {a: v for a, v in row.items() if v} or {max(probs, key=probs.get): 1000}
    return out


def save_strategy(path: Path, meta: dict, strategy: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
        json.dump({"meta": meta, "strategy": pack(strategy)}, f, separators=(",", ":"))


def load_strategy(path: Path) -> tuple[dict, dict]:
    """返回 (说明, 打法)。打法：决策点 -> {动作: 权重}，权重是千分之几。"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data["meta"], data["strategy"]


# ---- 训练 ----

def total_regret(solver: MCCFR) -> float:
    """所有决策点上“最后悔的那个动作”的遗憾加起来，再除以轮数。训练在收敛的话它会往下走。"""
    return sum(max(0.0, max(r.values())) for r in solver.regret.values()) / max(1, solver.iterations)


class Trainer:
    def __init__(self, game: Abstracted, folder: Path, seed: int = 1):
        self.game, self.folder = game, folder
        self.solver = MCCFR(game, seed=seed)
        self.elapsed = 0.0  # 一共训练了多少秒（不算存盘的时间）
        self.history: list[list] = []  # [轮数, 秒, 走到过的决策点, 遗憾]

    def meta(self) -> dict:
        rules = self.game.rules
        return {"sizes": rules.sizes, "cap": rules.cap, "stack": rules.stack, "sb": rules.sb, "bb": rules.bb,
                "k": self.game.k, "iterations": self.solver.iterations, "seconds": round(self.elapsed, 1),
                "seen": len(self.solver.regret), "infosets": self.game.infoset_count(), "history": self.history}

    def resume(self) -> bool:
        path = self.folder / "checkpoint.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            saved = pickle.load(f)
        solver = self.solver
        solver.regret, solver.total = saved["regret"], saved["total"]
        solver.iterations, solver.nodes = saved["iterations"], saved["nodes"]
        solver.rng.setstate(saved["rng"])
        self.elapsed, self.history = saved["elapsed"], saved["history"]
        return True

    def snapshot(self) -> None:
        """存一份现在的打法（快照 + 最新），再存训练现场。"""
        solver = self.solver
        self.history.append([solver.iterations, round(self.elapsed, 1), len(solver.regret),
                             round(total_regret(solver), 3)])
        meta, learned = self.meta(), solver.average()
        save_strategy(self.folder / "snapshots" / f"{solver.iterations:010d}.json.gz", meta, learned)
        save_strategy(self.folder / "strategy.json.gz", meta, learned)
        with open(self.folder / "checkpoint.pkl", "wb") as f:
            pickle.dump({"regret": solver.regret, "total": solver.total, "iterations": solver.iterations,
                         "nodes": solver.nodes, "rng": solver.rng.getstate(), "elapsed": self.elapsed,
                         "history": self.history}, f, protocol=pickle.HIGHEST_PROTOCOL)

    def train(self, seconds: float, say=None, marks=MARKS) -> None:
        """再训练 seconds 秒。到了 marks 里的时间点存快照，结束时也存一次。"""
        solver = self.solver
        stop = self.elapsed + seconds
        pending = [m for m in marks if self.elapsed < m < stop] + [stop]
        if say:
            say(f"  {'训练了':>8}{'轮数':>12}{'走到过的决策点':>14}{'遗憾':>10}")
        for mark in pending:
            started = time.perf_counter()
            base = self.elapsed
            while self.elapsed < mark:
                solver.run(50)
                self.elapsed = base + time.perf_counter() - started
            self.snapshot()
            if say:
                n, secs, seen, regret = self.history[-1]
                say(f"  {_clock(secs):>10}{n:>14,}{seen:>12,} ({seen / self.game.infoset_count():>4.0%}){regret:>12,.1f}")


def _clock(seconds: float) -> str:
    return f"{seconds:.0f} 秒" if seconds < 90 else f"{seconds / 60:.0f} 分钟"


# ---- 量尺：专门针对它的对手 ----

class Exploiter:
    """针对一个固定打法 frozen 的对手。和抽样 CFR 只差一点：对手不学习，永远按 frozen 打。"""

    def __init__(self, game, frozen: dict, seed: int | None = None):
        self.game, self.frozen = game, frozen
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[str, float]] = {}
        self.iterations = 0

    def run(self, iterations: int) -> None:
        game, rng = self.game, self.rng
        root = game.root()
        for _ in range(iterations):
            for me in (0, 1):  # 两个位置各练一次
                self._walk(game.next(root, game.draw(root, rng)), me)
            self.iterations += 1

    def _walk(self, s, me: int) -> float:
        game = self.game
        if game.is_over(s):
            return game.payoff(s)[me]
        key = game.infoset(s)
        if game.player(s) != me:  # 被针对的一方：按固定的打法抽一个动作
            probs = self.frozen.get(key)
            if probs:
                a = self.rng.choices(list(probs), weights=list(probs.values()))[0]
            else:
                a = self.rng.choice(game.actions(s))
            return self._walk(game.next(s, a), me)
        regret = self.regret.get(key)
        if regret is None:
            regret = self.regret[key] = {a: 0.0 for a in game.actions(s)}
        probs = regret_matching(regret)
        gain = {a: self._walk(game.next(s, a), me) for a in probs}
        node = sum(pr * gain[a] for a, pr in probs.items())
        for a in probs:
            regret[a] += gain[a] - node
        return node

    def strategy(self) -> dict:
        """练完以后的打法：每个决策点只做累计下来最不后悔的那个动作。"""
        return {key: {max(r, key=r.get): 1} for key, r in self.regret.items()}


def duel(game, a: dict | None, b: dict | None, deals: int, rng: random.Random) -> tuple[float, float]:
    """a 对 b。每手牌打两遍，两人换位置各坐一次，抵消牌运。返回 a 平均每手赢多少个大盲，和这个数的标准误差。"""
    root = game.root()
    total = squares = 0.0
    for _ in range(deals):
        deal = game.draw(root, rng)
        won = (play_hand(game, (a, b), rng, deal)[0] + play_hand(game, (b, a), rng, deal)[1]) / 2
        total += won
        squares += won * won
    mean = total / deals
    return mean, math.sqrt(max(0.0, squares / deals - mean * mean) / deals)


def exploit(game, frozen: dict, iterations: int, deals: int, seed: int = 1) -> tuple[float, float]:
    """训练一个针对 frozen 的对手，返回它平均每手赢多少个大盲（和标准误差）。"""
    rival = Exploiter(game, frozen, seed)
    rival.run(iterations)
    return duel(game, rival.strategy(), frozen, deals, random.Random(seed + 1))


def _curve_job(args) -> tuple[int, float, float, float]:
    sizes, cap, k, pool_path, path, iterations, deals, seed = args
    game = Abstracted(Rules(sizes=sizes, cap=cap), k, Pool.load(Path(pool_path)))
    if path is None:  # 乱打的对手，当参照
        return 0, 0.0, *exploit(game, {}, iterations, deals, seed)
    meta, frozen = load_strategy(Path(path))
    return meta["iterations"], meta["seconds"], *exploit(game, frozen, iterations, deals, seed)


def curve(rules: Rules, k: int, folder: Path, pool_path: Path, iterations: int, deals: int,
          workers: int | None = None, say=None) -> list[list]:
    """每个快照各训练一个针对它的对手（同样的轮数），结果存进 curve.json。"""
    paths = [None] + sorted((folder / "snapshots").glob("*.json.gz"))
    jobs = [(rules.sizes, rules.cap, k, str(pool_path), p and str(p), iterations, deals, 1) for p in paths]
    if workers == 1:
        rows = [_curve_job(job) for job in jobs]
    else:
        from multiprocessing import Pool as Processes
        with Processes(workers) as procs:
            rows = procs.map(_curve_job, jobs, chunksize=1)
    rows = [list(row) for row in sorted(rows)]
    with open(folder / "curve.json", "w", encoding="utf-8") as f:
        json.dump({"iterations": iterations, "deals": deals, "rows": rows}, f)
    if say:
        show_curve(folder, say)
    return rows


# ---- 给人看的 ----

def show_curve(folder: Path, say) -> None:
    path = folder / "curve.json"
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    say(f"训练曲线：把每个快照固定住，训练一个专门针对它的对手（{data['iterations']:,} 轮），"
        f"再打 {2 * data['deals']:,} 手，看对手每手赢多少个大盲。越少越好。")
    say()
    say(f"  {'蓝图训练了':<12}{'轮数':>12}{'被针对时每手输':>14}")
    top = max(row[2] for row in data["rows"])
    for n, secs, gain, se in data["rows"]:
        label = "没训练（乱打）" if n == 0 else _clock(secs)
        bar = "█" * max(0, round(40 * math.log10(max(gain, 0.01) / 0.01) / math.log10(max(top, 0.02) / 0.01)))
        note = "（这个针对者找不到漏洞了）" if gain < 2 * se else ""
        say(f"  {label:<14}{n:>14,}{gain:>10.2f} ±{se:.2f}  {bar}{note}")
    say()
    say("  （横条是对数刻度：短一格大约是少 15%。± 是打牌的运气带来的误差。）")
    say("  （这个数是“至少能被赢这么多”。到 0 附近说明练这么多轮的针对者已经量不出来，不等于没有漏洞；")
    say("    想量得更细，用 --curve 给针对者更多轮数。）")


def _share(strategy: dict, key: str, actions: str) -> float | None:
    probs = strategy.get(key)
    if not probs:
        return None
    return sum(v for a, v in probs.items() if a in actions) / sum(probs.values())


def _preflop_grid(strategy: dict, history: str, actions: str) -> list[list[float]]:
    ranks = "AKQJT98765432"
    cells = [[0.0] * 13 for _ in range(13)]
    for name in CLASSES:
        hi, lo = ranks.index(name[0]), ranks.index(name[1])
        r, c = (hi, lo) if name.endswith("s") or hi == lo else (lo, hi)  # 同花在右上，不同花在左下
        cells[r][c] = _share(strategy, f"{name}:{history}", actions) or 0.0
    return cells


def show(rules: Rules, k: int, folder: Path, say) -> None:
    from .toy.play import _grid

    path = folder / "strategy.json.gz"
    if not path.exists():
        say(f"还没有训练过这个方案（{folder}）。先运行 blueprint --train 分钟数")
        return
    meta, strategy = load_strategy(path)
    say(f"蓝图：{describe_rules(rules)}；翻牌后每条街 {k} 档")
    say(f"训练了 {_clock(meta['seconds'])}，{meta['iterations']:,} 轮；"
        f"决策点 {meta['infosets']:,} 个，走到过 {meta['seen']:,} 个（{meta['seen'] / meta['infosets']:.0%}）")
    say()
    say(f"  {'训练了':>8}{'轮数':>12}{'走到过的决策点':>14}{'遗憾':>10}")
    for n, secs, seen, regret in meta["history"]:
        say(f"  {_clock(secs):>10}{n:>14,}{seen:>12,} ({seen / meta['infosets']:>4.0%}){regret:>12,.1f}")
    say()
    show_curve(folder, say)
    raises = "".join(a for a in "thqpda" if a in rules.sizes or a == "a")
    say()
    say("翻前，每格是这类牌做这个动作的频率（%），· 是从不。对角线是对子，右上同花，左下不同花。")
    for history, actions, title in (("", raises, "小盲第一个动作：加注（含全下）"), ("", "f", "小盲第一个动作：弃牌"),
                                    ("p", raises, "大盲面对小盲加注到 3 个大盲：再加注（含全下）"),
                                    ("p", "f", "大盲面对小盲加注到 3 个大盲：弃牌")):
        if history and "p" not in rules.sizes:
            continue
        say()
        say(f"  {title}")
        _grid(say, _preflop_grid(strategy, history, actions))
    line = "pc/xx/xx/" if "p" in rules.sizes else "cx/xx/xx/"
    say()
    say(f"河牌，动作串 {line}（翻牌、转牌都过牌），每档一行：")
    say(f"  {'档':<5}{'大盲先行动：下注':<24}{'小盲面对最大的非全下下注：跟注或加注'}")
    big = [a for a in "dpqht" if a in rules.sizes]
    for b in range(k):
        bet = _share(strategy, f"b{b}:{line}", raises)
        call = _share(strategy, f"b{b}:{line}{big[0]}", "c" + raises) if big else None
        cells = [f"{'没走到' if v is None else f'{v:>4.0%}  ' + '█' * round(16 * v):<24}" for v in (bet, call)]
        say(f"  b{b:<6}{cells[0]}{cells[1]}")


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="blueprint", description="训练蓝图策略")
    parser.add_argument("--sizes", default="hp", help="下注尺寸（默认 hp）")
    parser.add_argument("--cap", type=int, default=3, help="每条街最多几次带尺寸的下注 / 加注（默认 3）")
    parser.add_argument("-k", "--k", type=int, default=10, help="翻牌后每条街分几档（默认 10）")
    parser.add_argument("--train", type=float, metavar="分钟", help="再训练这么多分钟")
    parser.add_argument("--fresh", action="store_true", help="不接着上次的训练现场，从头来（会删掉这个方案已有的快照）")
    parser.add_argument("--curve", type=int, nargs="?", const=200_000, metavar="轮数",
                        help="给每个快照训练一个针对它的对手（默认各 20 万轮），画训练曲线")
    parser.add_argument("--deals", type=int, default=100_000, help="量的时候打多少手牌（每手打两遍，默认 10 万）")
    parser.add_argument("--pool", type=Path, help="牌池文件（默认 data/deal_pool.bin）")
    parser.add_argument("--dir", type=Path, help="存在哪个目录（默认 data/blueprints/<方案>）")
    parser.add_argument("--workers", type=int, help="量的时候用几个进程（默认有几个核用几个）")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    folder = args.dir or default_dir(rules, args.k)
    pool_path = args.pool or default_pool_path()
    if args.train is None and args.curve is None:
        show(rules, args.k, folder, say)
        return
    if not pool_path.exists():
        parser.error(f"没有牌池（{pool_path}）。先运行 buckets --build")
    if args.train is not None:
        game = Abstracted(rules, args.k, Pool.load(pool_path))
        trainer = Trainer(game, folder, args.seed)
        if args.fresh and folder.exists():
            for old in [*folder.glob("snapshots/*.json.gz"), *folder.glob("*.json*"), *folder.glob("*.pkl")]:
                old.unlink()
        resumed = not args.fresh and trainer.resume()
        say(f"{game.title}")
        say(f"决策点 {game.infoset_count():,} 个。" + (f"接着上次的练（已经练了 {_clock(trainer.elapsed)}，"
                                                   f"{trainer.solver.iterations:,} 轮）。" if resumed else "从头开始。"))
        trainer.train(60 * args.train, say)
        say(f"存在 {folder}")
    if args.curve is not None:
        if not (folder / "snapshots").exists():
            parser.error(f"还没有快照（{folder}）。先运行 blueprint --train 分钟数")
        curve(rules, args.k, folder, pool_path, args.curve, args.deals, args.workers, say)


if __name__ == "__main__":
    main()
