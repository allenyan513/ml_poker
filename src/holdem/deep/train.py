"""第四阶段第 5 步：在德州上正式训练。牌不分档，下注还是那几种固定的尺寸。

算法没有新东西：cfr.py 的 DeepCFR（攒着问），hunl.py 的编码器和网络（看牌的半截先练好、冻住）。
这里补的是“练得久”需要的三样：

    按时间训练、可以接着练   训练现场（三个样本池、遗憾网络、随机数状态）存在 checkpoint.pkl，
                            下次从断的地方继续。
    模型能存能取             平均打法的网络存成 policy.pt（自带下注方案和网络大小，读它不需要别的文件）；
                            训练到 30 秒、1 分钟、2 分钟……各留一份快照。
    量得出进步               曲线：每份快照和乱打的对手、和表格 AI 各打几万手。
                            再加一把更严的尺子：专门练一个针对它的对手，看每手能被赢走多少。

文件都在 data/models/<下注方案>-deep/ 下（不进版本库）。

    uv run --group ml deep train              # 看练到哪了：训练表、曲线、翻前打法
    uv run --group ml deep train 16           # 再练 16 分钟（接着上次的；加 --fresh 重新开始）
    uv run --group ml deep train --curve      # 每份快照和乱打、和表格 AI 各打 2 万手
    uv run --group ml deep train --exploit    # 练一个针对它的对手；同样的办法也量一下表格 AI
"""

from __future__ import annotations

import json
import os
import pickle
import random
import time
from pathlib import Path

import torch

from ..betting import Rules
from ..blueprint import _clock
from ..hunl import describe_rules
from ..preflop import CLASSES
from ..toy.cfr import regret_matching
from .cfr import DeepCFR, parameters
from .hunl import (NetPlayer, StateEncoder, blueprint_for, duel, load_reader, raw_cards, raw_game, reader_path,
                   table_player, trainable)

MARKS = (30, 60, 120, 240, 480, 960, 1920, 3840, 7680, 15360)   # 训练到这些秒数时各留一份快照

# 每一轮每个玩家抽样几次、遗憾网络每次从头练几步；打法网络练几步、每步看几个例子；每个样本池最多留多少例子。
# 打法网络每步看的例子比遗憾网络（512 个）多得多：量出来这样它才学得准（数字见 README）
SETTINGS = {"traversals": 10_000, "steps": 2000, "policy_steps": 20_000, "policy_batch": 4096,
            "capacity": 1_000_000}


def tag(rules: Rules) -> str:
    return f"{rules.sizes}{rules.cap}-deep"


def default_dir(rules: Rules, folder: Path | None = None) -> Path:
    from .strength import default_dir as models
    return (folder or models()) / tag(rules)


# ---- 模型：存、取 ----

def _write(path: Path, save) -> None:
    """先写到旁边的临时文件再改名：写到一半被打断，原来的文件还在。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp)
    os.replace(tmp, path)


def _dump(thing, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(thing, f, protocol=pickle.HIGHEST_PROTOCOL)


def save_policy(path: Path, meta: dict, policy) -> None:
    _write(path, lambda tmp: torch.save({"meta": meta, "state": policy.state_dict()}, tmp))


def load_policy(path: Path) -> tuple[dict, NetPlayer]:
    """读一个存下来的打法网络，返回（说明，能上桌的 NetPlayer）。网络多大、下注方案是什么，都写在文件里。"""
    saved = torch.load(path, weights_only=True)
    meta = saved["meta"]
    encoder = StateEncoder(Rules(sizes=meta["sizes"], cap=meta["cap"]), width=meta["width"], dim=meta["dim"])
    policy = encoder.network(len(encoder.actions))
    policy.load_state_dict(saved["state"])
    return meta, NetPlayer(policy, encoder)


# ---- 训练 ----

class Trainer:
    """按时间训练，随时能停，下次接着练。"""

    def __init__(self, rules: Rules, folder: Path, reader: dict | None, seed: int = 1, **settings):
        self.rules, self.folder = rules, folder
        self.encoder = StateEncoder(rules, reader=reader)
        self._build(seed, {**SETTINGS, **settings})
        self.elapsed = 0.0   # 训练了多少秒：只算抽样和训练遗憾网络，不算留快照
        self.history: list[list] = []   # 每份快照一行：轮数、秒、遗憾样本数、打法样本数

    def _build(self, seed: int, settings: dict) -> None:
        self.seed, self.settings = seed, settings
        self.solver = DeepCFR(raw_game(self.rules), encoder=self.encoder, traversals=settings["traversals"],
                              steps=settings["steps"], capacity=settings["capacity"], seed=seed, batched=True)

    def meta(self) -> dict:
        solver = self.solver
        return {"sizes": self.rules.sizes, "cap": self.rules.cap, "width": self.encoder.hidden,
                "dim": self.encoder.dim, "actions": list(self.encoder.actions), "seed": self.seed,
                "iterations": solver.iterations, "walks": solver.iterations * solver.traversals,
                "seconds": round(self.elapsed, 1), "settings": self.settings, "history": self.history}

    def resume(self) -> bool:
        """有上次的训练现场就读回来，返回 True。设置（每轮抽样几次等）以上次的为准。"""
        path = self.folder / "checkpoint.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            saved = pickle.load(f)
        if (saved["seed"], saved["settings"]) != (self.seed, self.settings):
            self._build(saved["seed"], saved["settings"])
        self.solver.restore(saved["solver"])
        self.elapsed, self.history = saved["elapsed"], saved["history"]
        return True

    def snapshot(self) -> float:
        """留一份快照：训练打法网络（所有轮次的平均打法），存模型，再存训练现场。返回花了多少秒。"""
        started = time.perf_counter()
        solver = self.solver
        policy = solver.average_net(self.settings["policy_steps"], self.settings["policy_batch"])
        self.history.append([solver.iterations, round(self.elapsed, 1),
                             solver.regrets[0].seen + solver.regrets[1].seen, solver.played.seen])
        meta = self.meta()
        save_policy(self.folder / "snapshots" / f"{solver.iterations:06d}.pt", meta, policy)
        save_policy(self.folder / "policy.pt", meta, policy)
        state = {"solver": solver.state(), "elapsed": self.elapsed, "history": self.history,
                 "settings": self.settings, "seed": self.seed}
        _write(self.folder / "checkpoint.pkl", lambda tmp: _dump(state, tmp))
        _write(self.folder / "training.json",
               lambda tmp: tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"))
        return time.perf_counter() - started

    def train(self, seconds: float, say=None, marks=MARKS) -> None:
        """再训练 seconds 秒。到了 marks 里的时间点留快照，结束时也留一份。"""
        solver = self.solver
        stop = self.elapsed + seconds
        pending = [m for m in marks if self.elapsed < m < stop] + [stop]
        if say:
            say(HEAD)
        for mark in pending:
            while self.elapsed < mark:
                started = time.perf_counter()
                solver.step()
                self.elapsed += time.perf_counter() - started
            if self.history and self.history[-1][0] == solver.iterations:
                continue   # 上一份快照之后一轮都没练（两个时间点挨得太近），不用再留
            spent = self.snapshot()
            if say:
                say(_row(self.history[-1], solver.traversals) + f"    （留快照 {spent:.0f} 秒）")


HEAD = f"  {'训练了':>7}{'轮数':>8}{'抽样次数':>10}{'遗憾样本':>12}{'打法样本':>12}"


def _row(line, traversals: int) -> str:
    n, secs, regrets, played = line
    return f"  {_clock(secs):>9}{n:>10,}{n * traversals:>14,}{regrets:>16,}{played:>16,}"


# ---- 量尺一：每份快照和乱打、和表格 AI 对打 ----

def _arena(rules: Rules, pool_path: Path):
    """对打用的桌子：牌里带着分档，表格 AI 和针对者查得到；网络只看真牌。"""
    from ..abstraction import Abstracted, Pool
    return Abstracted(rules, 10, Pool.load(Path(pool_path)))


def _curve_job(args) -> list:
    sizes, cap, pool_path, path, deals, seed = args
    torch.set_num_threads(1)
    rules = Rules(sizes=sizes, cap=cap)
    arena, found = _arena(rules, pool_path), blueprint_for(rules)
    meta, player = load_policy(Path(path))
    row = [meta["iterations"], meta["seconds"], *duel(arena, player, None, deals, random.Random(seed + 1))]
    if found:
        row += duel(arena, player, table_player(found[1]), deals, random.Random(seed + 2))
    return row


def _map(job, jobs: list, workers: int | None) -> list:
    """几件互不相干的事，分给几个进程同时做（workers=1 就在本进程里做）。"""
    if workers == 1 or len(jobs) < 2:
        return [job(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(len(jobs), workers or max(1, (os.cpu_count() or 2) - 2))) as pool:
        return pool.map(job, jobs)


def curve(rules: Rules, folder: Path, pool_path: Path, deals: int, seed: int = 1, workers: int | None = None,
          say=None) -> dict:
    """每份快照各打 deals 手（每手换位置打两遍）。结果存到 curve.json。"""
    paths = sorted((folder / "snapshots").glob("*.pt"))
    if say:
        say(f"{len(paths)} 份快照，各和乱打的对手、和表格 AI 打 {deals:,} 手（每手换位置打两遍）……")
    rows = _map(_curve_job, [(rules.sizes, rules.cap, str(pool_path), str(p), deals, seed) for p in paths], workers)
    result = {"deals": deals, "rows": rows}
    _write(folder / "curve.json", lambda tmp: tmp.write_text(json.dumps(result, indent=1), encoding="utf-8"))
    return result


def show_curve(folder: Path, say) -> None:
    path = folder / "curve.json"
    if not path.exists():
        say("还没有量过曲线。运行：pnpm poker:deep train --curve")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    rows = saved["rows"]
    rival = any(len(row) > 4 for row in rows)
    say(f"曲线：每份快照打 {saved['deals']:,} 手，平均每手赢多少个大盲（± 是一个标准误差）。")
    say(f"  {'训练了':>7}{'轮数':>8}    {'对乱打':<16}" + ("对表格 AI" if rival else ""))
    for row in rows:
        n, secs, easy, easy_error = row[:4]
        line = f"  {_clock(secs):>9}{n:>10,}    {f'{easy:+.2f} ±{easy_error:.2f}':<19}"
        if len(row) > 4:
            line += f"{row[4]:+.2f} ±{row[5]:.2f}  " + "█" * max(0, round(-20 * row[4]))
        say(line)
    if rival:
        say("  （对表格 AI 是负的 = 每手输给它这么多；条越短越好。）")


# ---- 量尺二：专门练一个针对它的对手 ----

class Exploiter:
    """针对一个固定打法的对手，和 blueprint.py 里的同名类是同一个办法：对手不学习，自己照常算遗憾。

    区别只是“被针对的一方”换成了能上桌的打法（play 用的那种：给局面，回各动作的概率），所以也能针对网络。
    针对者自己看分了档的牌、查表学习，所以它找到的只是漏洞的一部分：量出来的是下限。
    """

    def __init__(self, game, frozen, seed: int | None = None):
        self.game, self.frozen = game, frozen
        self.rng = random.Random(seed)
        self.regret: dict[str, dict[str, float]] = {}
        self.iterations = 0

    def run(self, iterations: int) -> None:
        game, rng = self.game, self.rng
        root = game.root()
        for _ in range(iterations):
            for me in (0, 1):
                self._walk(game.next(root, game.draw(root, rng)), me)
            self.iterations += 1

    def _walk(self, s, me: int) -> float:
        game = self.game
        if game.is_over(s):
            return game.payoff(s)[me]
        if game.player(s) != me:   # 被针对的一方：按它固定的打法抽一个动作
            probs = self.frozen(game, s) if self.frozen else None
            if probs:
                a = self.rng.choices(list(probs), weights=list(probs.values()))[0]
            else:
                a = self.rng.choice(game.actions(s))
            return self._walk(game.next(s, a), me)
        key = game.infoset(s)
        regret = self.regret.get(key)
        if regret is None:
            regret = self.regret[key] = {a: 0.0 for a in game.actions(s)}
        probs = regret_matching(regret)
        gain = {a: self._walk(game.next(s, a), me) for a in probs}
        node = sum(pr * gain[a] for a, pr in probs.items())
        for a in probs:
            regret[a] += gain[a] - node
        return node

    def player(self):
        """练完以后的打法：每个决策点只做累计下来最不后悔的那个动作。"""
        return table_player({key: {max(r, key=r.get): 1} for key, r in self.regret.items()})


def _exploit_job(args) -> tuple[float, float]:
    sizes, cap, pool_path, who, iterations, deals, seed = args
    torch.set_num_threads(1)
    rules = Rules(sizes=sizes, cap=cap)
    arena = _arena(rules, pool_path)
    if who == "random":
        frozen = None
    elif who == "table":
        frozen = table_player(blueprint_for(rules)[1])
    else:
        frozen = load_policy(Path(who))[1]
    rival = Exploiter(arena, frozen, seed)
    rival.run(iterations)
    return duel(arena, rival.player(), frozen, deals, random.Random(seed + 1))


def exploit(rules: Rules, folder: Path, pool_path: Path, iterations: int, deals: int, seed: int = 1,
            workers: int | None = None, say=None) -> dict:
    """针对最新的模型练一个对手；同样的办法、同样的轮数，也针对表格 AI 和乱打的各练一个，当参照。"""
    meta = torch.load(folder / "policy.pt", weights_only=True)["meta"]
    names = [("网络（看真牌）", str(folder / "policy.pt"))]
    if blueprint_for(rules):
        names.append(("表格 AI（牌分 10 档）", "table"))
    names.append(("乱打", "random"))
    if say:
        say(f"针对者各练 {iterations:,} 轮（它看 10 档的牌、查表学习），再各打 {deals:,} 手……")
    results = _map(_exploit_job, [(rules.sizes, rules.cap, str(pool_path), who, iterations, deals, seed)
                                  for _, who in names], workers)
    result = {"iterations": iterations, "deals": deals, "model": [meta["iterations"], meta["seconds"]],
              "rows": [[name, *found] for (name, _), found in zip(names, results)]}
    _write(folder / "exploit.json",
           lambda tmp: tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"))
    return result


def show_exploit(folder: Path, say) -> None:
    from ..toy.play import _pad

    path = folder / "exploit.json"
    if not path.exists():
        say("还没有练过针对它的对手。运行：pnpm poker:deep train --exploit")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    say(f"被针对：针对者练 {saved['iterations']:,} 轮后，平均每手从它身上赢走多少个大盲"
        f"（量的是练了 {_clock(saved['model'][1])} 的模型；越小越好）。")
    for name, mean, error in saved["rows"]:
        say(f"  {_pad(name, 24)}{mean:+.2f} ±{error:.2f}")


# ---- 看学到了什么 ----

def spot(player: NetPlayer, key: str) -> dict[str, float]:
    """决策点 key（真牌 + 动作串）上，各动作的概率。"""
    encoder = player.encoder
    acts = encoder.tree.expand(encoder.tree.at(key.partition(":")[2])).actions
    with torch.no_grad():
        out = player.policy(torch.from_numpy(encoder.encode(key))[None])[0]
    return dict(zip(acts, torch.softmax(out[[player.slot[a] for a in acts]], 0).tolist()))


def preflop_grid(player: NetPlayer, history: str, actions: str) -> list[list[float]]:
    """13×13 的起手牌表：每类牌挑一手具体的牌（同花用两张黑桃，其余用黑桃配红桃）去问网络。"""
    ranks = "AKQJT98765432"
    cells = [[0.0] * 13 for _ in range(13)]
    for name in CLASSES:
        hi, lo = ranks.index(name[0]), ranks.index(name[1])
        r, c = (hi, lo) if name.endswith("s") or hi == lo else (lo, hi)   # 同花在右上，不同花在左下
        first, second = 4 * (12 - hi), 4 * (12 - lo) + (0 if name.endswith("s") else 1)
        probs = spot(player, raw_cards((first, second), ()) + ":" + history)
        cells[r][c] = sum(v for a, v in probs.items() if a in actions)
    return cells


def show(rules: Rules, folder: Path, say) -> None:
    from ..toy.play import _grid

    path = folder / "policy.pt"
    if not path.exists():
        say(f"还没有训练过这个方案（{folder}）。先运行：pnpm poker:deep train 分钟数")
        return
    meta, player = load_policy(path)
    say(f"模型：{describe_rules(rules)}；牌不分档，网络直接看牌。")
    say(f"训练了 {_clock(meta['seconds'])}，{meta['iterations']:,} 轮，每轮两个玩家各抽样 "
        f"{meta['settings']['traversals']:,} 次；网络 {parameters(player.policy):,} 个参数。")
    say()
    say(HEAD)
    for line in meta["history"]:
        say(_row(line, meta["settings"]["traversals"]))
    say()
    show_curve(folder, say)
    say()
    show_exploit(folder, say)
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
        _grid(say, preflop_grid(player, history, actions))


# ---- 命令行 ----

def main(argv=None, out=None) -> None:
    import argparse
    import shutil
    import sys

    from ..abstraction import default_pool_path

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="deep train", description="在德州上正式训练 Deep CFR（牌不分档），存模型、量曲线")
    parser.add_argument("minutes", nargs="?", type=float, metavar="分钟", help="再训练几分钟（接着上次的）；不写就只看结果")
    parser.add_argument("--fresh", action="store_true", help="丢掉以前练的，重新开始")
    parser.add_argument("--curve", nargs="?", const=20_000, type=int, metavar="手数",
                        help="每份快照和乱打、和表格 AI 各打几手（默认 2 万）")
    parser.add_argument("--exploit", nargs="?", const=100_000, type=int, metavar="轮数",
                        help="练一个针对最新模型的对手（默认 10 万轮），看每手能被赢走多少")
    parser.add_argument("--deals", type=int, default=20_000, metavar="手数", help="--exploit 练完以后打几手（默认 2 万）")
    parser.add_argument("--sizes", default="p", help="允许的下注尺寸（默认 p，和随代码带的表格 AI 一样）")
    parser.add_argument("--cap", type=int, default=3, help="每条街最多几次带尺寸的下注 / 加注（默认 3）")
    parser.add_argument("--traversals", type=int, metavar="次数", help=f"每一轮每个玩家抽样几次（默认 {SETTINGS['traversals']}）")
    parser.add_argument("--steps", type=int, metavar="步数", help=f"遗憾网络每次从头练几步（默认 {SETTINGS['steps']}）")
    parser.add_argument("--policy-steps", type=int, metavar="步数", help=f"留快照时打法网络练几步（默认 {SETTINGS['policy_steps']}）")
    parser.add_argument("--policy-batch", type=int, metavar="个数", help=f"打法网络每步看几个例子（默认 {SETTINGS['policy_batch']}）")
    parser.add_argument("--capacity", type=int, metavar="个数", help=f"每个样本池最多留多少例子（默认 {SETTINGS['capacity']}）")
    parser.add_argument("--workers", type=int, default=None, metavar="进程数", help="量曲线、练针对者时用几个进程")
    parser.add_argument("--pool", type=Path, default=None, help="牌池文件（默认 data/deal_pool.bin）")
    parser.add_argument("--dir", type=Path, default=None, help="模型放在哪个目录下（默认 data/models/）")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    try:
        rules = Rules(sizes=args.sizes, cap=args.cap)
    except ValueError as err:
        parser.error(str(err))
    chosen = {name: value for name in SETTINGS if (value := getattr(args, name)) is not None}
    numbers = [*chosen.values(), *(v for v in (args.curve, args.exploit, args.deals, args.workers) if v is not None)]
    if any(v < 1 for v in numbers) or (args.minutes is not None and args.minutes <= 0):
        parser.error("分钟数要大于 0；次数、步数、手数、轮数、进程数都至少是 1")
    torch.set_num_threads(1)   # 网络小，多线程反而慢
    folder = default_dir(rules, args.dir)
    pool_path = args.pool or default_pool_path()

    if args.minutes is not None:
        reader = load_reader(reader_path(args.dir))
        if reader is None:
            parser.error(f"还没有先练好的看牌部分（{reader_path(args.dir)}）。先运行：pnpm poker:deep holdem --reader")
        if args.fresh and folder.exists():
            shutil.rmtree(folder)
        trainer = Trainer(rules, folder, reader, args.seed, **chosen)
        resumed = trainer.resume()
        blank = trainer.solver._blank()
        say(f"正式训练：{trainer.solver.game.title}。")
        say(f"网络 {parameters(blank):,} 个参数，看牌的部分先练好了、冻住不动，要练的 {trainable(blank):,} 个。")
        s = trainer.settings
        say(f"每一轮：两个玩家各抽样 {s['traversals']:,} 次，遗憾网络从头练 {s['steps']:,} 步；"
            f"留快照时打法网络练 {s['policy_steps']:,} 步，每步 {s['policy_batch']:,} 个例子。")
        say((f"接着上次的练（已经练了 {_clock(trainer.elapsed)}，{trainer.solver.iterations} 轮）" if resumed
             else "从头开始") + f"，这次再练 {args.minutes:g} 分钟。")
        say()
        trainer.train(60 * args.minutes, say)
        say()
        say(f"模型存到了 {folder / 'policy.pt'}")
        say("量曲线：pnpm poker:deep train --curve      看学到了什么：pnpm poker:deep train")
        return
    if not (folder / "policy.pt").exists():
        say(f"还没有训练过这个方案（{folder}）。先运行：pnpm poker:deep train 分钟数")
        return
    if args.curve is not None or args.exploit is not None:
        if not pool_path.exists():
            parser.error(f"没有牌池：{pool_path}（先运行 pnpm poker:buckets --build 400000）")
        if args.curve is not None:
            curve(rules, folder, pool_path, args.curve, args.seed, args.workers, say)
            show_curve(folder, say)
        if args.exploit is not None:
            exploit(rules, folder, pool_path, args.exploit, args.deals, args.seed, args.workers, say)
            show_exploit(folder, say)
        return
    show(rules, folder, say)


if __name__ == "__main__":
    main()
