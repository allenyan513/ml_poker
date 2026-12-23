"""对打场：两个机器人在第一阶段的真引擎上单挑很多手，看谁赢、赢得显不显著。

为了把牌运压下去，用“重复牌局”：每手牌打两遍，第二遍两人交换底牌和位置。
好牌坏牌、先手后手，双方各拿一次，剩下的差别主要就是打法的差别。每手开始时两人的筹码都重置成 100 个大盲。

结果的单位是“每百手赢多少个大盲”，后面的 ± 是标准误差。平均数超过 2 倍误差，才算不是运气（95% 把握）。

    uv run arena                       # 蓝图 对 三种规则机器人，各 2 万手牌（每手打两遍）
    uv run arena --hero bp:p3-k10      # 换一个蓝图（data/blueprints/ 下的目录名）
    uv run arena --hero t --vs c,l     # 规则机器人之间也能打
    uv run arena --deals 2000          # 少打一点，快
    uv run --group ml arena --hero net --vs c,t,l,bp   # 第四阶段的网络（需要 PyTorch；也可以写 deep arena）
"""

from __future__ import annotations

import math
import random

from .agent import BlueprintBot, blueprint_path
from .blueprint import load_strategy
from .bots import STYLES, Bot, RandomBot
from .game import Game

STACK, SB, BB = 200, 1, 2
_LOADED: dict = {}  # 每个进程里蓝图文件只读一次


def label(spec: str) -> str:
    if spec in STYLES:
        return STYLES[spec].name
    if spec == "random":
        return "乱打"
    if spec == "net" or spec.startswith("net:"):
        return "网络" + (f"（{spec[4:]}）" if spec[4:] else "")
    return "蓝图" + (f"（{spec[3:]}）" if spec.startswith("bp:") else "")


def make_bot(spec: str, seed: int):
    """c / t / l 是三种规则机器人，random 是乱打，bp 是默认的蓝图，bp:名字 是指定的蓝图；
    net 是随代码带的网络，net:名字 是自己训练的（data/models/<名字>/）。"""
    if spec in STYLES:
        return Bot(spec, seed=seed)
    if spec == "random":
        return RandomBot(seed=seed)
    if spec == "bp" or spec.startswith("bp:"):
        path = blueprint_path(spec[3:] or None)
        if path not in _LOADED:
            if not path.exists():
                raise FileNotFoundError(f"没有蓝图文件：{path}")
            _LOADED[path] = load_strategy(path)
        meta, strategy = _LOADED[path]
        return BlueprintBot(strategy, meta, seed)
    if spec == "net" or spec.startswith("net:"):
        from .deep.agent import NetBot, policy_path   # 用到才装载 PyTorch：其余的机器人不需要它
        return NetBot.load(policy_path(spec[4:] or None), seed)
    raise ValueError(f"不认识的机器人：{spec}（可选 c、t、l、random、bp、bp:名字、net、net:名字）")


def play(bots, holes, board, button: int) -> tuple[int, int]:
    """打一手：bots[座位]，holes[座位]，返回两个座位各赢多少筹码。"""
    game = Game(["甲", "乙"], stack=STACK, sb=SB, bb=BB, button=button)
    game.start_hand(holes={0: list(holes[0]), 1: list(holes[1])}, board=list(board))
    while not game.hand_over:
        seat = game.to_act
        game.apply(bots[seat].act(game.view(seat)))
    return game.result.deltas


def _chunk(args) -> tuple[list[float], dict]:
    hero, villain, seed, deals = args
    rng = random.Random(seed)
    bots = (make_bot(hero, rng.random()), make_bot(villain, rng.random()))
    results = []
    for _ in range(deals):
        cards = rng.sample(range(52), 9)
        mine, theirs, board = cards[0:2], cards[2:4], cards[4:]
        first = play(bots, (mine, theirs), board, button=0)[0]
        second = play(bots, (theirs, mine), board, button=1)[0]   # 换底牌、换位置再打一遍
        results.append((first + second) / 2 / BB)
    return results, getattr(bots[0], "counts", {})


def match(hero: str, villain: str, deals: int, seed: int = 1, workers: int | None = None) -> dict:
    """hero 对 villain 打 deals 手牌（每手两遍）。返回 hero 平均每手赢多少个大盲、标准误差等。"""
    jobs = [(hero, villain, seed * 1_000_003 + i, min(250, deals - start))
            for i, start in enumerate(range(0, deals, 250))]
    if workers == 1 or len(jobs) == 1:
        parts = [_chunk(job) for job in jobs]
    else:
        from multiprocessing import Pool as Processes
        with Processes(workers) as procs:
            parts = procs.map(_chunk, jobs, chunksize=1)
    results = [r for part, _ in parts for r in part]
    counts: dict = {}
    for _, c in parts:
        for name, v in c.items():
            counts[name] = counts.get(name, 0) + v
    mean = sum(results) / len(results)
    spread = sum((r - mean) ** 2 for r in results) / max(1, len(results) - 1)
    return {"hero": hero, "villain": villain, "deals": len(results), "mean": mean,
            "se": math.sqrt(spread / len(results)), "counts": counts}


def verdict(mean: float, se: float) -> str:
    if se == 0 or abs(mean) < 2 * se:
        return "分不出输赢（差距在误差以内）"
    return ("赢" if mean > 0 else "输") + ("，非常显著" if abs(mean) > 4 * se else "，显著")


def main(argv=None, out=None, hero: str = "bp", vs: str = "c,t,l") -> None:
    import argparse
    import sys
    import time

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="arena", description="两个机器人在真引擎上单挑")
    parser.add_argument("--hero", default=hero,
                        help=f"主角（默认 {hero}）：bp 蓝图、bp:名字、net 网络（需要 PyTorch）、net:名字、c、t、l、random")
    parser.add_argument("--vs", default=vs, help=f"对手，逗号分开（默认 {vs}）")
    parser.add_argument("--deals", type=int, default=20_000, help="每个对手打多少手牌，每手打两遍（默认 2 万）")
    parser.add_argument("--workers", type=int, help="用几个进程（默认有几个核用几个）")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    villains = [v for v in args.vs.split(",") if v]
    try:
        for spec in [args.hero, *villains]:
            make_bot(spec, 0)
    except (ValueError, FileNotFoundError) as err:
        parser.error(str(err))
    except ImportError:
        parser.error("网络需要 PyTorch：用 uv run --group ml arena ...（或 pnpm poker:deep arena ...）")
    say(f"{label(args.hero)} 对 {len(villains)} 个对手，各 {args.deals:,} 手牌 × 2 遍（换底牌和位置），每手 100 个大盲重新开始。")
    say()
    say(f"  {'对手':<10}{'每百手赢（大盲）':>14}{'':4}{'结论'}")
    for villain in villains:
        started = time.perf_counter()
        r = match(args.hero, villain, args.deals, args.seed, args.workers)
        say(f"  {label(villain):<10}{100 * r['mean']:>+12.1f} ±{100 * r['se']:<6.1f}  {verdict(r['mean'], r['se'])}"
            f"   （{time.perf_counter() - started:.0f} 秒）")
        c = r["counts"]
        if c.get("decisions") and args.hero.startswith("net"):   # 网络什么牌都答得上来，只会走出下注树
            say(f"  {'':<10}  {label(args.hero)}行动 {c['decisions']:,} 次，其中 {c['off_tree'] / c['decisions']:.1%} "
                f"走出了它认识的下注树（改用保守打法）")
        elif c.get("decisions"):
            say(f"  {'':<10}  {label(args.hero)}行动 {c['decisions']:,} 次，其中 {c['off_tree'] / c['decisions']:.1%} 走出了蓝图，"
                f"{c['unseen'] / c['decisions']:.1%} 是蓝图没见过的决策点")


if __name__ == "__main__":
    main()
