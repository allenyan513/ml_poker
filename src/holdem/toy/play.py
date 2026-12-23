"""小游戏的命令行：列出所有决策点，或者坐下来和一个固定策略对打。

    uv run toy kuhn --list              # 列出 12 个决策点
    uv run toy kuhn                     # 和乱打的对手玩
    uv run toy kuhn --opponent answer   # 和教科书最优解玩
    uv run toy kuhn --measure           # 量几套策略的可剥削度
    uv run toy kuhn --measure honest    # 再看最会针对“老实人”的打法长什么样
    uv run toy kuhn --train             # 用 CFR 训练 10 万轮，存下学到的策略
    uv run toy kuhn --opponent cfr      # 和 CFR 学出来的策略玩
    uv run toy kuhn --show              # 看它学到了什么：和教科书对照、诈唬实验、训练曲线
    uv run toy leduc ...                # 同样的命令换成 Leduc 扑克（决策点多，默认只列第一轮，--all 列全部）
    uv run toy leduc --train --algo mccfr   # 换成抽样的 CFR 来训练
    uv run toy leduc --deck 13 --race 20    # 13 种点数的大树上，两种算法各跑 20 秒比一比
    uv run toy pushfold --train             # 翻前全下或弃牌（每人 10 个大盲），学出 13×13 的起手牌表
    uv run toy pushfold --show --stack 20   # 换成 20 个大盲再看（要先 --train --stack 20）
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import unicodedata
from pathlib import Path

from .base import CHANCE, deal, expected_value, infosets, reach, sample, size, uniform
from .cfr import CFR
from .exploit import best_response, exploitability
from .kuhn import Kuhn
from .leduc import DECKS, Leduc
from .mccfr import MCCFR
from .pushfold import PUBLIC_RANGE, PUBLIC_SHARE, PushFold, grid, parse_range, share

GAMES = {"kuhn": Kuhn, "leduc": Leduc, "pushfold": PushFold}
ALGOS = {"cfr": "CFR", "mccfr": "抽样 CFR", "deep": "Deep CFR"}
TRAINED_ELSEWHERE = {"deep": "pnpm poker:deep"}  # 这里只能看它、和它打；训练要用 PyTorch，在 holdem/deep/ 里
RULES = {
    "kuhn": "规则：3 张牌 J < Q < K，每人发 1 张。各放 1 个底注，只有一轮下注，每次只能下 1 个。\n"
            "      没人下注摊牌赢 1；下注被跟后摊牌赢 2；弃牌的人输 1。",
    "leduc": "规则：6 张牌，J、Q、K 各两张，每人发 1 张，各放 1 个底注。\n"
             "      第一轮每次下 2，然后翻 1 张公共牌，第二轮每次下 4；每轮最多下注一次、加注一次。\n"
             "      摊牌：和公共牌成对的赢；都没成对比大小；底牌相同平分。",
    "pushfold": "规则：单挑德州，只打翻前。小盲（先手）放 0.5，大盲放 1。小盲只能全下或弃牌；\n"
                "      小盲全下后，大盲只能跟注或弃牌。跟注后摊牌，输赢按两手牌的胜率折算成平均值。",
}


def _pick(keys, everything: bool) -> tuple[list[str], int]:
    """决策点太多时默认只列第一轮的（编号里没有 /）。返回 (要列的, 没列的个数)。"""
    keys = list(keys)
    if everything or len(keys) <= 40:
        return keys, 0
    first = [k for k in keys if "/" not in k]
    return first, len(keys) - len(first)


def _mix(game, acts, probs) -> str:
    """一个决策点上的打法写成一小段字。两个动作时只写主动的那个，多了就全写。"""
    if len(acts) == 2:
        return f"{game.action_names[acts[-1]]} {probs[acts[-1]]:.1%}"
    return " ".join(f"{game.action_names[a]}{probs[a]:.0%}" for a in acts)


def _width(text: str) -> int:
    """在终端里占几格：汉字算两格。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _grid(say, cells, names: bool = False) -> None:
    """打印 13×13 的起手牌表。cells 是 0~1 的频率；names=True 时改为打印每格是哪类牌。"""
    ranks = "AKQJT98765432"
    say("      " + "".join(f"{r:<4}" for r in ranks).rstrip())
    for r, row in enumerate(cells):
        line = []
        for c, v in enumerate(row):
            if names:
                a, b = ranks[r], ranks[c]
                line.append(f"{a + b if r == c else a + b + 's' if r < c else b + a + 'o':<4}")
            else:
                line.append(f"{'·' if v < 0.005 else round(v * 100):<4}")
        say(f"    {ranks[r]} " + "".join(line).rstrip())


def _pushfold_show(game, learned, say) -> None:
    """全下或弃牌：两张 13×13 的表，再和公开的答案对照。"""
    say()
    say("每格是这类牌做这个动作的频率（%），· 是从不。对角线是对子，右上是同花，左下是不同花。")
    for suffix, action, who in (("", "p", "小盲全下"), ("p", "c", "大盲跟注（面对全下）")):
        say()
        say(f"  {who}：占所有起手牌的 {share(learned, suffix, action):.1%}")
        _grid(say, grid(learned, suffix, action))
    stack = int(game.stack) if game.stack == int(game.stack) else None
    if stack in PUBLIC_SHARE:
        push, call = PUBLIC_SHARE[stack]
        say()
        say(f"公开的答案（{stack} 个大盲）：小盲全下 {push}%，大盲跟注 {call}%。不同程序之间会有 0.5% 左右的出入。")
    if stack in PUBLIC_RANGE:
        for (suffix, action, who), text in zip((("", "p", "小盲全下"), ("p", "c", "大盲跟注")), PUBLIC_RANGE[stack]):
            ref = parse_range(text)
            mine = {key.split(":")[0]: probs[action] for key, probs in learned.items() if key.split(":")[1] == suffix}
            wrong = sorted((n for n, v in mine.items() if (v > 0.5) != (n in ref)), key=lambda n: game.sort_key(n + ":"))
            detail = "、".join(f"{n}（学到 {mine[n]:.0%}，答案{'做' if n in ref else '不做'}）" for n in wrong)
            say(f"  {who}：169 类里 {169 - len(wrong)} 类和答案一致" + (f"；不一致的：{detail}" if wrong else "。"))
        push, call = (parse_range(text) for text in PUBLIC_RANGE[stack])
        public = {}
        for key in learned:
            name, suffix = key.split(":")
            yes = 1.0 if name in (call if suffix else push) else 0.0
            public[key] = {"f": 1 - yes, "c" if suffix else "p": yes}
        say(f"  把公开答案原样放进同一把量尺：可剥削度 {exploitability(game, public):.4f}（学到的是 {exploitability(game, learned):.4f}）。")
        say("  两边都几乎没法被针对。对不上的都是边界上的牌：全下和弃牌差不多一样好，怎么选都行。")


def list_infosets(game, say, everything: bool = False) -> None:
    sets = infosets(game)
    order = getattr(game, "sort_key", lambda key: key)
    by_player = [sum(1 for p, _ in sets.values() if p == i) for i in (0, 1)]
    say(f"{game.title}一共有 {len(sets)} 个决策点（先手 {by_player[0]} 个，后手 {by_player[1]} 个）。")
    say("决策点 = 轮到某人时他看得到的全部信息：自己的牌 + 之前公开的动作。")
    say()
    if game.name == "pushfold" and not everything:
        say("169 类起手牌各有两个决策点：当小盲时（编号如 AKs:）全下还是弃牌；当大盲面对全下时（AKs:p）跟注还是弃牌。")
        say("起手牌排成 13×13：对角线是对子，右上是同花（s），左下是不同花（o）。加 --all 逐个列出。")
        say()
        _grid(say, [[1.0] * 13 for _ in range(13)], names=True)
        return
    keys, hidden = _pick(sorted(sets, key=lambda k: (sets[k][0], order(k))), everything)
    wide = max(36, max(_width(game.describe(k)) for k in keys) + 2)
    say(f"  {_pad('编号', 10)}{_pad('谁、拿什么牌、之前发生了什么', wide)}能做的动作")
    for key in keys:
        _, acts = sets[key]
        names = " / ".join(game.action_names[a] for a in acts)
        say(f"  {_pad(key, 10)}{_pad(game.describe(key), wide)}{names}")
    if hidden:
        say(f"  ……这里只列了第一轮的 {len(keys)} 个，第二轮还有 {hidden} 个。加 --all 列出全部。")


def measure(game, detail: str | None, say, everything: bool = False) -> None:
    """量每套示例策略的可剥削度；detail 指定一套时，再打印最会针对它的打法。"""
    examples = game.examples()
    order = getattr(game, "sort_key", lambda key: key)
    say("可剥削度 = 对手看过你的整张策略表后，用最克制你的打法，平均每手赢你多少。")
    say("越小越好，0 就是没人能占到便宜。")
    say()
    say(f"  {_pad('策略', 46)}{_pad('对手坐先手赢', 14)}{_pad('对手坐后手赢', 14)}可剥削度（两者平均）")
    for name, (label, strategy) in examples.items():
        b0, _ = best_response(game, strategy, 0)
        b1, _ = best_response(game, strategy, 1)
        say(f"  {_pad(f'{name}  {label}', 46)}{_pad(f'{b0:+.3f}', 14)}{_pad(f'{b1:+.3f}', 14)}{(b0 + b1) / 2:.3f}")
    if detail is None:
        say()
        say(f"想看对手具体怎么针对某一套：--measure 加名字，比如 --measure {list(examples)[-1]}")
        return
    label, strategy = examples[detail]
    say()
    say(f"最会针对「{label}」的打法：")
    for seat in (0, 1):
        won, plan = best_response(game, strategy, seat)
        say(f"  对手坐{'先手' if seat == 0 else '后手'}，平均每手赢 {won:+.3f}")
        if game.name == "pushfold" and not everything:
            say(f"    他{'当小盲时全下' if seat == 0 else '当大盲时跟注'}的牌（100 = 做，· = 不做）：")
            _grid(say, grid(plan, "" if seat == 0 else "p", "p" if seat == 0 else "c"))
            continue
        seen = reach(game, {**strategy, **plan})  # 他这样打时，每个决策点会不会出现
        keys, hidden = _pick(sorted(plan, key=order), everything)
        wide = max(34, max(_width(game.describe(k)) for k in keys) + 2)
        for key in keys:
            pick = max(plan[key], key=plan[key].get)
            todo = game.action_names[pick] if seen[key] > 0 else "（这样打不会走到这里）"
            say(f"    {_pad(key, 8)}{_pad(game.describe(key), wide)}→ {todo}")
        if hidden:
            say(f"    ……第二轮还有 {hidden} 个决策点没列，加 --all 看全部。")


def checkpoints(total: int) -> list[int]:
    """训练中途在哪些轮数停下来量一次：1、10、100……最后一轮。"""
    marks, n = [], 1
    while n < total:
        marks.append(n)
        n *= 10
    return marks + [total]


def _solver(game, algo: str, seed):
    return MCCFR(game, seed) if algo == "mccfr" else CFR(game)


def train(game, iterations: int, path: Path, say, algo: str = "cfr", seed=None, flags: str = "") -> None:
    solver = _solver(game, algo, seed)
    blank = uniform(game)  # 抽样版没走到过的决策点按乱打算
    say(f"用 {ALGOS[algo]} 训练 {game.title}：自己和自己打 {iterations} 轮，从乱打开始。")
    if algo == "mccfr":
        say("每轮只抽样走树的一小部分，所以一轮很便宜、要的轮数多，曲线会有点抖。")
    say(f"可剥削度越接近 0 越好；{game.value_note}。")
    say()
    say(f"  {_pad('轮数', 10)}{_pad('用时', 10)}{_pad('可剥削度', 12)}先手平均每手")
    spent = 0.0  # 只算训练的时间，不算中途量可剥削度的时间
    history = []
    for mark in checkpoints(iterations):
        started = time.perf_counter()
        solver.run(mark - solver.iterations)
        spent += time.perf_counter() - started
        avg = {**blank, **solver.average()}
        history.append([mark, exploitability(game, avg), expected_value(game, avg)[0], spent])
        say(f"  {mark:<10}{_pad(f'{spent:.1f} 秒', 10)}{history[-1][1]:<12.5f}{history[-1][2]:+.5f}")
    avg = {**blank, **solver.average()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"game": game.name, "algo": algo, "iterations": iterations,
                                "exploitability": history[-1][1], "history": history, "strategy": avg},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    say()
    if algo == "mccfr":
        say(f"一共走过 {solver.nodes} 个局面，平均每轮 {solver.nodes / iterations:.1f} 个；整棵树有 {size(game)} 个。")
    say(f"训练用时 {spent:.1f} 秒。学到的策略存到了 {path}")
    say(f"和它打一局：pnpm poker:{game.name} --opponent cfr{flags}    "
        f"看它学到了什么：pnpm poker:{game.name} --show{flags}")


def race(game, seconds: float, seed, say) -> None:
    """同样的时间，原版 CFR 和抽样 CFR 各学到什么程度。"""
    blank = uniform(game)
    total = size(game)
    marks = [seconds * share for share in (0.1, 0.3, 1.0)]
    say(f"同样的时间，哪种算法学得好？{game.title}，各跑 {seconds:g} 秒。")
    say(f"这棵树一共 {total} 个局面、{len(blank)} 个决策点。原版 CFR 每轮全走一遍，抽样 CFR 每轮只走一小部分。")
    say()
    rows = {}
    for algo, chunk in (("cfr", 1), ("mccfr", 100)):
        solver = _solver(game, algo, seed)
        spent = 0.0
        rows[algo] = []
        for mark in marks:
            while spent < mark:
                started = time.perf_counter()
                solver.run(chunk)
                spent += time.perf_counter() - started
            rows[algo].append((solver.iterations, exploitability(game, {**blank, **solver.average()})))
        if algo == "mccfr":
            per_round = solver.nodes / solver.iterations
    say(f"  {_pad('用时', 10)}{_pad('原版 CFR 轮数', 16)}{_pad('可剥削度', 12)}{_pad('抽样 CFR 轮数', 16)}可剥削度")
    for mark, (n0, e0), (n1, e1) in zip(marks, rows["cfr"], rows["mccfr"]):
        say(f"  {_pad(f'{mark:g} 秒', 10)}{n0:<16}{e0:<12.4f}{n1:<16}{e1:.4f}")
    say()
    say(f"原版每轮走 {total} 个局面，抽样版平均每轮 {per_round:.1f} 个，便宜 {total / per_round:.0f} 倍。")
    e0, e1 = rows["cfr"][-1][1], rows["mccfr"][-1][1]
    if abs(e1 - e0) < 0.15 * max(e0, e1):
        say(f"同样 {seconds:g} 秒，两种算法差不多（原版 {e0:.4f}，抽样版 {e1:.4f}）：这棵树的大小正好在分界线附近。")
    elif e1 < e0:
        say(f"同样 {seconds:g} 秒，抽样版的可剥削度更低（{e1:.4f} 对 {e0:.4f}）：树大的时候抽样划算。")
    else:
        say(f"同样 {seconds:g} 秒，原版的可剥削度更低（{e0:.4f} 对 {e1:.4f}）：树小的时候全走一遍更准、不吃亏。")


def _bar(value: float, low: float, high: float, width: int = 30, log: bool = False) -> str:
    """把一个数画成一段横条。log=True 时按“每格 ×10”的刻度画。"""
    if log:
        value, low, high = (math.log10(max(v, 1e-12)) for v in (value, low, high))
    share = (value - low) / (high - low)
    return "█" * max(0, min(width, round(width * share)))


def _leduc_insight(game, learned, say) -> None:
    """Leduc 第二轮：翻出公共牌以后，手里的牌不同，它有多主动。"""
    seen = reach(game, learned)
    sets = infosets(game)
    groups = [("底牌和公共牌成对", lambda c: c[0] == c[1])]
    groups += [(f"没成对，拿 {r}", lambda c, r=r: c[0] != c[1] and c[0] == r) for r in "KQJ"]
    say()
    say("公共牌翻出来以后（第二轮），它有多主动。按出现的机会加权平均：")
    say()
    say(f"  {_pad('手里的牌', 20)}{_pad('轮到它时下注或加注', 22)}被下注时弃牌")
    leads = {}
    for label, match in groups:
        lead = lead_w = fold = fold_w = 0.0
        for key, (_, acts) in sets.items():
            cards = key.split(":")[0]
            if len(cards) != 2 or not match(cards):
                continue
            w = seen[key]
            lead += w * sum(learned[key].get(a, 0.0) for a in "br")
            lead_w += w
            if "f" in acts:
                fold += w * learned[key]["f"]
                fold_w += w
        leads[label] = lead / lead_w
        say(f"  {_pad(label, 20)}{_pad(f'{lead / lead_w:.0%}', 22)}{fold / fold_w:.0%}")
    say("  成对时几乎总是主动、从不弃牌；没成对时牌越小弃得越多。")
    if leads["没成对，拿 J"] > leads["没成对，拿 Q"]:
        say("  注意没成对时拿 J 反而比拿 Q 下注多：最小的牌摊牌赢不了，只能靠诈唬；中间的 Q 留着摊牌。和 Kuhn 里一样。")


def show(game, saved: dict, say, everything: bool = False) -> None:
    """把学到的策略讲清楚：逐行对照教科书、诈唬频率实验、训练曲线。"""
    learned = saved["strategy"]
    order = getattr(game, "sort_key", lambda key: key)
    sets = infosets(game)
    ref = game.closest_answer(learned) if hasattr(game, "closest_answer") else None

    algo = ALGOS[saved.get("algo", "cfr")]
    say(f"{algo} 训练 {saved['iterations']} 轮学到的策略（可剥削度 {saved['exploitability']:.4f}）")
    if game.name == "pushfold":
        _pushfold_show(game, learned, say)
        _curve(saved, say)
        return
    say("两个动作的决策点只写主动的那个（下注或跟注）出多少，剩下的就是过牌或弃牌；三个动作的全写。")
    say()
    keys, hidden = _pick(sorted(sets, key=lambda k: (sets[k][0], order(k))), everything)
    wide = max(34, max(_width(game.describe(k)) for k in keys) + 2)
    head = f"  {_pad('决策点', 10)}{_pad('谁、拿什么牌、之前发生了什么', wide)}{_pad('学到的', 26)}"
    say(head + ("教科书最优解" if ref else ""))
    for key in keys:
        acts = sets[key][1]
        line = f"  {_pad(key, 10)}{_pad(game.describe(key), wide)}{_pad(_mix(game, acts, learned[key]), 26)}"
        if ref:
            line += _mix(game, acts, ref[key])
        say(line)
    if hidden:
        say(f"  ……这里只列了第一轮的 {len(keys)} 个，第二轮还有 {hidden} 个。加 --all 列出全部。")
    if ref:
        worst = max(abs(learned[k][a] - ref[k][a]) for k in sets for a in learned[k])
        say(f"  和教科书最大相差 {worst:.1%}。先手的最优解有一族，这里对照的是诈唬频率和它相同的那一个。")

    if game.name == "kuhn":
        say()
        say("为什么后手拿 J 要诈唬 1/3？把这个频率换成别的数，看有多容易被针对：")
        say()
        say(f"  {_pad('拿 J 诈唬的频率', 18)}{_pad('可剥削度', 10)}{_pad('对手拿 Q 被下注时', 20)}")
        for freq in (0, 0.2, 1 / 3, 0.5, 0.75, 1):
            trial = game.answer()
            trial["J:x"] = {"x": 1 - freq, "b": freq}
            cost = (best_response(game, trial, 0)[0] + best_response(game, trial, 1)[0]) / 2
            plan = best_response(game, trial, 0)[1]["Q:xb"]
            if abs(freq - 1 / 3) < 1e-9:
                reply = "跟不跟都一样"
            else:
                reply = "永远跟注" if plan["c"] else "永远弃牌"
            say(f"  {_pad(f'{freq:.0%}', 18)}{_pad(f'{cost:.4f}', 10)}{_pad(reply, 20)}{_bar(cost, 0, 0.12)}")
        say("  诈唬太少，对手就放心弃牌，你的 K 赢不到跟注；诈唬太多，对手就总是跟注抓你。")
        say("  正好 1/3 时，对手的 Q 跟注和弃牌一样，怎么选都占不到便宜。")

    if game.name == "leduc" and game.cards == "JQK":
        _leduc_insight(game, learned, say)

    _curve(saved, say)


def _curve(saved: dict, say) -> None:
    if saved.get("history"):
        say()
        say("训练过程（横条按“每格 ×10”画，越短越好）：")
        say()
        say(f"  {_pad('轮数', 10)}{_pad('可剥削度', 12)}")
        for mark, cost, *_ in saved["history"]:
            say(f"  {mark:<10}{cost:<12.5f}{_bar(cost, 1e-4, 10.0, log=True)}")


def play(game, opponent, label: str, rng: random.Random, input_fn, say) -> None:
    say(f"{game.title}：你对 {label}")
    say(RULES[game.name])
    if getattr(game, "cards", "JQK") != "JQK":
        say(f"      这一桌换了牌：{' '.join(game.cards)} 各两张，规则不变。")
    say("输入动作前面的字母，q 结束。")
    total = 0.0
    hands = 0
    try:
        while True:
            me = hands % 2  # 轮流当先手
            s = deal(game, rng)
            say()
            say(f"── 第 {hands + 1} 手 ── 你是{'先手' if me == 0 else '后手'}，你的牌：{game.hand(s, me)}")
            while not game.is_over(s):
                if game.player(s) == CHANCE:  # 牌局中途发牌，比如 Leduc 翻公共牌
                    s = game.next(s, sample(game.chance(s), rng))
                    say(f"  {game.public(s)}")
                    continue
                acts = game.actions(s)
                if game.player(s) == me:
                    menu = "  ".join(f"[{a}] {game.action_names[a]}" for a in acts)
                    if hasattr(game, "paid"):
                        menu = f"底池 {sum(game.paid(s))}  {menu}"
                    while True:
                        raw = input_fn(f"  {menu} > ").strip().lower()
                        if raw in ("q", "quit", "exit"):
                            raise EOFError
                        if raw in acts:
                            break
                        say(f"  只能输入 {' / '.join(acts)}（或 q 结束）")
                    a = raw
                else:
                    a = sample(list(opponent[game.infoset(s)].items()), rng)
                    say(f"  对手 {game.action_names[a]}")
                s = game.next(s, a)
            won = game.payoff(s)[me]
            total += won
            hands += 1
            result = f"你赢 {won:g}" if won > 0 else f"你输 {-won:g}"
            say(f"  对手的牌是 {game.hand(s, 1 - me)}。{result}。累计 {total:+g}")
    except (EOFError, KeyboardInterrupt):
        pass
    say()
    if hands:
        say(f"打了 {hands} 手，累计 {total:+g}，平均每手 {total / hands:+.2f}。")
    say("再见。")


def _default_dir() -> Path:
    root = Path(__file__).resolve().parents[3]  # apps/poker
    return (root if (root / "pyproject.toml").exists() else Path.cwd()) / "data" / "strategies"


def main(argv=None, input_fn=input, out=None) -> None:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="toy", description="小游戏：列出决策点，或者和固定策略对打")
    parser.add_argument("game", nargs="?", default="kuhn", choices=sorted(GAMES))
    parser.add_argument("--list", action="store_true", help="列出这个游戏的所有决策点")
    parser.add_argument("--opponent", choices=("random", "answer", "cfr"), default="random",
                        help="对手：random 乱打（默认），answer 教科书最优解，cfr 训练出来的策略")
    parser.add_argument("--show", action="store_true", help="看训练出的策略学到了什么")
    parser.add_argument("--train", nargs="?", const=0, type=int, metavar="轮数",
                        help="训练并存下策略（默认 Kuhn 10 万轮；Leduc 原版 1 万轮、抽样版 50 万轮）")
    parser.add_argument("--algo", choices=sorted(ALGOS), default="cfr",
                        help="用哪种算法：cfr 每轮走完整棵树（默认），mccfr 每轮只抽样走一小部分；"
                             "deep 是神经网络版，只能 --show 和 --opponent cfr，训练用 pnpm poker:deep")
    parser.add_argument("--deck", type=int, choices=sorted(DECKS), default=3, metavar="点数",
                        help="只对 Leduc：牌有几种点数（3 / 6 / 13，每种两张）。越多树越大")
    parser.add_argument("--stack", type=float, default=10, metavar="大盲数",
                        help="只对 pushfold：每人有几个大盲（默认 10）")
    parser.add_argument("--race", nargs="?", const=10.0, type=float, metavar="秒",
                        help="两种算法各跑这么多秒（默认 10），比同样时间谁的可剥削度低")
    parser.add_argument("--all", action="store_true", help="决策点很多时也全部列出（默认只列第一轮）")
    parser.add_argument("--strategy-file", help="训练出的策略存在哪（默认 data/strategies/<游戏>-<算法>.json）")
    parser.add_argument("--measure", nargs="?", const="", metavar="策略名",
                        help="量几套示例策略的可剥削度；给出名字时再显示最会针对它的打法")
    parser.add_argument("--seed", type=int, help="固定随机种子")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    if args.deck != 3 and args.game != "leduc":
        parser.error("--deck 只对 Leduc 有用")
    if args.stack != 10 and args.game != "pushfold":
        parser.error("--stack 只对 pushfold 有用")
    if args.stack <= 1:
        parser.error("--stack 要大于 1 个大盲")
    if args.game == "leduc":
        game = Leduc(DECKS[args.deck])
    elif args.game == "pushfold":
        game = PushFold(args.stack)
    else:
        game = GAMES[args.game]()
    flags = ((f" --deck {args.deck}" if args.deck != 3 else "") + (f" --stack {args.stack:g}" if args.stack != 10 else "")
             + (f" --algo {args.algo}" if args.algo != "cfr" else ""))
    if args.list:
        list_infosets(game, say, args.all)
        return
    if args.algo in TRAINED_ELSEWHERE and (args.train is not None or args.race is not None):
        parser.error(f"{ALGOS[args.algo]} 不在这里训练，用：{TRAINED_ELSEWHERE[args.algo]} {game.name} --train")
    if args.measure is not None:
        if args.measure and args.measure not in game.examples():
            parser.error(f"没有叫 {args.measure} 的策略，可选：{' / '.join(game.examples())}")
        measure(game, args.measure or None, say, args.all)
        return
    if args.race is not None:
        if args.race <= 0:
            parser.error("--race 的秒数要大于 0")
        race(game, args.race, args.seed, say)
        return
    tag = game.name + (str(args.deck) if args.deck != 3 else "") + (f"{args.stack:g}" if args.game == "pushfold" else "")
    path = Path(args.strategy_file) if args.strategy_file else _default_dir() / f"{tag}-{args.algo}.json"
    if args.train is not None:
        if args.train < 0:
            parser.error("训练轮数至少是 1")
        default = game.default_iterations_mccfr if args.algo == "mccfr" else game.default_iterations
        train(game, args.train or default, path, say, args.algo, args.seed, flags)
        return
    saved = None
    if args.show or args.opponent == "cfr":
        if not path.exists():
            parser.error(f"还没有训练出来的策略（{path}）。先运行：pnpm poker:{game.name} --train{flags}")
        saved = json.loads(path.read_text(encoding="utf-8"))
    if args.show:
        show(game, saved, say, args.all)
        return
    if args.opponent == "cfr":
        opponent = saved["strategy"]
        label = (f"{ALGOS[saved.get('algo', 'cfr')]} 训练 {saved['iterations']} 轮学出来的策略"
                 f"（可剥削度 {saved['exploitability']:.4f}）")
    elif args.opponent == "answer":
        if not hasattr(game, "answer"):
            parser.error(f"{game.title}没有现成的教科书最优解。先训练，再用 --opponent cfr")
        opponent, label = game.answer(), "教科书最优解（理论上没人能长期赢它）"
    else:
        opponent, label = uniform(game), "乱打的对手（每个动作机会均等）"
    play(game, opponent, label, random.Random(args.seed), input_fn, say)


if __name__ == "__main__":
    main()
