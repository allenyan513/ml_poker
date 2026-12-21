"""小游戏的命令行：列出所有决策点，或者坐下来和一个固定策略对打。

    uv run toy kuhn --list              # 列出 12 个决策点
    uv run toy kuhn                     # 和乱打的对手玩
    uv run toy kuhn --opponent answer   # 和教科书最优解玩
    uv run toy kuhn --measure           # 量几套策略的可剥削度
    uv run toy kuhn --measure honest    # 再看最会针对“老实人”的打法长什么样
"""

from __future__ import annotations

import argparse
import random
import sys
import unicodedata

from .base import deal, infosets, reach, sample, uniform
from .exploit import best_response
from .kuhn import Kuhn

GAMES = {"kuhn": Kuhn}
RULES = {
    "kuhn": "规则：3 张牌 J < Q < K，每人发 1 张。各放 1 个底注，只有一轮下注，每次只能下 1 个。\n"
            "      没人下注摊牌赢 1；下注被跟后摊牌赢 2；弃牌的人输 1。",
}


def _pad(text: str, width: int) -> str:
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - shown)


def list_infosets(game, say) -> None:
    sets = infosets(game)
    order = getattr(game, "sort_key", lambda key: key)
    by_player = [sum(1 for p, _ in sets.values() if p == i) for i in (0, 1)]
    say(f"{game.title}一共有 {len(sets)} 个决策点（先手 {by_player[0]} 个，后手 {by_player[1]} 个）。")
    say("决策点 = 轮到某人时他看得到的全部信息：自己的牌 + 之前公开的动作。")
    say()
    say(f"  {_pad('编号', 8)}{_pad('谁、拿什么牌、之前发生了什么', 36)}能做的动作")
    for key in sorted(sets, key=lambda k: (sets[k][0], order(k))):
        _, acts = sets[key]
        names = " / ".join(game.action_names[a] for a in acts)
        say(f"  {_pad(key, 8)}{_pad(game.describe(key), 36)}{names}")


def measure(game, detail: str | None, say) -> None:
    """量每套示例策略的可剥削度；detail 指定一套时，再打印最会针对它的打法。"""
    examples = game.examples()
    order = getattr(game, "sort_key", lambda key: key)
    say("可剥削度 = 对手看过你的整张策略表后，用最克制你的打法，平均每手赢你多少。")
    say("越小越好，0 就是没人能占到便宜。")
    say()
    say(f"  {_pad('策略', 42)}{_pad('对手坐先手赢', 14)}{_pad('对手坐后手赢', 14)}可剥削度（两者平均）")
    for name, (label, strategy) in examples.items():
        b0, _ = best_response(game, strategy, 0)
        b1, _ = best_response(game, strategy, 1)
        say(f"  {_pad(f'{name}  {label}', 42)}{_pad(f'{b0:+.3f}', 14)}{_pad(f'{b1:+.3f}', 14)}{(b0 + b1) / 2:.3f}")
    if detail is None:
        say()
        say(f"想看对手具体怎么针对某一套：--measure 加名字，比如 --measure honest")
        return
    label, strategy = examples[detail]
    say()
    say(f"最会针对「{label}」的打法：")
    for seat in (0, 1):
        won, plan = best_response(game, strategy, seat)
        say(f"  对手坐{'先手' if seat == 0 else '后手'}，平均每手赢 {won:+.3f}")
        seen = reach(game, {**strategy, **plan})  # 他这样打时，每个决策点会不会出现
        for key in sorted(plan, key=order):
            pick = max(plan[key], key=plan[key].get)
            todo = game.action_names[pick] if seen[key] > 0 else "（这样打不会走到这里）"
            say(f"    {_pad(key, 6)}{_pad(game.describe(key), 34)}→ {todo}")


def play(game, opponent, label: str, rng: random.Random, input_fn, say) -> None:
    say(f"{game.title}：你对 {label}")
    say(RULES[game.name])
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
                acts = game.actions(s)
                if game.player(s) == me:
                    menu = "  ".join(f"[{a}] {game.action_names[a]}" for a in acts)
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


def main(argv=None, input_fn=input, out=None) -> None:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="toy", description="小游戏：列出决策点，或者和固定策略对打")
    parser.add_argument("game", nargs="?", default="kuhn", choices=sorted(GAMES))
    parser.add_argument("--list", action="store_true", help="列出这个游戏的所有决策点")
    parser.add_argument("--opponent", choices=("random", "answer"), default="random",
                        help="对手：random 乱打（默认），answer 教科书最优解")
    parser.add_argument("--measure", nargs="?", const="", metavar="策略名",
                        help="量几套示例策略的可剥削度；给出名字时再显示最会针对它的打法")
    parser.add_argument("--seed", type=int, help="固定随机种子")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out)

    game = GAMES[args.game]()
    if args.list:
        list_infosets(game, say)
        return
    if args.measure is not None:
        if args.measure and args.measure not in game.examples():
            parser.error(f"没有叫 {args.measure} 的策略，可选：{' / '.join(game.examples())}")
        measure(game, args.measure or None, say)
        return
    if args.opponent == "answer":
        opponent, label = game.answer(), "教科书最优解（理论上没人能长期赢它）"
    else:
        opponent, label = uniform(game), "乱打的对手（每个动作一半一半）"
    play(game, opponent, label, random.Random(args.seed), input_fn, say)


if __name__ == "__main__":
    main()
