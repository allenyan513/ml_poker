"""命令行牌桌：只负责显示和读输入，规则全在 game.py。

    uv run poker                  # 交互式选机器人
    uv run poker --bots tl        # 直接开：一个紧凶 + 一个松凶
    uv run poker --bots a         # 单挑训练出来的蓝图 AI
    uv run poker --seed 7 --fast  # 固定发牌顺序，机器人不停顿
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from types import SimpleNamespace

from .bots import STYLES, Bot
from .cards import describe, pretty
from .game import CALL, CHECK, FOLD, RAISE, Action, Game, IllegalAction, View
from .odds import Hint, hint

STREET_NAMES = ("翻牌前", "翻牌圈", "转牌圈", "河牌圈")
DEAL_NAMES = ("", "翻牌", "转牌", "河牌")
HELP = """\
  f          弃牌
  c          过牌 / 跟注（没人下注时是过牌）
  r 数额     下注 / 加注到这个数（是你这一轮的总投入，不是再加多少）；直接输数字也行
  h / p      下半个底池 / 满底池
  a          全下
  t          开关提示
  n          重来一局（筹码重置）
  q          结束"""


class _Quit(Exception):
    pass


class _Restart(Exception):
    pass


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


class Table:
    """一次运行：可以连着打好几局（每局筹码重置）。"""

    def __init__(self, args, input_fn=input, out=None):
        self.args = args
        self.input = input_fn
        self.out = out or sys.stdout
        tty = hasattr(self.out, "isatty") and self.out.isatty()
        self.color = tty and not args.no_color and "NO_COLOR" not in os.environ
        self.pause = 0.0 if args.fast or not tty else 0.6
        self.show_hint = not args.no_hint
        self.seed = args.seed
        self.hint_rng = random.Random(args.seed)  # 提示自己用一个随机源，不影响发牌顺序
        self.log_path: Path | None = None
        if not args.no_log:
            self.log_path = Path(args.log_dir) / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        self.game_no = 0

    # ---- 输出小工具 ----

    def say(self, text: str = "") -> None:
        print(text, file=self.out)

    def paint(self, text: str, style: str) -> str:
        if not self.color:
            return text
        codes = {"red": "31", "dim": "2", "bold": "1", "green": "32", "yellow": "33"}
        return f"\033[{codes[style]}m{text}\033[0m"

    def card(self, c: int) -> str:
        text = pretty(c)
        return self.paint(text, "red") if c & 3 in (1, 2) else text

    def hand(self, cs) -> str:
        return " ".join(self.card(c) for c in cs)

    def ask(self, prompt: str) -> str:
        self.out.flush()
        return self.input(prompt).strip().lower()

    # ---- 开局设置 ----

    def choose_bots(self) -> list[str]:
        if self.args.bots:
            return list(self.args.bots)
        self.say("机器人性格： c 爱跟注（很少弃牌，很少加注）  t 紧凶（挑牌打，有牌就加）  l 松凶（爱加注，会诈唬）")
        self.say("            a 蓝图 AI（自己和自己打牌练出来的，只能单挑：选 1 个机器人）")
        self.say("            n 网络 AI（同样的练法，策略表换成神经网络；只能单挑，需要 PyTorch）")
        while True:
            raw = self.ask("几个机器人？1~5，回车 = 1 > ")
            if raw == "q":
                raise _Quit
            if raw == "":
                count = 1
                break
            if raw.isdigit() and 1 <= int(raw) <= 5:
                count = int(raw)
                break
            self.say("请输入 1 到 5 之间的数字")
        while True:
            raw = self.ask(f"性格：{count} 个字母，比如 {'tlctl'[:count]}；回车 = 全是紧凶 > ")
            if raw == "q":
                raise _Quit
            if raw == "":
                return ["t"] * count
            if len(raw) == count and _bots_ok(raw):
                return list(raw)
            self.say(f"需要正好 {count} 个字母，只能用 c / t / l；a（蓝图 AI）只能单独一个，n（网络 AI）也是")

    # ---- 一局 ----

    def play_game(self, styles: list[str]) -> None:
        self.game_no += 1
        seed = None if self.seed is None else self.seed + self.game_no - 1
        names = ["你"] + (["机器人"] if len(styles) == 1 else [f"机器人{i + 1}" for i in range(len(styles))])
        self.styles = [None] + [SOLO.get(k) or STYLES[k] for k in styles]
        self.game = game = Game(names, stack=self.args.stack, sb=self.args.sb, bb=self.args.bb, seed=seed)
        bot_rng = random.Random(seed)
        self.bots = [None] + [_make_bot(k, bot_rng.random()) for k in styles]
        self.stats = {"hands": 0, "won": 0, "biggest": 0}
        opponents = "、".join(f"{names[i]}（{self.styles[i].name}）" for i in range(1, len(names)))
        self.say()
        self.say(self.paint(f"══ 新的一局：你 对 {opponents} ══", "bold"))
        self.say(f"每人 {self.args.stack} 筹码，盲注 {self.args.sb}/{self.args.bb}。输入 ? 看全部命令。")
        try:
            while True:
                self.play_hand()
                if game.stacks[0] == 0:
                    self.say(self.paint("你的筹码输光了。", "bold"))
                    break
                if not game.can_start():
                    self.say(self.paint("机器人的筹码全被你赢走了！", "bold"))
                    break
                raw = self.ask("回车 = 下一手，n = 重来，q = 结束 > ")
                if raw == "q":
                    raise _Quit
                if raw == "n":
                    raise _Restart
        finally:
            self.summary()

    def play_hand(self) -> None:
        game = self.game
        game.start_hand()
        self.shown = 0
        self.say()
        self.say(self.paint(f"── 第 {game.hand_no} 手 ── 庄家：{game.names[game.button]}", "bold"))
        self.say(f"  你的底牌  {self.hand(game.holes[0])}")
        while not game.hand_over:
            self.flush_events()
            seat = game.to_act
            if seat == 0:
                self.human_turn()
            else:
                if self.pause:
                    self.out.flush()
                    time.sleep(self.pause)
                game.apply(self.bots[seat].act(game.view(seat)))
        self.flush_events()
        self.finish_hand()

    def human_turn(self) -> None:
        game = self.game
        view = game.view(0)
        self.show_table(view)
        tip = None
        raw = None
        while True:
            if self.show_hint and tip is None:
                tip = hint(view, self.hint_rng, self.args.hint_iters)
                self.show_tip(tip)
            if raw != "":  # 只按了回车就不重复打印选项
                self.show_options(view)
            raw = self.ask("> ")
            action = self.parse(raw, view)
            if action is None:
                continue
            try:
                game.apply(action)
                return
            except IllegalAction as err:
                self.say(f"  {err}")

    def parse(self, raw: str, view: View) -> Action | None:
        """把输入变成动作；返回 None 表示这次输入不是动作（已经处理或提示过了）。"""
        lg = view.legal
        if raw in ("q", "quit", "exit"):
            raise _Quit
        if raw in ("n", "new"):
            if self.ask("重来一局？筹码会重置。y 确认 > ") == "y":
                raise _Restart
            return None
        if raw in ("?", "help", "？"):
            self.say(HELP)
            return None
        if raw == "t":
            self.show_hint = not self.show_hint
            self.say("  提示已" + ("打开" if self.show_hint else "关闭"))
            return None
        if raw == "":
            return None
        if raw == "f":
            return FOLD
        if raw in ("c", "k"):
            return CHECK if lg.check else CALL
        if raw in ("a", "h", "p"):
            if not lg.raise_max:
                if raw == "a" and lg.call:
                    return CALL  # 筹码不够加注时，全下就是跟注
                self.say("  现在不能加注：筹码不够，或者其他人都已经全下")
                return None
            if raw == "a":
                return RAISE(lg.raise_max)
            return RAISE(self.pot_size(view, 0.5 if raw == "h" else 1.0))
        text = raw
        if text[0] in "rb":
            text = text[1:].strip()
        if text.isdigit():
            return RAISE(int(text))
        if raw in ("r", "b"):
            self.say("  加注要带数额，比如 r 12")
            return None
        self.say(f"  没看懂「{raw}」。输入 ? 看全部命令。")
        return None

    @staticmethod
    def pot_size(view: View, fraction: float) -> int:
        """按底池比例下注：先算上自己跟注后的底池，再加这个比例。"""
        lg = view.legal
        to = view.current_bet + round(fraction * (view.pot + lg.call))
        return max(lg.raise_min, min(to, lg.raise_max))

    # ---- 显示 ----

    def flush_events(self) -> None:
        """把引擎里新发生的事件打印出来。"""
        game = self.game
        names = game.names
        for e in game.events[self.shown:]:
            kind = e["type"]
            if kind == "blind":
                label = "小盲" if e["kind"] == "sb" else "大盲"
                self.say(f"  {names[e['seat']]} 下{label} {e['amount']}")
            elif kind == "action":
                self.say(f"  {names[e['seat']]} {self.action_text(e)}")
            elif kind == "street":
                title = f"── {DEAL_NAMES[e['street']]}  {self.hand(e['board'])}  底池 {e['pot']} ──"
                self.say(title)
            elif kind == "refund":
                self.say(f"  没人跟的 {e['amount']} 退回给 {names[e['seat']]}")
            elif kind == "showdown":
                self.say("  摊牌：")
                for seat, hole in e["hands"].items():
                    self.say(f"    {_pad(names[seat], 8)} {self.hand(hole)}  {describe(e['values'][seat])}")
            elif kind == "win":
                label = "底池" if len(game.result.pots) == 1 else ("主池" if e["pot"] == 0 else f"边池{e['pot']}")
                who = "、".join(f"{names[s]} +{v}" for s, v in e["winners"].items())
                verb = "平分" if len(e["winners"]) > 1 else "赢得"
                self.say(f"  {verb}{label} {e['amount']}：{who}")
        self.shown = len(game.events)

    @staticmethod
    def action_text(e: dict) -> str:
        tail = "（全下）" if e["allin"] else ""
        if e["kind"] == "fold":
            return "弃牌"
        if e["kind"] == "check":
            return "过牌"
        if e["kind"] == "call":
            return f"跟注 {e['paid']}{tail}"
        return f"{'下注' if e['bet'] else '加注到'} {e['to']}{tail}"

    def show_table(self, view: View) -> None:
        game = self.game
        self.say()
        self.say(self.paint(f"第 {view.hand_no} 手 · {STREET_NAMES[view.street]}    底池 {view.pot}", "bold"))
        for seat, name in enumerate(view.names):
            if game.start_stacks[seat] == 0:
                continue
            tags = []
            if seat == view.button:
                tags.append("庄")
            if seat == game.sb_seat:
                tags.append("小盲")
            if seat == game.bb_seat:
                tags.append("大盲")
            label = name + (f"·{self.styles[seat].name}" if seat else "")
            label += f"（{'/'.join(tags)}）" if tags else ""
            if not view.in_hand[seat]:
                state = "已弃牌"
            elif view.stacks[seat] == 0:
                state = f"全下，本轮 {view.bets[seat]}"
            else:
                state = f"本轮 {view.bets[seat]}"
            mine = f"   {self.hand(view.hole)}" if seat == 0 else ""
            mark = "▶" if seat == 0 else " "
            self.say(f"{mark} {_pad(label, 24)} 筹码 {view.stacks[seat]:<5} {state}{mine}")
        self.say(f"  公共牌  {self.hand(view.board) if view.board else '（还没发）'}")

    def show_tip(self, tip: Hint) -> None:
        dim = lambda s: self.paint(s, "dim")
        who = "假设对手拿随机牌" if tip.n_opp == 1 else f"假设 {tip.n_opp} 个对手都拿随机牌"
        if tip.to_call:
            ratio = (tip.pot / tip.to_call)
            self.say(dim(f"  提示  底池 {tip.pot}，需跟 {tip.to_call} → 赔率 {ratio:.1f}:1，"
                         f"至少要 {tip.need:.0%} 胜率才不亏"))
            self.say(dim(f"        估算胜率 {tip.equity:.0%}（{who}）→ 跟注期望 {tip.ev_call:+.1f}"))
        else:
            self.say(dim(f"  提示  底池 {tip.pot}，没人下注，可以免费过牌"))
            self.say(dim(f"        估算胜率 {tip.equity:.0%}（{who}）"))
        line = f"        牌型 {tip.made}"
        if tip.outs:
            groups = "、".join(f"{name} {count} 张" for name, count in tip.outs)
            line += f" | 下一张能改进：{groups}（概率 {tip.outs_chance:.0%}）"
        self.say(dim(line))
        self.say(dim(f"        建议 {tip.advice}：{tip.reason}"))

    def show_options(self, view: View) -> None:
        lg = view.legal
        stack = view.stacks[0]
        parts = []
        if lg.fold:
            parts.append("[f] 弃牌")
        if lg.check:
            parts.append("[c] 过牌")
        else:
            parts.append(f"[c] 跟注 {lg.call}" + ("（全下）" if lg.call == stack else ""))
        if lg.raise_max:
            word = "下注" if view.current_bet == 0 else "加注到"
            if lg.raise_min == lg.raise_max:
                parts.append(f"[a] 全下 {lg.raise_max}")
            else:
                parts.append(f"[r 数额] {word} {lg.raise_min}~{lg.raise_max}")
                parts.append(f"[h] 半池 {self.pot_size(view, 0.5)}")
                parts.append(f"[p] 满池 {self.pot_size(view, 1.0)}")
                parts.append(f"[a] 全下 {lg.raise_max}")
        self.say("  " + "  ".join(parts))
        self.say(self.paint(f"  [t] {'关' if self.show_hint else '开'}提示  [n] 重来  [q] 结束  [?] 帮助", "dim"))

    # ---- 一手 / 一局结束 ----

    def finish_hand(self) -> None:
        game, result = self.game, self.game.result
        delta = result.deltas[0]
        self.stats["hands"] += 1
        if delta > 0:
            self.stats["won"] += 1
        self.stats["biggest"] = max(self.stats["biggest"], result.pot_total)
        if delta > 0:
            text = self.paint(f"这一手你赢了 {delta}", "green")
        elif delta < 0:
            text = self.paint(f"这一手你输了 {-delta}", "yellow")
        else:
            text = "这一手你不输不赢"
        chips = "  ".join(f"{game.names[i]} {game.stacks[i]}" for i in range(game.n))
        self.say(f"  {text}。筹码：{chips}")
        if self.log_path:
            record = game.record()
            record["time"] = datetime.now().isoformat(timespec="seconds")
            record["game"] = self.game_no
            record["players"] = ["human"] + [s.key for s in self.styles[1:]]
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary(self) -> None:
        st = self.stats
        if st["hands"] == 0:
            return
        start, now, bb = self.args.stack, self.game.stacks[0], self.args.bb
        net = now - start
        self.say()
        self.say(self.paint("── 这一局的战绩 ──", "bold"))
        self.say(f"  打了 {st['hands']} 手，赢了 {st['won']} 手，最大一手底池 {st['biggest']}")
        line = f"  筹码 {start} → {now}（{net:+d}，合 {net / bb:+.1f} 个大盲"
        if st["hands"] >= 20:  # 手数太少时这个数没有意义
            line += f"，平均每百手 {net / bb / st['hands'] * 100:+.0f} 个大盲"
        self.say(line + "）")
        if self.log_path and self.log_path.exists():
            self.say(f"  牌局记录：{self.log_path}")

    def run(self) -> None:
        self.say(self.paint("德州扑克 · 无限注", "bold"))
        try:
            styles = self.choose_bots()
            while True:
                try:
                    self.play_game(styles)
                except _Restart:
                    continue
                raw = self.ask("n = 再来一局，其他 = 退出 > ")
                if raw != "n":
                    break
        except (_Quit, EOFError, KeyboardInterrupt):
            pass
        self.say("再见。")


def _default_log_dir() -> str:
    root = Path(__file__).resolve().parents[2]  # apps/poker
    if (root / "pyproject.toml").exists():
        return str(root / "data" / "hands")
    return str(Path.cwd() / "poker-hands")


AI = SimpleNamespace(key="a", name="蓝图 AI")  # 第三阶段训练出来的对手，在牌桌上和三种性格并列
NET = SimpleNamespace(key="n", name="网络 AI")  # 第四阶段：策略表换成了神经网络
SOLO = {"a": AI, "n": NET}                     # 这两个只会单挑


def _make_bot(key: str, seed: float):
    if key == "a":
        from .agent import BlueprintBot  # 用到才读蓝图文件
        return BlueprintBot.load(seed=seed)
    if key == "n":
        try:
            from .deep.agent import NetBot  # 用到才装载 PyTorch
        except ImportError:
            raise SystemExit("网络 AI 需要 PyTorch：用 pnpm poker:deep play（或 uv run --group ml poker --bots n）") from None
        return NetBot.load(seed=seed)
    return Bot(key, seed=seed)


def _bots_ok(text: str) -> bool:
    """c / t / l 可以随便组合；a（蓝图 AI）和 n（网络 AI）只会单挑，所以只能单独出现。"""
    return text in SOLO or (1 <= len(text) <= 5 and all(ch in STYLES for ch in text))


def _bots_arg(text: str) -> str:
    text = text.lower()
    if not _bots_ok(text):
        raise argparse.ArgumentTypeError("1~5 个字母，只能用 c（爱跟注）t（紧凶）l（松凶），比如 tl；"
                                         "或者单独一个 a（蓝图 AI）或 n（网络 AI），它们只能单挑")
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="poker", description="命令行德州扑克：你对 1~5 个规则机器人")
    p.add_argument("--bots", type=_bots_arg,
                   help="机器人性格，一个字母一个：c 爱跟注 / t 紧凶 / l 松凶，比如 tl；a = 蓝图 AI、n = 网络 AI（都只能单挑）")
    p.add_argument("--stack", type=int, default=200, help="每人起始筹码（默认 200）")
    p.add_argument("--sb", type=int, default=1, help="小盲（默认 1）")
    p.add_argument("--bb", type=int, default=2, help="大盲（默认 2）")
    p.add_argument("--seed", type=int, help="固定随机种子：同样的种子发同样的牌")
    p.add_argument("--no-hint", action="store_true", help="开局不显示提示（牌局中按 t 可以再打开）")
    p.add_argument("--hint-iters", type=int, default=4000, help="提示里胜率模拟的局数（默认 4000）")
    p.add_argument("--fast", action="store_true", help="机器人行动不停顿")
    p.add_argument("--no-color", action="store_true", help="不用颜色")
    p.add_argument("--no-log", action="store_true", help="不存牌局记录")
    p.add_argument("--log-dir", default=_default_log_dir(), help="牌局记录存哪个目录")
    return p


def main(argv=None, input_fn=input, out=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stack < args.bb or args.sb <= 0 or args.bb < args.sb:
        parser.error("需要 0 < 小盲 <= 大盲 <= 起始筹码")
    Table(args, input_fn=input_fn, out=out).run()


if __name__ == "__main__":
    main()
