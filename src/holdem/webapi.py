"""网页牌桌的适配层：把一局牌包成“进出都是 JSON 字符串”的几个方法，页面只和它说话。

    s = Session()
    s.new_game('{"bots": ["t", "l"]}')   # 选对手、筹码、盲注，发第一手
    s.step()                              # 让下一个机器人走一步（停顿由页面自己控制）
    s.act('{"kind": "raise", "amount": 12}')
    s.hint()                              # 轮到你时的赔率和建议；单挑时还有蓝图在这个局面的打法
    s.next_hand()

规则全在 game.py，这里不做任何判断，只做三件事：

1. 转格式：牌写成 'As'，每个引擎事件配一句中文和一张“这件事发生之后的牌桌”（筹码、本轮投入、底池、公共牌），
   页面照着事件一条条播放就行，不用自己算筹码。
2. 守住信息边界：发给页面的东西只从你这个座位的 View 和公开事件里取。别人的底牌只有摊牌事件里才有，
   这个文件里根本不碰引擎存底牌和牌堆的地方（有测试看着）。
3. 出错不抛异常：返回 {"ok": false, "error": "中文原因"}，牌局状态不变。

牌桌上有一条规则是这里加的，引擎里没有：再买入（开局时选）。输光的人在两手牌之间重新拿一份起始筹码，
买了几次记在 buyins 里，战绩按“一共买入多少”算输赢。

和命令行（cli.py）一样只用标准库，所以同一份代码可以在浏览器里用 Pyodide 跑。
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict

from .bots import STYLES, RandomBot
from .cards import code, describe, pretty
from .cli import AI, DEAL_NAMES, STREET_NAMES, Table, _make_bot
from .game import Action, Game, IllegalAction
from .odds import hint as make_hint

HUMAN = 0  # 你永远坐 0 号位

# 能选的对手。key 是一个字母，和命令行的 --bots 一致；r（乱打）是网页多出来的
OPPONENTS = (
    {"key": "c", "name": STYLES["c"].name, "about": "很少弃牌，很少加注"},
    {"key": "t", "name": STYLES["t"].name, "about": "挑牌打，有牌就加"},
    {"key": "l", "name": STYLES["l"].name, "about": "爱加注，会诈唬"},
    {"key": "r", "name": "乱打", "about": "在合法动作里随机选"},
    {"key": "a", "name": AI.name, "about": "自己和自己打牌练出来的，只会单挑", "heads_up_only": True},
)
NAMES = {o["key"]: o["name"] for o in OPPONENTS}
# 默认的对手：风格随机抽、不告诉你，打完（或点了结束）才公布。真人牌桌上也没人把风格写在脸上
MYSTERY = {"key": "?", "name": "随机", "about": "风格随机抽一个，这一局结束才告诉你"}
MYSTERY_POOL = ("c", "t", "l")  # 多人桌从这三种里抽；单挑时再加上蓝图 AI
DEFAULTS = {"bots": ["?"], "stack": 200, "sb": 1, "bb": 2, "rebuy": True}
MAX_BOTS = 5


class WebError(ValueError):
    """页面发来的请求做不了。message 是可以直接给人看的中文原因。"""


def _reply(method):
    """把方法的返回值包成 JSON 字符串；做不了的请求变成 {"ok": false, "error": ...}。"""
    def wrapped(self, *args, **kwargs) -> str:
        try:
            out = {"ok": True, **method(self, *args, **kwargs)}
        except (WebError, IllegalAction) as err:
            out = {"ok": False, "error": str(err)}
        return json.dumps(out, ensure_ascii=False)
    wrapped.__name__ = method.__name__
    wrapped.__doc__ = method.__doc__
    return wrapped


def _parse(text, what: str) -> dict:
    if isinstance(text, dict):
        return text
    try:
        data = json.loads(text or "{}")
    except (TypeError, ValueError):
        raise WebError(f"{what}不是合法的 JSON")
    if not isinstance(data, dict):
        raise WebError(f"{what}应该是一个对象")
    return data


def _int(value, name: str) -> int:
    if isinstance(value, float) and value.is_integer():  # 页面里的数字都是浮点
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise WebError(f"{name}必须是整数")
    return value


def check_config(raw: dict) -> dict:
    """补上默认值并检查开局设置。"""
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if v is not None}}
    bots = cfg["bots"]
    if isinstance(bots, str):
        bots = list(bots)
    if not isinstance(bots, list) or not all(isinstance(b, str) for b in bots):
        raise WebError("对手应该是一串字母，比如 [\"t\", \"l\"]")
    bots = [b.lower() for b in bots]
    if not 1 <= len(bots) <= MAX_BOTS:
        raise WebError(f"对手需要 1~{MAX_BOTS} 个")
    if any(b not in NAMES and b != MYSTERY["key"] for b in bots):
        raise WebError("对手只能是 ?（随机）c（爱跟注）t（紧凶）l（松凶）r（乱打）a（蓝图 AI）")
    if "a" in bots and len(bots) > 1:
        raise WebError("蓝图 AI 只会单挑：选它的时候只能有这一个对手")
    stack, sb, bb = (_int(cfg[k], name) for k, name in (("stack", "起始筹码"), ("sb", "小盲"), ("bb", "大盲")))
    if not 0 < sb <= bb <= stack:
        raise WebError("需要 0 < 小盲 <= 大盲 <= 起始筹码")
    if not isinstance(cfg["rebuy"], bool):
        raise WebError("“能不能再买入”只能是 true 或 false")
    seed = cfg.get("seed")
    return {"bots": bots, "stack": stack, "sb": sb, "bb": bb, "rebuy": cfg["rebuy"],
            "seed": None if seed is None else _int(seed, "随机种子")}


class Session:
    """一次打开页面：可以连着打好几局（每局筹码重置）。"""

    def __init__(self, seed: int | None = None):
        self.seed = seed          # 固定以后同样的操作发同样的牌（测试用）
        self.game: Game | None = None
        self.game_no = 0
        self.config: dict | None = None
        self._advisor = None      # 给提示用的蓝图：第一次单挑要提示时才读文件，之后一直留着

    # ---- 页面调用的方法：进出都是 JSON 字符串 ----

    @_reply
    def options(self) -> dict:
        """开局设置的选项和默认值，页面照着画表单。"""
        return {"opponents": list(OPPONENTS), "mystery": dict(MYSTERY), "defaults": dict(DEFAULTS),
                "max_bots": MAX_BOTS}

    @_reply
    def new_game(self, config="{}") -> dict:
        """开一局（上一局直接作废），并发第一手牌。"""
        cfg = check_config(_parse(config, "开局设置"))
        self.game_no += 1
        seed = cfg["seed"]
        if seed is None and self.seed is not None:
            seed = self.seed + self.game_no - 1
        keys = cfg["bots"]
        names = ["你"] + (["机器人"] if len(keys) == 1 else [f"机器人{i + 1}" for i in range(len(keys))])
        # “随机”的对手在这里抽好风格，但抽到什么不往页面发（见 _state 里的 seats）
        style_rng = random.Random(seed)
        pool = MYSTERY_POOL + (("a",) if len(keys) == 1 else ())
        self.hidden = [False] + [k == MYSTERY["key"] for k in keys]
        keys = [style_rng.choice(pool) if k == MYSTERY["key"] else k for k in keys]
        self.config = cfg
        self.keys = [None] + keys
        self.buyins = [0] * (len(keys) + 1)  # 每个座位再买入了几次
        self.ended = False
        self.game = Game(names, stack=cfg["stack"], sb=cfg["sb"], bb=cfg["bb"], seed=seed)
        bot_rng = random.Random(seed)
        self.bots = [None] + [RandomBot(bot_rng.random()) if k == "r" else _make_bot(k, bot_rng.random())
                              for k in keys]
        self.hint_rng = random.Random(seed)  # 提示自己用一个随机源，不影响发牌顺序
        self.stats = {"hands": 0, "won": 0, "biggest": 0}
        return self._deal()

    @_reply
    def next_hand(self) -> dict:
        """发下一手。允许再买入时，输光的人（包括你）先重新拿一份起始筹码。"""
        game = self._live()
        if not game.hand_over:
            raise WebError("这一手还没打完")
        if self._game_over():
            raise WebError("这一局已经结束了，开新的一局吧")
        rebought = []
        if self.config["rebuy"]:
            for seat in range(game.n):
                if game.stacks[seat] == 0:
                    game.stacks[seat] = self.config["stack"]  # 两手牌之间加筹码，引擎这时不在打牌
                    self.buyins[seat] += 1
                    rebought.append(seat)
        return self._deal(rebought)

    @_reply
    def end(self) -> dict:
        """结束这一局：之后不能再行动，随机抽的对手到这时才公布风格。"""
        self._playing()
        self.ended = True
        return self._state([])

    @_reply
    def step(self) -> dict:
        """轮到机器人时让它走一步；轮到你或这手牌已经打完时什么都不做。"""
        game = self._live()
        seat = game.to_act
        if game.hand_over or seat is None or seat == HUMAN:
            return self._state([])
        game.apply(self.bots[seat].act(game.view(seat)))  # 机器人只拿得到它自己的 View
        return self._state(self._drain())

    @_reply
    def act(self, action) -> dict:
        """你的动作：{"kind": "fold" | "check" | "call" | "raise", "amount": 加注到多少}。"""
        game = self._live()
        data = _parse(action, "动作")
        if game.hand_over:
            raise WebError("这手牌已经结束了")
        if game.to_act != HUMAN:
            raise WebError("还没轮到你")
        kind = data.get("kind")
        amount = _int(data.get("amount", 0), "加注数额") if kind == "raise" else 0
        game.apply(Action(str(kind), amount))  # 不合法时引擎抛 IllegalAction，状态不变
        return self._state(self._drain())

    @_reply
    def hint(self, iters: int = 4000) -> dict:
        """轮到你时的赔率和建议。只用你这个座位的 View 算。"""
        game = self._live()
        if game.hand_over or game.to_act != HUMAN:
            raise WebError("轮到你的时候才有提示")
        tip = make_hint(game.view(HUMAN), self.hint_rng, iters)
        out = asdict(tip)
        out["outs"] = [{"name": name, "count": count} for name, count in tip.outs]
        out["ratio"] = tip.pot / tip.to_call if tip.to_call else None  # 赔率 几:1
        out["assume"] = "假设对手拿随机牌" if tip.n_opp == 1 else f"假设 {tip.n_opp} 个对手都拿随机牌"
        out["blueprint"] = self._blueprint(game.view(HUMAN))
        return {"hint": out}

    def _blueprint(self, view) -> dict:
        """蓝图坐在你这个位置会怎么打：各个动作占几成。和上面的赔率一样，只用你这个座位的 View。

        蓝图是按比例随机出牌的（混合策略），所以给的是一组比例，不是一个“正确答案”。
        查不到的时候 mix 是 None，why 说原因。
        """
        if len(view.names) != 2:
            return {"mix": None, "why": "table"}       # 蓝图只练过单挑
        if self._advisor is None:
            from .agent import BlueprintBot  # 用到才读蓝图文件
            self._advisor = BlueprintBot.load()
        bot = self._advisor
        node = bot.locate(view)                         # 把这手牌的公开动作对应到蓝图的下注树上
        if node is None:
            return {"mix": None, "why": "off_tree"}    # 比如一条街里加注的次数超过了蓝图认识的上限
        probs = bot.probs(view, node)
        if not probs:
            return {"mix": None, "why": "unseen"}      # 训练时没走到过这个局面
        lg = view.legal
        total = sum(probs.values())
        merged: dict[tuple[str, int], float] = {}
        for a, weight in probs.items():
            act = bot.realize(a, view)                  # 蓝图的动作 -> 真牌桌上的筹码数；几个动作可能变成同一个
            key = (act.kind, act.amount if act.kind == "raise" else 0)
            merged[key] = merged.get(key, 0.0) + weight / total
        mix = []
        for (kind, to), share in sorted(merged.items(), key=lambda item: -item[1]):
            if share < 0.005 and mix:                   # 不到 1% 的不列出来
                continue
            if kind == "raise":
                label = f"全下 {to}" if to == lg.raise_max else f"{'下注' if view.current_bet == 0 else '加注到'} {to}"
            else:
                label = {"fold": "弃牌", "check": "过牌", "call": f"跟注 {lg.call}"}[kind]
            mix.append({"kind": kind, "amount": to, "label": label, "share": round(share, 3)})
        return {"mix": mix, "why": None, "name": bot.name}

    @_reply
    def state(self) -> dict:
        """现在的牌桌，不推进牌局（页面刷新显示用）。"""
        self._playing()
        return self._state([])

    # ---- 内部 ----

    def _playing(self) -> Game:
        if self.game is None:
            raise WebError("还没有开局")
        return self.game

    def _live(self) -> Game:
        game = self._playing()
        if self.ended:
            raise WebError("这一局已经结束了，开新的一局吧")
        return game

    def _game_over(self) -> dict | None:
        game = self.game
        if self.ended:
            return {"reason": "ended", "text": "这一局到此为止。"}
        if not game.hand_over or self.config["rebuy"]:  # 能再买入就没有“输光出局”，打到你点结束为止
            return None
        if game.stacks[HUMAN] == 0:
            return {"reason": "busted", "text": "你的筹码输光了。"}
        if not game.can_start():
            return {"reason": "won", "text": "机器人的筹码全被你赢走了！"}
        return None

    def _deal(self, rebought=()) -> dict:
        game = self.game
        game.start_hand()
        self._seen = 0
        self._counted = False
        # “牌桌”从这手牌开始前的筹码出发，之后只靠公开事件一条条往下推
        self._table = {"stacks": list(game.start_stacks), "bets": [0] * game.n, "pot": 0, "board": [],
                       "in_hand": [s > 0 for s in game.start_stacks]}
        first = {"type": "hand", "hand_no": game.hand_no, "button": game.button,
                 "text": f"第 {game.hand_no} 手 · 庄家：{game.names[game.button]}", "table": self._snapshot()}
        amount = self.config["stack"]
        again = [{"type": "rebuy", "seat": seat, "amount": amount, "text": f"{game.names[seat]} 再买入 {amount}",
                  "table": self._snapshot()} for seat in rebought]
        return self._state([first] + again + self._drain())

    def _snapshot(self) -> dict:
        t = self._table
        return {"stacks": list(t["stacks"]), "bets": list(t["bets"]), "pot": t["pot"],
                "board": list(t["board"]), "in_hand": list(t["in_hand"])}

    def _drain(self) -> list[dict]:
        """引擎里新发生的事件 -> 页面能直接用的事件（带一句中文和事件之后的牌桌）。"""
        game = self.game
        out = []
        for e in game.events[self._seen:]:
            item = self._event(e)
            self._advance(e)
            item["table"] = self._snapshot()
            out.append(item)
        self._seen = len(game.events)
        if game.hand_over and not self._counted:
            self._counted = True
            st, result = self.stats, game.result
            st["hands"] += 1
            st["won"] += result.deltas[HUMAN] > 0
            st["biggest"] = max(st["biggest"], result.pot_total)
        return out

    def _advance(self, e: dict) -> None:
        """把一个公开事件记到“牌桌”上：谁的筹码去了哪里。"""
        t = self._table
        kind = e["type"]
        if kind == "blind":
            t["stacks"][e["seat"]] -= e["amount"]
            t["bets"][e["seat"]] += e["amount"]
            t["pot"] += e["amount"]
        elif kind == "action":
            t["stacks"][e["seat"]] -= e["paid"]
            t["bets"][e["seat"]] = e["to"]
            t["pot"] += e["paid"]
            if e["kind"] == "fold":
                t["in_hand"][e["seat"]] = False
        elif kind == "street":
            t["bets"] = [0] * len(t["bets"])
            t["board"] = [code(c) for c in e["board"]]
        elif kind == "refund":
            t["stacks"][e["seat"]] += e["amount"]
            t["bets"][e["seat"]] = max(0, t["bets"][e["seat"]] - e["amount"])
            t["pot"] -= e["amount"]
        elif kind == "win":
            for seat, amount in e["winners"].items():
                t["stacks"][seat] += amount
            t["pot"] -= e["amount"]
            t["bets"] = [0] * len(t["bets"])  # 开始分钱了：各人面前的注都已经进了底池

    def _pot_label(self, index: int) -> str:
        if len(self.game.result.pots) == 1:
            return "底池"
        return "主池" if index == 0 else f"边池{index}"

    def _event(self, e: dict) -> dict:
        names = self.game.names
        kind = e["type"]
        if kind == "blind":
            label = "小盲" if e["kind"] == "sb" else "大盲"
            return {"type": kind, "seat": e["seat"], "kind": e["kind"], "amount": e["amount"],
                    "text": f"{names[e['seat']]} 下{label} {e['amount']}"}
        if kind == "action":
            said = Table.action_text(e)  # 和命令行同一句话
            return {"type": kind, "street": e["street"], "seat": e["seat"], "kind": e["kind"], "to": e["to"],
                    "paid": e["paid"], "bet": e["bet"], "allin": e["allin"], "said": said,
                    "text": f"{names[e['seat']]} {said}"}
        if kind == "street":
            return {"type": kind, "street": e["street"], "name": DEAL_NAMES[e["street"]],
                    "cards": [code(c) for c in e["cards"]], "board": [code(c) for c in e["board"]],
                    "pot": e["pot"],
                    "text": f"{DEAL_NAMES[e['street']]}  {' '.join(pretty(c) for c in e['board'])}  底池 {e['pot']}"}
        if kind == "refund":
            return {"type": kind, "seat": e["seat"], "amount": e["amount"],
                    "text": f"没人跟的 {e['amount']} 退回给 {names[e['seat']]}"}
        if kind == "showdown":
            hands = [{"seat": seat, "cards": [code(c) for c in hole], "made": describe(e["values"][seat]),
                      "text": f"{names[seat]} {' '.join(pretty(c) for c in hole)}  {describe(e['values'][seat])}"}
                     for seat, hole in e["hands"].items()]
            return {"type": kind, "hands": hands, "text": "摊牌"}
        if kind == "win":
            label = self._pot_label(e["pot"])
            who = "、".join(f"{names[s]} +{v}" for s, v in e["winners"].items())
            verb = "平分" if len(e["winners"]) > 1 else "赢得"
            return {"type": kind, "pot": e["pot"], "label": label, "amount": e["amount"],
                    "winners": [{"seat": s, "amount": v} for s, v in e["winners"].items()],
                    "text": f"{verb}{label} {e['amount']}：{who}"}
        raise RuntimeError(f"不认识的事件：{kind}")

    def _legal(self, view) -> dict | None:
        lg = view.legal
        if lg is None:
            return None
        presets = []
        if lg.raise_max:
            if lg.raise_min < lg.raise_max:
                presets = [{"key": "min", "label": "最小", "to": lg.raise_min},
                           {"key": "half", "label": "半池", "to": Table.pot_size(view, 0.5)},
                           {"key": "pot", "label": "满池", "to": Table.pot_size(view, 1.0)}]
            presets.append({"key": "allin", "label": "全下", "to": lg.raise_max})
        return {"fold": lg.fold, "check": lg.check, "call": lg.call,
                "call_allin": lg.call > 0 and lg.call == view.stacks[view.seat],
                "raise_min": lg.raise_min, "raise_max": lg.raise_max,
                "opening": view.current_bet == 0,  # 这条街还没人下注：按钮写“下注”而不是“加注到”
                "presets": presets}

    def _result(self) -> dict | None:
        game = self.game
        result = game.result
        if not game.hand_over or result is None:
            return None
        delta = result.deltas[HUMAN]
        text = f"这一手你赢了 {delta}" if delta > 0 else f"这一手你输了 {-delta}" if delta < 0 else "这一手你不输不赢"
        return {
            "showdown": result.showdown,
            "pot_total": result.pot_total,
            "pots": [{"label": self._pot_label(i), "amount": p["amount"], "eligible": list(p["eligible"]),
                      "winners": [{"seat": s, "amount": v} for s, v in p["winners"].items()]}
                     for i, p in enumerate(result.pots)],
            "shown": [{"seat": seat, "cards": [code(c) for c in hole], "made": describe(value)}
                      for seat, (hole, value) in result.shown.items()],
            "deltas": list(result.deltas),
            "delta": delta,
            "text": text,
        }

    def _stats(self) -> dict:
        st, cfg = self.stats, self.config
        game = self.game
        # 打到一半就结束的那手不算：按这手开始前的筹码记
        now = game.stacks[HUMAN] if game.hand_over else game.start_stacks[HUMAN]
        paid = cfg["stack"] * (1 + self.buyins[HUMAN])  # 一共买入了多少：输赢要和它比
        net = now - paid
        return {"hands": st["hands"], "won": st["won"], "biggest": st["biggest"],
                "start": cfg["stack"], "buyins": 1 + self.buyins[HUMAN], "paid": paid,
                "now": now, "net": net, "net_bb": net / cfg["bb"],
                # 手数太少时“每百手”这个数没有意义，和命令行一样 20 手以后才给
                "bb100": net / cfg["bb"] / st["hands"] * 100 if st["hands"] >= 20 else None}

    def _state(self, events: list[dict]) -> dict:
        game = self.game
        view = game.view(HUMAN)  # 你的底牌、能做的动作只从你这个座位的 View 里取
        over = self._game_over()
        if over:
            waiting = "game_over"
        elif game.hand_over:
            waiting = "next_hand"
        else:
            waiting = "you" if game.to_act == HUMAN else "bot"

        def shown(i):  # 随机抽的风格，这一局结束以后才能说
            return bool(over) or not self.hidden[i]

        return {
            "game_no": self.game_no,
            "hand_no": view.hand_no,
            "config": dict(self.config),
            "sb": view.sb, "bb": view.bb,
            "button": view.button, "sb_seat": game.sb_seat, "bb_seat": game.bb_seat,
            "street": view.street, "street_name": STREET_NAMES[view.street],
            "seats": [{"seat": i, "name": name,
                       "key": "human" if i == HUMAN else self.keys[i] if shown(i) else MYSTERY["key"],
                       "style": NAMES[self.keys[i]] if i != HUMAN and shown(i) else None,
                       "mystery": self.hidden[i],
                       "out": game.start_stacks[i] == 0}  # 这手牌开始前就没筹码了：不发牌
                      for i, name in enumerate(view.names)],
            "hole": [code(c) for c in view.hole],
            "table": self._snapshot(),  # 和最后一个事件带的那张一样；测试里拿它和 View 对账
            "to_act": game.to_act,
            "waiting": waiting,       # you / bot / next_hand / game_over：页面下一步该干什么
            "legal": self._legal(view),
            "hand_over": game.hand_over,
            "result": self._result(),
            "game_over": over,
            # 你输光了但还能再买入：页面这时不自动发下一手，等你点“再买入”
            "busted": not over and game.hand_over and game.stacks[HUMAN] == 0,
            "buyins": list(self.buyins),
            "stats": self._stats(),
            "events": events,
        }
