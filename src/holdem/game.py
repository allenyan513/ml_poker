"""无限注德州的牌局引擎：发牌、下注轮、边池、结算。

这里不打印、不读输入，也不知道谁是人谁是机器人。外面的循环是：

    while not game.hand_over:
        view = game.view(game.to_act)      # 只含这个座位看得到的信息
        game.apply(player.act(view))       # 校验并推进

规则：盲注固定；最小加注 = 上一次完整加注的增量；不足额的全下不重新打开加注；
没人跟的部分退回；边池按投入分层；平分时多出的零头给庄家左手边第一个赢家。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .cards import code, evaluate

PREFLOP, FLOP, TURN, RIVER = range(4)
STREETS = ("preflop", "flop", "turn", "river")


class IllegalAction(ValueError):
    """动作不合法。message 是可以直接给人看的中文原因。"""


@dataclass(frozen=True)
class Action:
    kind: str        # fold / check / call / raise
    amount: int = 0  # 只有 raise 用：把自己这条街的总投入加到多少（下注也算 raise）


FOLD = Action("fold")
CHECK = Action("check")
CALL = Action("call")


def RAISE(to: int) -> Action:
    return Action("raise", to)


@dataclass(frozen=True)
class Legal:
    """轮到某人时能做什么。"""
    fold: bool
    check: bool
    call: int       # 跟注要补多少筹码；0 = 没人下注，过牌即可
    raise_min: int  # 加注到的下限；0 = 现在不能加注
    raise_max: int  # 加注到的上限（全下）


@dataclass(frozen=True)
class View:
    """一个座位能看到的全部信息。机器人和提示只能拿到它，拿不到 Game。

    注意这里没有别人的底牌，也没有还没发出来的牌。
    """
    seat: int
    hole: tuple[int, int]
    board: tuple[int, ...]
    street: int
    hand_no: int
    names: tuple[str, ...]
    button: int
    sb: int
    bb: int
    pot: int                  # 底池总额，含这条街已经下的注
    stacks: tuple[int, ...]   # 每人手里还剩的筹码
    bets: tuple[int, ...]     # 每人这条街已投入
    in_hand: tuple[bool, ...]  # 还没弃牌
    current_bet: int          # 这条街的最高投入
    legal: Legal | None       # 没轮到这个座位时是 None
    history: tuple[tuple[int, int, str, int], ...]  # 本手的公开动作：(街, 座位, 动作, 加到多少)

    @property
    def opponents(self) -> int:
        return sum(self.in_hand) - 1


@dataclass(frozen=True)
class HandResult:
    showdown: bool
    pot_total: int
    pots: tuple[dict, ...]   # {"amount": 120, "eligible": [0, 1], "winners": {0: 120}}
    shown: dict              # 摊牌亮出的牌：座位 -> (底牌, 牌力)
    deltas: tuple[int, ...]  # 每人这手净输赢


class Game:
    def __init__(self, names, stack: int = 200, sb: int = 1, bb: int = 2,
                 seed: int | None = None, button: int | None = None):
        if not 2 <= len(names) <= 9:
            raise ValueError("需要 2~9 个玩家")
        self.names = list(names)
        self.n = len(names)
        self.sb, self.bb = sb, bb
        self.stacks = [stack] * self.n
        self.rng = random.Random(seed)
        first = self.rng.randrange(self.n) if button is None else button
        self.button = (first - 1) % self.n  # start_hand 会先把庄往下移一位
        self.hand_no = 0
        self.hand_over = True
        self.to_act: int | None = None
        self.result: HandResult | None = None
        self.events: list[dict] = []
        self.board: list[int] = []
        self.holes: list[list[int] | None] = [None] * self.n

    # ---- 一手牌的开始 ----

    def can_start(self) -> bool:
        return sum(1 for s in self.stacks if s > 0) >= 2

    def start_hand(self, holes: dict | None = None, board: list[int] | None = None) -> None:
        """发一手新牌。holes / board 可以指定一部分牌（测试用），其余随机。"""
        if not self.hand_over:
            raise RuntimeError("上一手还没打完")
        if not self.can_start():
            raise RuntimeError("至少要两个人有筹码")
        n = self.n
        self.hand_no += 1
        self.in_hand = [s > 0 for s in self.stacks]
        self.button = self._next_live(self.button)
        self.start_stacks = list(self.stacks)
        self.bets = [0] * n
        self.total = [0] * n       # 每人这手一共投入了多少，分边池用
        self.acted_at = [None] * n  # 每人这条街上次行动时的最高注；None = 还没行动过
        self.street = PREFLOP
        self.board = []
        self.events = []
        self.result = None
        self.hand_over = False

        holes = dict(holes or {})
        board = list(board or [])
        used = set(board)
        for h in holes.values():
            used.update(h)
        deck = [c for c in range(52) if c not in used]
        self.rng.shuffle(deck)
        self.holes = [None] * n
        for seat in range(n):
            if self.in_hand[seat]:
                self.holes[seat] = list(holes.get(seat) or (deck.pop(), deck.pop()))
        self._runout = board + [deck.pop() for _ in range(5 - len(board))]

        live = sum(self.in_hand)
        sb_seat = self.button if live == 2 else self._next_live(self.button)  # 单挑时庄家是小盲
        bb_seat = self._next_live(sb_seat)
        self.sb_seat, self.bb_seat = sb_seat, bb_seat
        self._post(sb_seat, self.sb, "sb")
        self._post(bb_seat, self.bb, "bb")
        # 多人桌上大盲不够也按完整大盲算；单挑时只按实际投入算，免得让人去“跟”一个会被退回的注
        self.current_bet = max(self.bets) if live == 2 else self.bb
        self.min_raise = self.bb
        self.to_act = self._find_actor(bb_seat)
        if self.to_act is None:  # 盲注就把人打光了，直接发完
            self._next_street()

    def _next_live(self, seat: int) -> int:
        for i in range(1, self.n + 1):
            s = (seat + i) % self.n
            if self.in_hand[s]:
                return s
        raise RuntimeError("没有人在牌局里")

    def _post(self, seat: int, amount: int, kind: str) -> None:
        paid = self._pay(seat, amount)
        self.events.append({"type": "blind", "seat": seat, "kind": kind, "amount": paid})

    def _pay(self, seat: int, amount: int) -> int:
        amount = min(amount, self.stacks[seat])
        self.stacks[seat] -= amount
        self.bets[seat] += amount
        self.total[seat] += amount
        return amount

    # ---- 轮到谁、能做什么 ----

    def _needs_action(self, seat: int) -> bool:
        if not self.in_hand[seat] or self.stacks[seat] == 0:
            return False
        if self.bets[seat] < self.current_bet:
            return True
        if self.acted_at[seat] is None:
            # 还没表态，但只有在还有别人能下注时才需要问
            return sum(1 for i in range(self.n) if self.in_hand[i] and self.stacks[i] > 0) >= 2
        return False

    def _find_actor(self, after: int) -> int | None:
        for i in range(1, self.n + 1):
            s = (after + i) % self.n
            if self._needs_action(s):
                return s
        return None

    def legal(self) -> Legal:
        seat = self.to_act
        if seat is None:
            raise IllegalAction("现在没有人需要行动")
        owe = self.current_bet - self.bets[seat]
        stack = self.stacks[seat]
        others_can_act = any(self.in_hand[i] and self.stacks[i] > 0 for i in range(self.n) if i != seat)
        last = self.acted_at[seat]
        reopened = last is None or self.current_bet - last >= self.min_raise
        if stack > owe and others_can_act and reopened:
            raise_max = self.bets[seat] + stack
            raise_min = min(self.current_bet + self.min_raise, raise_max)
        else:
            raise_min = raise_max = 0
        return Legal(fold=owe > 0, check=owe == 0, call=min(owe, stack),
                     raise_min=raise_min, raise_max=raise_max)

    def view(self, seat: int) -> View:
        return View(
            seat=seat,
            hole=tuple(self.holes[seat] or ()),
            board=tuple(self.board),
            street=self.street,
            hand_no=self.hand_no,
            names=tuple(self.names),
            button=self.button,
            sb=self.sb,
            bb=self.bb,
            pot=sum(self.total),
            stacks=tuple(self.stacks),
            bets=tuple(self.bets),
            in_hand=tuple(self.in_hand),
            current_bet=self.current_bet,
            legal=self.legal() if seat == self.to_act else None,
            history=tuple((e["street"], e["seat"], e["kind"], e["to"])
                          for e in self.events if e["type"] == "action"),
        )

    # ---- 执行动作 ----

    def apply(self, action: Action) -> None:
        """执行当前玩家的动作。不合法时抛 IllegalAction，牌局状态不变。"""
        if self.hand_over or self.to_act is None:
            raise IllegalAction("这手牌已经结束了")
        seat = self.to_act
        lg = self.legal()
        kind = action.kind
        is_bet = False
        paid = 0
        if kind == "fold":
            if not lg.fold:
                raise IllegalAction("没有人下注，可以免费过牌，不用弃牌")
            self.in_hand[seat] = False
        elif kind == "check":
            if not lg.check:
                raise IllegalAction(f"前面有人下注，过不了牌：要么跟注 {lg.call}，要么弃牌")
        elif kind == "call":
            if lg.call == 0:
                raise IllegalAction("没有人下注，直接过牌就行")
            paid = self._pay(seat, lg.call)
        elif kind == "raise":
            to = action.amount
            if lg.raise_max == 0:
                raise IllegalAction("现在不能加注：筹码不够，或者其他人都已经全下")
            if not isinstance(to, int) or isinstance(to, bool):
                raise IllegalAction("加注数额必须是整数")
            if to > lg.raise_max:
                raise IllegalAction(f"筹码不够，最多加到 {lg.raise_max}（全下）")
            if to < lg.raise_min:
                raise IllegalAction(f"加注太小，至少要加到 {lg.raise_min}")
            is_bet = self.current_bet == 0
            increase = to - self.current_bet
            paid = self._pay(seat, to - self.bets[seat])
            if increase >= self.min_raise:  # 不足额的全下不改变最小加注额
                self.min_raise = increase
            self.current_bet = to
        else:
            raise IllegalAction(f"不认识的动作：{kind}")

        self.acted_at[seat] = self.current_bet
        self.events.append({
            "type": "action", "street": self.street, "seat": seat, "kind": kind,
            "to": self.bets[seat], "paid": paid, "bet": is_bet,
            "allin": self.in_hand[seat] and self.stacks[seat] == 0,
        })

        if sum(self.in_hand) == 1:  # 其他人都弃牌了
            self._finish()
            return
        nxt = self._find_actor(seat)
        if nxt is not None:
            self.to_act = nxt
        else:
            self._next_street()

    def _next_street(self) -> None:
        """这条街下注结束：发下一条街。没人能再下注时一路发到河牌。"""
        while True:
            if self.street == RIVER:
                self._finish()
                return
            self.street += 1
            shown = (0, 3, 4, 5)[self.street]
            new = self._runout[len(self.board):shown]
            self.board = self._runout[:shown]
            self.bets = [0] * self.n
            self.current_bet = 0
            self.min_raise = self.bb
            self.acted_at = [None] * self.n
            self.events.append({"type": "street", "street": self.street, "cards": list(new),
                                "board": list(self.board), "pot": sum(self.total)})
            nxt = self._find_actor(self.button)  # 翻牌后从庄家左手边开始
            if nxt is not None:
                self.to_act = nxt
                return

    # ---- 结算 ----

    def _finish(self) -> None:
        n = self.n
        self.to_act = None
        self.hand_over = True

        # 没人跟的部分退回（比如我下 100，对手只剩 40 全下）
        order = sorted(range(n), key=lambda i: self.total[i], reverse=True)
        extra = self.total[order[0]] - self.total[order[1]]
        if extra > 0:
            seat = order[0]
            self.total[seat] -= extra
            self.stacks[seat] += extra
            self.events.append({"type": "refund", "seat": seat, "amount": extra})

        alive = [i for i in range(n) if self.in_hand[i]]
        showdown = len(alive) > 1
        shown = {}
        if showdown:
            for i in alive:
                shown[i] = (tuple(self.holes[i]), evaluate(self.holes[i] + self.board))
            self.events.append({"type": "showdown",
                                "hands": {i: list(self.holes[i]) for i in alive},
                                "values": {i: shown[i][1] for i in alive}})

        # 按投入分层：每一层是一个池，只有投入够这一层的人才有资格赢
        levels = sorted({self.total[i] for i in alive})
        pots = []
        prev = 0
        for idx, level in enumerate(levels):
            top = idx == len(levels) - 1
            amount = sum((t if top else min(t, level)) - min(t, prev) for t in self.total)
            eligible = [i for i in alive if self.total[i] >= level]
            prev = level
            if amount == 0:
                continue
            if showdown:
                best = max(shown[i][1] for i in eligible)
                winners = [i for i in eligible if shown[i][1] == best]
            else:
                winners = eligible
            # 零头从庄家左手边开始，一人一个
            winners.sort(key=lambda i: (i - self.button - 1) % n)
            share, odd = divmod(amount, len(winners))
            won = {}
            for k, seat in enumerate(winners):
                won[seat] = share + (1 if k < odd else 0)
                self.stacks[seat] += won[seat]
            pots.append({"amount": amount, "eligible": eligible, "winners": won})
            self.events.append({"type": "win", "pot": len(pots) - 1, "amount": amount, "winners": dict(won)})

        self.result = HandResult(
            showdown=showdown,
            pot_total=sum(p["amount"] for p in pots),
            pots=tuple(pots),
            shown=shown,
            deltas=tuple(self.stacks[i] - self.start_stacks[i] for i in range(n)),
        )

    # ---- 记录 ----

    def record(self) -> dict:
        """打完的一手牌，转成可以直接存 JSON 的字典（牌写成 'As' 这样的字符串）。"""
        if not self.hand_over or self.result is None:
            raise RuntimeError("这手牌还没打完")

        def clean(e: dict) -> dict:
            e = dict(e)
            for key in ("cards", "board"):
                if key in e:
                    e[key] = [code(c) for c in e[key]]
            if "hands" in e:
                e["hands"] = {str(i): [code(c) for c in h] for i, h in e["hands"].items()}
                e.pop("values", None)
            if "winners" in e:
                e["winners"] = {str(i): v for i, v in e["winners"].items()}
            if "street" in e:
                e["street"] = STREETS[e["street"]]
            return e

        return {
            "hand": self.hand_no,
            "names": list(self.names),
            "sb": self.sb,
            "bb": self.bb,
            "button": self.button,
            "stacks": list(self.start_stacks),
            "holes": [[code(c) for c in h] if h else None for h in self.holes],
            "board": [code(c) for c in self.board],
            "events": [clean(e) for e in self.events],
            "showdown": self.result.showdown,
            "pot": self.result.pot_total,
            "deltas": list(self.result.deltas),
        }
