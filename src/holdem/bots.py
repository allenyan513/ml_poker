"""第一代机器人：不学习，只按“估算胜率 vs 底池赔率”做决定，用几个参数调出三种性格。

机器人只拿得到 View，看不到别人的底牌。以后训练出来的 AI 实现同一个 act(view) 就能坐上同一张桌子。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .game import CALL, CHECK, FOLD, PREFLOP, RAISE, Action, View
from .odds import equity, strength


@dataclass(frozen=True)
class Style:
    key: str
    name: str
    open_at: float       # 没人下注时，强度到这个数就下注
    raise_at: float      # 面对下注时，强度到这个数就加注
    margin: float        # 跟注要比底池赔率多出多少胜率；负数 = 赔率不够也爱跟
    respect: float       # 对手下得越重越谨慎：额外要求 = respect × 下注占底池的比例
    preflop_fold: float  # 翻牌前面对下注，强度低于它直接不玩
    bluff: float         # 牌不够时偷一手（下注）的概率
    size: tuple[float, float]  # 下注大小：占底池比例的范围


STYLES = {
    "c": Style("c", "爱跟注", open_at=0.80, raise_at=0.90, margin=-0.08, respect=0.00,
               preflop_fold=0.00, bluff=0.00, size=(0.4, 0.6)),
    "t": Style("t", "紧凶", open_at=0.62, raise_at=0.75, margin=0.04, respect=0.12,
               preflop_fold=0.47, bluff=0.05, size=(0.6, 0.9)),
    "l": Style("l", "松凶", open_at=0.52, raise_at=0.66, margin=-0.02, respect=0.05,
               preflop_fold=0.38, bluff=0.18, size=(0.6, 1.0)),
}


class Bot:
    def __init__(self, style: Style | str, seed: int | None = None, iters: int = 300):
        self.style = STYLES[style] if isinstance(style, str) else style
        self.rng = random.Random(seed)
        self.iters = iters  # 每次决定模拟多少局；300 局的误差约 3%，对规则机器人够用

    def act(self, view: View) -> Action:
        st, rng, lg = self.style, self.rng, view.legal
        n_opp = view.opponents
        eq = equity(list(view.hole), list(view.board), n_opp, self.iters, rng)
        s = strength(eq, n_opp)
        pot, call = view.pot, lg.call
        raises = sum(1 for street, _, kind, _ in view.history
                     if street == view.street and kind == "raise")

        if call == 0:
            if lg.raise_max and (s >= st.open_at or rng.random() < st.bluff):
                return self._raise(view)
            return CHECK

        if view.street == PREFLOP and s < st.preflop_fold:
            return FOLD
        if view.street == PREFLOP and raises == 0:
            bar = st.open_at  # 翻牌前只有盲注：这是“开池”，按下注的标准
        else:
            bar = st.raise_at + 0.10 * raises  # 每多一轮加注就要更强的牌才继续加，免得互相加到全下
        if lg.raise_max and s >= bar:
            return self._raise(view)
        if lg.raise_max and raises <= 1 and rng.random() < st.bluff / 3:
            return self._raise(view)
        need = call / (pot + call)
        pressure = min(call / max(pot - call, 1), 1.5)  # 对手这一注占原底池的比例
        if eq >= need + st.margin + st.respect * pressure:
            return CALL
        return FOLD

    def _raise(self, view: View) -> Action:
        lg = view.legal
        frac = self.rng.uniform(*self.style.size)
        to = view.current_bet + round(frac * (view.pot + lg.call))
        to = max(lg.raise_min, min(to, lg.raise_max))
        if to > 0.75 * lg.raise_max:  # 已经投进去大半了，不留零头
            to = lg.raise_max
        return RAISE(to)


class RandomBot:
    """乱打：在合法动作里随机选。用来压测引擎，也是机器人至少要赢过的对手。"""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, view: View) -> Action:
        rng, lg = self.rng, view.legal
        options = ["passive"]
        if lg.fold:
            options.append("fold")
        if lg.raise_max:
            options.append("raise")
        pick = rng.choice(options)
        if pick == "fold":
            return FOLD
        if pick == "raise":
            r = rng.random()
            if r < 0.5:
                return RAISE(lg.raise_min)
            if r < 0.8:
                return RAISE(rng.randint(lg.raise_min, lg.raise_max))
            return RAISE(lg.raise_max)
        return CHECK if lg.check else CALL
