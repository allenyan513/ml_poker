"""牌的抽象：把“看起来不同、打起来差不多”的牌并成一档，让决策点少到训练得动。

翻前不用并：1326 种起手牌本来就只有 169 类（preflop.py），一点信息都不丢。
翻牌后按“牌力”分档。牌力 = 对一个拿随机两张牌的对手、把没发的公共牌随机发完，自己的胜率（平分算一半）。
把所有可能的牌按牌力从低到高排队，切成人数相等的 k 档：第 0 档是最差的 1/k，第 k-1 档是最好的 1/k。
决策点里不再写具体的牌，只写“第几档”：`b7:pc/xh` = 这条街我的牌在第 7 档，动作串是 pc/xh。

每条街重新分档，而且只记当前这条街的档（不记上一条街是第几档）。

三样东西：

- strength(hole, board)：牌力。河牌把对手的 990 种牌全部比一遍（精确）；翻牌、转牌抽样估算。
- 分档线（data/strength_cuts.json，进了 git）：每条街牌力的 999 个千分位点。有了它，任何一手牌都能直接查到第几档。
- 牌池 Pool（apps/poker/data/deal_pool.bin，不进 git）：预先发好的一大批牌，每手牌两个人三条街的牌力都算好了。
  算一次牌力要 1～3 毫秒，比训练一轮还慢几倍，所以不能边训练边算：先花几分钟把牌池算好，训练时从里面抽。

Abstracted 是接上了分档的缩小版德州，还是 toy/base.py 那个接口。

    uv run buckets                       # 分档线、每档长什么样、决策点从多少降到多少
    uv run buckets --hand "As Kd" "Ah 7c 2d"    # 一手牌的牌力和档
    uv run buckets --build 400000        # 重新发牌池、重新定分档线（10 个核约 5 分钟）
    uv run buckets --try 30              # 在小的下注方案上试训 30 秒，看不同档学到的打法
"""

from __future__ import annotations

import json
import random
from array import array
from bisect import bisect_right
from pathlib import Path

from .betting import Rules, Tree
from .cards import cards as parse_cards
from .cards import evaluate, pretty
from .hunl import HeadsUp, describe_rules
from .preflop import CLASSES, INDEX, hand_class

SAMPLES = 500           # 翻牌、转牌估算牌力时抽多少次（误差约 0.5 / sqrt(次数) = 0.022）
STREETS = ("翻牌", "转牌", "河牌")
CUTS_FILE = Path(__file__).parent / "data" / "strength_cuts.json"
_DECK = list(range(52))


def strength(hole, board, samples: int = SAMPLES) -> float:
    """对一个随机对手的胜率。同样的牌永远得到同样的数（抽样的种子由牌决定）。"""
    hole, board = list(hole), list(board)
    seen = set(hole) | set(board)
    deck = [c for c in _DECK if c not in seen]
    score = 0  # 赢一次 2 分，平一次 1 分
    if len(board) == 5:  # 河牌：对手的 990 种牌全部比一遍
        mine = evaluate(hole + board)
        for i, a in enumerate(deck):
            for b in deck[i + 1:]:
                theirs = evaluate([a, b] + board)
                if theirs < mine:
                    score += 2
                elif theirs == mine:
                    score += 1
        return score / 1980
    key = 0
    for c in sorted(hole) + sorted(board):
        key = key * 53 + c + 1
    sample = random.Random(key).sample
    missing = 5 - len(board)
    for _ in range(samples):
        drawn = sample(deck, missing + 2)
        full = board + drawn[:missing]
        mine, theirs = evaluate(hole + full), evaluate(drawn[missing:] + full)
        if theirs < mine:
            score += 2
        elif theirs == mine:
            score += 1
    return score / (2 * samples)


def strengths(deal, samples: int = SAMPLES) -> list[int]:
    """一手发好的牌（9 张）里两个人三条街的牌力，单位万分之一：小盲的翻牌、转牌、河牌，然后大盲的。"""
    out = []
    for p in (0, 1):
        hole = deal[2 * p:2 * p + 2]
        for shown in (3, 4, 5):
            out.append(round(10000 * strength(hole, deal[4:4 + shown], samples)))
    return out


# ---- 牌池 ----

def _chunk(args) -> tuple[bytes, bytes]:
    seed, count, samples = args
    rng = random.Random(seed)
    cards, values = bytearray(), array("H")
    for _ in range(count):
        deal = rng.sample(_DECK, 9)
        cards += bytes(deal)
        values.extend(strengths(deal, samples))
    return bytes(cards), values.tobytes()


class Pool:
    """预先发好的牌。cards 每手 9 个字节，values 每手 6 个牌力（万分之一）。"""

    def __init__(self, cards: bytes, values: array, samples: int, seed: int):
        self.cards, self.values, self.samples, self.seed = cards, values, samples, seed
        self.n = len(cards) // 9

    @classmethod
    def build(cls, n: int, samples: int = SAMPLES, seed: int = 1, workers: int | None = None, say=None) -> "Pool":
        import time
        jobs = [(seed * 1_000_003 + i, min(500, n - start), samples) for i, start in enumerate(range(0, n, 500))]
        cards, values = bytearray(), array("H")
        started = time.perf_counter()

        def take(done, part):
            cards.extend(part[0])
            values.frombytes(part[1])
            if say and (done % 100 == 0 or done == len(jobs)):
                say(f"  {len(cards) // 9:>9,} / {n:,} 手   {time.perf_counter() - started:5.0f} 秒")

        if workers == 1 or len(jobs) == 1:
            for i, job in enumerate(jobs, 1):
                take(i, _chunk(job))
        else:
            from multiprocessing import Pool as Processes
            with Processes(workers) as procs:
                for i, part in enumerate(procs.imap(_chunk, jobs), 1):
                    take(i, part)
        return cls(bytes(cards), values, samples, seed)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        head = json.dumps({"deals": self.n, "samples": self.samples, "seed": self.seed}).encode()
        with open(path, "wb") as f:
            f.write(head + b"\n" + self.cards + self.values.tobytes())

    @classmethod
    def load(cls, path: Path) -> "Pool":
        with open(path, "rb") as f:
            head = json.loads(f.readline())
            cards = f.read(9 * head["deals"])
            values = array("H")
            values.frombytes(f.read())
        if len(values) != 6 * head["deals"]:
            raise ValueError(f"牌池文件不完整：{path}")
        return cls(cards, values, head["samples"], head["seed"])

    def cuts(self) -> dict:
        """每条街牌力的 999 个千分位点：把这条街所有的牌力排好队，第 i 个点左边正好是 i/1000 的牌。"""
        streets = []
        for street in range(3):
            ordered = sorted(self.values[street::6]) + sorted(self.values[street + 3::6])
            ordered.sort()
            streets.append([ordered[len(ordered) * i // 1000] for i in range(1, 1000)])
        return {"deals": self.n, "samples": self.samples, "seed": self.seed, "streets": streets}

    def table(self, buckets: "Buckets") -> bytes:
        """训练用的表，每手牌 17 个字节：9 张牌，两人的翻前类别，小盲三条街的档，大盲三条街的档。"""
        out = bytearray()
        cards, values = self.cards, self.values
        bounds = buckets.bounds
        for i in range(self.n):
            deal = cards[9 * i:9 * i + 9]
            out += deal
            out.append(INDEX[hand_class(deal[0], deal[1])])
            out.append(INDEX[hand_class(deal[2], deal[3])])
            for j in range(6):
                out.append(bisect_right(bounds[j % 3], values[6 * i + j]))
        return bytes(out)


def default_pool_path() -> Path:
    root = Path(__file__).resolve().parents[2]  # apps/poker
    return (root if (root / "pyproject.toml").exists() else Path.cwd()) / "data" / "deal_pool.bin"


# ---- 分档 ----

def load_cuts(path: Path = CUTS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Buckets:
    """把牌力换成第几档。k 档人数相等：分档线取千分位点里的第 1/k、2/k…… 处。"""

    def __init__(self, k: int = 10, cuts: dict | None = None):
        if not 1 <= k <= 250:
            raise ValueError("档数要在 1 到 250 之间")
        cuts = cuts or load_cuts()
        self.k = k
        self.samples = cuts["samples"]
        self.bounds = [[street[round(i * 1000 / k) - 1] for i in range(1, k)] for street in cuts["streets"]]

    def of(self, street: int, value: int) -> int:
        """street 1 翻牌、2 转牌、3 河牌；value 是万分之一为单位的牌力。"""
        return bisect_right(self.bounds[street - 1], value)

    def bucket(self, hole, board) -> int:
        """现算一手牌在第几档（翻牌后才有档）。对局的时候用这个。"""
        return self.of(len(board) - 2, round(10000 * strength(hole, board, self.samples)))

    def span(self, street: int, b: int) -> tuple[float, float]:
        """第 b 档的牌力范围。"""
        bounds = self.bounds[street - 1]
        return (bounds[b - 1] / 10000 if b else 0.0, bounds[b] / 10000 if b < self.k - 1 else 1.0)

    def pack(self, deal) -> bytes:
        """把一手现发的牌变成 Pool.table 里的一行（现算牌力，慢）。"""
        values = strengths(deal, self.samples)
        row = [*deal, INDEX[hand_class(deal[0], deal[1])], INDEX[hand_class(deal[2], deal[3])]]
        return bytes(row + [self.of(j % 3 + 1, v) for j, v in enumerate(values)])


class Abstracted(HeadsUp):
    """缩小版单挑德州 + 牌的抽象。决策点：翻前 `AKs:动作串`，翻牌后 `b档:动作串`。

    状态里的“牌”是 17 个字节（见 Pool.table）：档已经算好放在里面，训练时查一下就行。
    给了牌池就从牌池里抽；没给就现发现算（每手几毫秒，只适合演示和对局）。
    """

    def __init__(self, rules: Rules = Rules(), k: int = 10, pool: Pool | None = None, cuts: dict | None = None):
        super().__init__(rules)
        self.buckets = Buckets(k, cuts)
        self.k = k
        self.title += f"，翻牌后每条街 {k} 档"
        self._rows = pool.table(self.buckets) if pool else None
        self._n = pool.n if pool else 0
        self._pre = [name + ":" for name in CLASSES]
        self._post = [f"b{b}:" for b in range(k)]

    def draw(self, s, rng: random.Random):
        if self._rows is None:
            return self.buckets.pack(rng.sample(_DECK, 9))
        i = 17 * rng.randrange(self._n)
        return self._rows[i:i + 17]

    def infoset(self, s) -> str:
        deal, node = s
        if node.street == 0:
            return self._pre[deal[9 + node.player]] + node.history
        return self._post[deal[10 + 3 * node.player + node.street]] + node.history

    def infoset_count(self) -> int:
        """决策点一共有多少个：翻前每个下注局面 × 169 类，翻牌后每个下注局面 × k 档。"""
        d = Tree(self.rules).count()["decisions"]
        return d[0] * 169 + sum(d[1:]) * self.k


# ---- 给人看的 ----

def _show(cs) -> str:
    return " ".join(pretty(c) for c in cs)


def show_summary(k: int, pool: Pool | None, say, cuts: dict | None = None) -> None:
    cuts = cuts or load_cuts()
    buckets = Buckets(k, cuts)
    say(f"翻牌后每条街分 {k} 档，每档人数相等。牌力 = 对一个随机对手的胜率。")
    say(f"分档线来自 {cuts['deals']:,} 手随机发的牌（每条街 {2 * cuts['deals']:,} 个牌力）。")
    say()
    say(f"  {'档':<4}" + "".join(f"{name + '的牌力':>16}" for name in STREETS))
    for b in range(k):
        cells = []
        for street in (1, 2, 3):
            lo, hi = buckets.span(street, b)
            cells.append(f"{lo:>9.0%} ～ {hi:<4.0%}")
        say(f"  b{b:<4}" + "".join(f"{c:>19}" for c in cells))
    if pool:
        say()
        say("每档里随便挑两手牌看看（翻牌）：左边是底牌，右边是公共牌")
        rng = random.Random(4)
        found: dict[int, list[str]] = {b: [] for b in range(k)}
        for _ in range(40 * k):
            i = rng.randrange(pool.n)
            b = buckets.of(1, pool.values[6 * i])
            if len(found[b]) < 2:
                deal = pool.cards[9 * i:9 * i + 9]
                found[b].append(f"{_show(deal[0:2])} | {_show(deal[4:7])}  {pool.values[6 * i] / 100:.0f}%")
        for b in range(k):
            say(f"  b{b:<4}" + "      ".join(f"{text:<28}" for text in found[b]))
    say()
    rules = Rules()
    d = Tree(rules).count()["decisions"]
    from .hunl import CARD_STATES, _big
    exact = sum(n * c for n, c in zip(d, CARD_STATES))
    say(f"决策点（下注方案 {rules.sizes}/{rules.cap}）：")
    say(f"  不并牌            {_big(exact)}")
    for kk in sorted({10, 20, 50, k}):
        mark = "   ← 现在" if kk == k else ""
        say(f"  每条街 {kk:>3} 档     {_big(d[0] * 169 + sum(d[1:]) * kk)}{mark}")


def show_hand(hole_text: str, board_text: str, k: int, say, cuts: dict | None = None) -> None:
    hole, board = parse_cards(hole_text), parse_cards(board_text)
    if len(hole) != 2 or len(board) not in (3, 4, 5) or len(set(hole + board)) != len(hole + board):
        raise ValueError("要 2 张底牌和 3～5 张公共牌，不能有重复的牌")
    buckets = Buckets(k, cuts)
    say(f"底牌 {_show(hole)}（翻前类别 {hand_class(*hole)}），公共牌 {_show(board)}")
    for shown in range(3, len(board) + 1):
        value = strength(hole, board[:shown], buckets.samples)
        b = buckets.of(shown - 2, round(10000 * value))
        lo, hi = buckets.span(shown - 2, b)
        say(f"  {STREETS[shown - 3]} {_show(board[:shown]):<16} 牌力 {value:6.1%}   第 {b} 档（{k} 档里，范围 {lo:.0%}～{hi:.0%}）")


def try_training(k: int, pool: Pool, seconds: float, seed: int, say, cuts: dict | None = None,
                 hands: int = 20000) -> dict:
    """在很小的下注方案上试训一会儿：看决策点有没有被填满、不同档学到的打法像不像样。"""
    import time

    from .toy.mccfr import MCCFR

    rules = Rules(sizes="p", cap=1)
    game = Abstracted(rules, k, pool, cuts)
    say(f"试训：{game.title}")
    say(f"决策点一共 {game.infoset_count():,} 个。训练 {seconds:g} 秒……")
    solver = MCCFR(game, seed=seed)
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        solver.run(200)
    spent = time.perf_counter() - started
    learned = solver.average()
    say(f"  {solver.iterations:,} 轮（每秒 {solver.iterations / spent:,.0f} 轮），走到过 {len(learned):,} 个决策点"
        f"（{len(learned) / game.infoset_count():.0%}）")
    say()
    say("河牌，前面一路过牌，底池 2 个大盲。学到的打法（每档一行）：")
    say(f"  {'档':<5}{'大盲先行动：下注的比例':<22}{'小盲面对满池下注：跟注的比例'}")
    bet, call = [], []
    for b in range(k):
        first = learned.get(f"b{b}:cx/xx/xx/", {})
        facing = learned.get(f"b{b}:cx/xx/xx/p", {})
        bet.append(1 - first.get("x", 1.0))
        call.append(1 - facing.get("f", 1.0))
        say(f"  b{b:<6}{bet[-1]:>10.0%}  {'█' * round(20 * bet[-1]):<22}{call[-1]:>10.0%}  {'█' * round(20 * call[-1])}")

    rng = random.Random(seed + 1)
    total = 0.0
    for i in range(hands):
        seat = i % 2  # 轮流坐小盲和大盲
        total += play_hand(game, (learned, None) if seat == 0 else (None, learned), rng)[seat]
    say()
    say(f"和乱打的对手打 {hands:,} 手（轮流坐两个位置）：平均每手赢 {total / hands:+.2f} 个大盲。")
    return {"iterations": solver.iterations, "seen": len(learned), "total": game.infoset_count(),
            "bet": bet, "call": call, "edge": total / hands}


def play_hand(game: HeadsUp, by_seat, rng: random.Random, deal=None) -> tuple[float, float]:
    """两个策略各坐一个位置打一手。策略是 None，或者某个决策点它没见过，就在能做的动作里随便挑。

    策略里每个动作的数字是权重，不要求加起来等于 1。deal 可以指定发哪手牌（不给就抽一手）。
    """
    s = game.next(game.root(), game.draw(game.root(), rng) if deal is None else deal)
    while not game.is_over(s):
        strategy = by_seat[s[1].player]
        probs = strategy.get(game.infoset(s)) if strategy else None
        if probs:
            a = rng.choices(list(probs), weights=list(probs.values()))[0]
        else:
            a = rng.choice(game.actions(s))
        s = game.next(s, a)
    return game.payoff(s)


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="buckets", description="牌的抽象：翻牌后按牌力分档")
    parser.add_argument("-k", "--k", type=int, default=10, help="翻牌后每条街分几档（默认 10）")
    parser.add_argument("--hand", nargs=2, metavar=("底牌", "公共牌"), help='一手牌的牌力和档，例如 --hand "As Kd" "Ah 7c 2d"')
    parser.add_argument("--build", type=int, nargs="?", const=400_000, metavar="手数",
                        help="重新发牌池、重新定分档线（默认 40 万手）")
    parser.add_argument("--try", dest="seconds", type=float, nargs="?", const=30.0, metavar="秒",
                        help="在小的下注方案上试训（默认 30 秒）")
    parser.add_argument("--pool", type=Path, help="牌池文件（默认 data/deal_pool.bin）")
    parser.add_argument("--cuts", type=Path, default=CUTS_FILE, help="分档线文件（默认用包里自带的）")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    path = args.pool or default_pool_path()
    try:
        if args.build:
            say(f"发 {args.build:,} 手牌，算每手牌两个人三条街的牌力：")
            pool = Pool.build(args.build, seed=args.seed, say=say)
            pool.save(path)
            with open(args.cuts, "w", encoding="utf-8") as f:
                json.dump(pool.cuts(), f, separators=(",", ":"))
            say(f"牌池存在 {path}，分档线存在 {args.cuts}")
            return
        cuts = load_cuts(args.cuts)
        if args.hand:
            show_hand(args.hand[0], args.hand[1], args.k, say, cuts)
            return
        pool = Pool.load(path) if path.exists() else None
        if args.seconds is not None:
            if pool is None:
                parser.error(f"没有牌池（{path}）。先运行 buckets --build")
            try_training(args.k, pool, args.seconds, args.seed, say, cuts)
        else:
            show_summary(args.k, pool, say, cuts)
            if pool is None:
                say()
                say(f"（没有牌池 {path}，所以没有例子。运行 buckets --build 生成。）")
    except ValueError as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
