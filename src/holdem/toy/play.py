"""Command line for the toy games: list every infoset, or sit down and play against a fixed strategy.

    uv run toy kuhn --list              # list the 12 infosets
    uv run toy kuhn                     # play a random opponent
    uv run toy kuhn --opponent answer   # play the textbook solution
    uv run toy kuhn --measure           # measure the exploitability of a few strategies
    uv run toy kuhn --measure honest    # also show the best response to the "honest" strategy
    uv run toy kuhn --train             # train 100,000 iterations of CFR and save the learned strategy
    uv run toy kuhn --opponent cfr      # play the strategy CFR learned
    uv run toy kuhn --show              # see what it learned: textbook comparison, bluffing experiment, training curve
    uv run toy leduc ...                # same commands for Leduc poker (many infosets: round 1 only by default, --all for all)
    uv run toy leduc --train --algo mccfr   # train with sampled CFR instead
    uv run toy leduc --deck 13 --race 20    # on the big 13-rank tree, run both algorithms for 20 seconds each and compare
    uv run toy pushfold --train             # preflop push/fold (10 bb each): learn the 13×13 starting-hand table
    uv run toy pushfold --show --stack 20   # look again with 20 bb (needs --train --stack 20 first)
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
ALGOS = {"cfr": "CFR", "mccfr": "sampled CFR", "deep": "Deep CFR"}
TRAINED_ELSEWHERE = {"deep": "pnpm poker:deep"}  # shown and played here only; training needs PyTorch and lives in holdem/deepcfr/
RULES = {
    "kuhn": "Rules: 3 cards J < Q < K, one dealt to each player. Each antes 1; one betting round, every bet is 1.\n"
            "       Showdown with no bet wins 1; showdown after a called bet wins 2; a player who folds loses 1.",
    "leduc": "Rules: 6 cards, two each of J, Q, K; one dealt to each player, each antes 1.\n"
             "       Round 1 bets are 2, then 1 board card is turned, round 2 bets are 4; at most one bet and one raise per round.\n"
             "       Showdown: pairing the board wins; with no pair the higher card wins; equal hole cards split.",
    "pushfold": "Rules: heads-up hold'em, preflop only. The small blind (first player) posts 0.5, the big blind 1.\n"
                "       The small blind can only go all-in or fold; after an all-in the big blind can only call or fold.\n"
                "       A call goes to showdown, and the result is the average worked out from the two hands' equity.",
}


def _pick(keys, everything: bool) -> tuple[list[str], int]:
    """With too many infosets, list only round 1 by default (IDs without a /). Returns (the ones to list, how many were left out)."""
    keys = list(keys)
    if everything or len(keys) <= 40:
        return keys, 0
    first = [k for k in keys if "/" not in k]
    return first, len(keys) - len(first)


def _mix(game, acts, probs) -> str:
    """The strategy at one infoset as a short text. With two actions only the active one is shown; with more, all of them."""
    if len(acts) == 2:
        return f"{game.action_names[acts[-1]]} {probs[acts[-1]]:.1%}"
    return ", ".join(f"{game.action_names[a]} {probs[a]:.0%}" for a in acts)


def _width(text: str) -> int:
    """How many terminal cells the text takes: CJK characters count as two."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _grid(say, cells, names: bool = False) -> None:
    """Print the 13×13 starting-hand table. cells are frequencies from 0 to 1; with names=True print each cell's hand class instead."""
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
    """Push/fold: two 13×13 tables, then a comparison with the published answer."""
    say()
    say("Each cell is how often (%) this hand class takes the action; · means never. "
        "Pairs on the diagonal, suited top right, offsuit bottom left.")
    for suffix, action, who in (("", "p", "Small blind all-in"), ("p", "c", "Big blind call (facing an all-in)")):
        say()
        say(f"  {who}: {share(learned, suffix, action):.1%} of all starting hands")
        _grid(say, grid(learned, suffix, action))
    stack = int(game.stack) if game.stack == int(game.stack) else None
    if stack in PUBLIC_SHARE:
        push, call = PUBLIC_SHARE[stack]
        say()
        say(f"Published answer ({stack} bb): small blind all-in {push}%, big blind call {call}%. "
            "Programs differ from each other by about 0.5%.")
    if stack in PUBLIC_RANGE:
        for (suffix, action, who), text in zip((("", "p", "Small blind all-in"), ("p", "c", "Big blind call")), PUBLIC_RANGE[stack]):
            ref = parse_range(text)
            mine = {key.split(":")[0]: probs[action] for key, probs in learned.items() if key.split(":")[1] == suffix}
            wrong = sorted((n for n, v in mine.items() if (v > 0.5) != (n in ref)), key=lambda n: game.sort_key(n + ":"))
            detail = ", ".join(f"{n} (learned {mine[n]:.0%}, answer {'yes' if n in ref else 'no'})" for n in wrong)
            say(f"  {who}: {169 - len(wrong)} of the 169 classes match the answer" + (f"; mismatches: {detail}" if wrong else "."))
        push, call = (parse_range(text) for text in PUBLIC_RANGE[stack])
        public = {}
        for key in learned:
            name, suffix = key.split(":")
            yes = 1.0 if name in (call if suffix else push) else 0.0
            public[key] = {"f": 1 - yes, "c" if suffix else "p": yes}
        say(f"  The published answer on the same yardstick: exploitability {exploitability(game, public):.4f} "
            f"(the learned strategy: {exploitability(game, learned):.4f}).")
        say("  Both are almost impossible to exploit. The mismatches are all borderline hands: "
            "all-in and fold are about equally good, so either choice is fine.")


def list_infosets(game, say, everything: bool = False) -> None:
    sets = infosets(game)
    order = getattr(game, "sort_key", lambda key: key)
    by_player = [sum(1 for p, _ in sets.values() if p == i) for i in (0, 1)]
    say(f"{game.title} has {len(sets)} infosets (first player {by_player[0]}, second player {by_player[1]}).")
    say("Infoset (decision point) = everything a player can see on their turn: their own cards + the public actions so far.")
    say()
    if game.name == "pushfold" and not everything:
        say("Each of the 169 starting-hand classes has two infosets: as the small blind (ID like AKs:) all-in or fold; "
            "as the big blind facing an all-in (AKs:p) call or fold.")
        say("Starting hands laid out 13×13: pairs on the diagonal, suited (s) top right, offsuit (o) bottom left. "
            "Add --all to list them one by one.")
        say()
        _grid(say, [[1.0] * 13 for _ in range(13)], names=True)
        return
    keys, hidden = _pick(sorted(sets, key=lambda k: (sets[k][0], order(k))), everything)
    wide = max(36, max(_width(game.describe(k)) for k in keys) + 2)
    say(f"  {_pad('ID', 10)}{_pad('Who, cards, what happened so far', wide)}Available actions")
    for key in keys:
        _, acts = sets[key]
        names = " / ".join(game.action_names[a] for a in acts)
        say(f"  {_pad(key, 10)}{_pad(game.describe(key), wide)}{names}")
    if hidden:
        say(f"  ... only the {len(keys)} from round 1 are listed here; round 2 has {hidden} more. Add --all to list them all.")


def measure(game, detail: str | None, say, everything: bool = False) -> None:
    """Measure the exploitability of each example strategy; when detail names one, also print the best response to it."""
    examples = game.examples()
    order = getattr(game, "sort_key", lambda key: key)
    say("Exploitability = how much an opponent wins from you per hand on average, "
        "once they have seen your whole strategy table and play the best response to it.")
    say("Smaller is better; 0 means nobody can gain anything.")
    say()
    say(f"  {_pad('Strategy', 54)}{_pad('Opponent 1st wins', 19)}{_pad('Opponent 2nd wins', 19)}Exploitability (average of the two)")
    for name, (label, strategy) in examples.items():
        b0, _ = best_response(game, strategy, 0)
        b1, _ = best_response(game, strategy, 1)
        say(f"  {_pad(f'{name}  {label}', 54)}{_pad(f'{b0:+.3f}', 19)}{_pad(f'{b1:+.3f}', 19)}{(b0 + b1) / 2:.3f}")
    if detail is None:
        say()
        say(f"To see exactly how the opponent exploits one of them: --measure plus a name, e.g. --measure {list(examples)[-1]}")
        return
    label, strategy = examples[detail]
    say()
    say(f'Best response to "{label}":')
    for seat in (0, 1):
        won, plan = best_response(game, strategy, seat)
        say(f"  Opponent as the {'first' if seat == 0 else 'second'} player wins {won:+.3f} per hand on average")
        if game.name == "pushfold" and not everything:
            say(f"    Hands they {'push as the small blind' if seat == 0 else 'call with as the big blind'} (100 = yes, · = no):")
            _grid(say, grid(plan, "" if seat == 0 else "p", "p" if seat == 0 else "c"))
            continue
        seen = reach(game, {**strategy, **plan})  # whether each infoset comes up when they play this way
        keys, hidden = _pick(sorted(plan, key=order), everything)
        wide = max(34, max(_width(game.describe(k)) for k in keys) + 2)
        for key in keys:
            pick = max(plan[key], key=plan[key].get)
            todo = game.action_names[pick] if seen[key] > 0 else "(never reached when playing this way)"
            say(f"    {_pad(key, 8)}{_pad(game.describe(key), wide)}→ {todo}")
        if hidden:
            say(f"    ... {hidden} more infosets in round 2 are not listed; add --all to see them all.")


def checkpoints(total: int) -> list[int]:
    """The iteration counts at which training pauses to measure: 1, 10, 100, ... and the last iteration."""
    marks, n = [], 1
    while n < total:
        marks.append(n)
        n *= 10
    return marks + [total]


def _solver(game, algo: str, seed):
    return MCCFR(game, seed) if algo == "mccfr" else CFR(game)


def train(game, iterations: int, path: Path, say, algo: str = "cfr", seed=None, flags: str = "") -> None:
    solver = _solver(game, algo, seed)
    blank = uniform(game)  # infosets the sampled version never reached count as random play
    say(f"Training {game.title} with {ALGOS[algo]}: {iterations} iterations of self-play, starting from random play.")
    if algo == "mccfr":
        say("Each iteration samples only a small part of the tree, so an iteration is cheap, "
            "more of them are needed, and the curve is a bit jittery.")
    say(f"The closer exploitability is to 0 the better; {game.value_note}.")
    say()
    say(f"  {_pad('Iterations', 12)}{_pad('Time', 10)}{_pad('Exploitability', 16)}First player per hand")
    spent = 0.0  # training time only, not the time spent measuring exploitability along the way
    history = []
    for mark in checkpoints(iterations):
        started = time.perf_counter()
        solver.run(mark - solver.iterations)
        spent += time.perf_counter() - started
        avg = {**blank, **solver.average()}
        history.append([mark, exploitability(game, avg), expected_value(game, avg)[0], spent])
        say(f"  {mark:<12}{_pad(f'{spent:.1f}s', 10)}{history[-1][1]:<16.5f}{history[-1][2]:+.5f}")
    avg = {**blank, **solver.average()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"game": game.name, "algo": algo, "iterations": iterations,
                                "exploitability": history[-1][1], "history": history, "strategy": avg},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    say()
    if algo == "mccfr":
        say(f"Visited {solver.nodes} states in total, {solver.nodes / iterations:.1f} per iteration on average; "
            f"the whole tree has {size(game)}.")
    say(f"Training took {spent:.1f}s. The learned strategy was saved to {path}")
    say(f"Play against it: pnpm poker:{game.name} --opponent cfr{flags}    "
        f"See what it learned: pnpm poker:{game.name} --show{flags}")


def race(game, seconds: float, seed, say) -> None:
    """How far vanilla CFR and sampled CFR each get in the same amount of time."""
    blank = uniform(game)
    total = size(game)
    marks = [seconds * share for share in (0.1, 0.3, 1.0)]
    say(f"Same amount of time, which algorithm learns better? {game.title}, {seconds:g}s each.")
    say(f"This tree has {total} states and {len(blank)} infosets. "
        "Vanilla CFR walks all of it every iteration; sampled CFR walks only a small part.")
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
    say(f"  {_pad('Time', 10)}{_pad('Vanilla CFR iterations', 24)}{_pad('Exploitability', 16)}"
        f"{_pad('Sampled CFR iterations', 24)}Exploitability")
    for mark, (n0, e0), (n1, e1) in zip(marks, rows["cfr"], rows["mccfr"]):
        say(f"  {_pad(f'{mark:g}s', 10)}{n0:<24}{e0:<16.4f}{n1:<24}{e1:.4f}")
    say()
    say(f"Vanilla CFR walks {total} states per iteration, sampled CFR {per_round:.1f} on average: "
        f"{total / per_round:.0f} times cheaper.")
    e0, e1 = rows["cfr"][-1][1], rows["mccfr"][-1][1]
    if abs(e1 - e0) < 0.15 * max(e0, e1):
        say(f"In the same {seconds:g}s the two algorithms are about even (vanilla {e0:.4f}, sampled {e1:.4f}): "
            "this tree's size is right around the crossover.")
    elif e1 < e0:
        say(f"In the same {seconds:g}s sampled CFR gets lower exploitability ({e1:.4f} vs {e0:.4f}): "
            "sampling pays off on big trees.")
    else:
        say(f"In the same {seconds:g}s vanilla CFR gets lower exploitability ({e0:.4f} vs {e1:.4f}): "
            "on small trees a full walk is more accurate and costs nothing extra.")


def _bar(value: float, low: float, high: float, width: int = 30, log: bool = False) -> str:
    """Draw a number as a horizontal bar. With log=True the scale is "×10 per step"."""
    if log:
        value, low, high = (math.log10(max(v, 1e-12)) for v in (value, low, high))
    share = (value - low) / (high - low)
    return "█" * max(0, min(width, round(width * share)))


def _leduc_insight(game, learned, say) -> None:
    """Leduc round 2: once the board card is out, how aggressive it is with different hands."""
    seen = reach(game, learned)
    sets = infosets(game)
    groups = [("Hole card pairs the board", lambda c: c[0] == c[1])]
    groups += [(f"No pair, holding {r}", lambda c, r=r: c[0] != c[1] and c[0] == r) for r in "KQJ"]
    say()
    say("How aggressive it is once the board card is out (round 2). Averages weighted by how often each spot comes up:")
    say()
    say(f"  {_pad('Hand', 28)}{_pad('Bets or raises on its turn', 28)}Folds to a bet")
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
        say(f"  {_pad(label, 28)}{_pad(f'{lead / lead_w:.0%}', 28)}{fold / fold_w:.0%}")
    say("  With a pair it almost always bets or raises and never folds; without one, the lower the card the more it folds.")
    if leads["No pair, holding J"] > leads["No pair, holding Q"]:
        say("  Note that without a pair it bets more with J than with Q: the lowest card cannot win a showdown, "
            "so bluffing is its only way; the middle Q is kept for showdown. Same as in Kuhn.")


def show(game, saved: dict, say, everything: bool = False) -> None:
    """Explain the learned strategy: line-by-line textbook comparison, bluff-frequency experiment, training curve."""
    learned = saved["strategy"]
    order = getattr(game, "sort_key", lambda key: key)
    sets = infosets(game)
    ref = game.closest_answer(learned) if hasattr(game, "closest_answer") else None

    algo = ALGOS[saved.get("algo", "cfr")]
    say(f"Strategy learned by {algo} in {saved['iterations']} iterations (exploitability {saved['exploitability']:.4f})")
    if game.name == "pushfold":
        _pushfold_show(game, learned, say)
        _curve(saved, say)
        return
    say("For infosets with two actions only the active one (bet or call) is shown, the rest being check or fold; "
        "with three actions all are shown.")
    say()
    keys, hidden = _pick(sorted(sets, key=lambda k: (sets[k][0], order(k))), everything)
    wide = max(34, max(_width(game.describe(k)) for k in keys) + 2)
    head = f"  {_pad('Infoset', 10)}{_pad('Who, cards, what happened so far', wide)}{_pad('Learned', 31)}"
    say(head + ("Textbook solution" if ref else ""))
    for key in keys:
        acts = sets[key][1]
        line = f"  {_pad(key, 10)}{_pad(game.describe(key), wide)}{_pad(_mix(game, acts, learned[key]), 31)}"
        if ref:
            line += _mix(game, acts, ref[key])
        say(line)
    if hidden:
        say(f"  ... only the {len(keys)} from round 1 are listed here; round 2 has {hidden} more. Add --all to list them all.")
    if ref:
        worst = max(abs(learned[k][a] - ref[k][a]) for k in sets for a in learned[k])
        say(f"  Largest gap from the textbook: {worst:.1%}. The first player has a family of optimal strategies; "
            "the one shown bluffs as often as the learned one.")

    if game.name == "kuhn":
        say()
        say("Why does the second player bluff 1/3 of the time with J? Change that frequency and see how exploitable it gets:")
        say()
        say(f"  {_pad('Bluff rate with J', 20)}{_pad('Exploitability', 16)}{_pad('Opponent holding Q, facing a bet', 34)}")
        for freq in (0, 0.2, 1 / 3, 0.5, 0.75, 1):
            trial = game.answer()
            trial["J:x"] = {"x": 1 - freq, "b": freq}
            cost = (best_response(game, trial, 0)[0] + best_response(game, trial, 1)[0]) / 2
            plan = best_response(game, trial, 0)[1]["Q:xb"]
            if abs(freq - 1 / 3) < 1e-9:
                reply = "call or fold, no difference"
            else:
                reply = "always calls" if plan["c"] else "always folds"
            say(f"  {_pad(f'{freq:.0%}', 20)}{_pad(f'{cost:.4f}', 16)}{_pad(reply, 34)}{_bar(cost, 0, 0.12)}")
        say("  Bluff too little and the opponent folds safely, so your K never gets called; "
            "bluff too much and the opponent always calls to catch you.")
        say("  At exactly 1/3 the opponent's Q does equally well calling or folding, so no choice gains anything.")

    if game.name == "leduc" and game.cards == "JQK":
        _leduc_insight(game, learned, say)

    _curve(saved, say)


def _curve(saved: dict, say) -> None:
    if saved.get("history"):
        say()
        say('Training progress (bars drawn on a "×10 per step" scale; shorter is better):')
        say()
        say(f"  {_pad('Iterations', 12)}{_pad('Exploitability', 16)}")
        for mark, cost, *_ in saved["history"]:
            say(f"  {mark:<12}{cost:<16.5f}{_bar(cost, 1e-4, 10.0, log=True)}")


def play(game, opponent, label: str, rng: random.Random, input_fn, say) -> None:
    say(f"{game.title}: You vs {label}")
    say(RULES[game.name])
    if getattr(game, "cards", "JQK") != "JQK":
        say(f"       This table uses different cards: two each of {' '.join(game.cards)}, same rules.")
    say("Type the letter in front of an action; q quits.")
    total = 0.0
    hands = 0
    try:
        while True:
            me = hands % 2  # take turns being the first player
            s = deal(game, rng)
            say()
            say(f"── Hand {hands + 1} ── You are the {'first' if me == 0 else 'second'} player, your hand: {game.hand(s, me)}")
            while not game.is_over(s):
                if game.player(s) == CHANCE:  # a deal in the middle of a hand, e.g. the Leduc board card
                    s = game.next(s, sample(game.chance(s), rng))
                    say(f"  {game.public(s)}")
                    continue
                acts = game.actions(s)
                if game.player(s) == me:
                    menu = "  ".join(f"[{a}] {game.action_names[a]}" for a in acts)
                    if hasattr(game, "paid"):
                        menu = f"Pot {sum(game.paid(s))}  {menu}"
                    while True:
                        raw = input_fn(f"  {menu} > ").strip().lower()
                        if raw in ("q", "quit", "exit"):
                            raise EOFError
                        if raw in acts:
                            break
                        say(f"  Please type {' / '.join(acts)} (or q to quit)")
                    a = raw
                else:
                    a = sample(list(opponent[game.infoset(s)].items()), rng)
                    say(f"  Opponent: {game.action_names[a]}")
                s = game.next(s, a)
            won = game.payoff(s)[me]
            total += won
            hands += 1
            result = f"You win {won:g}" if won > 0 else f"You lose {-won:g}"
            say(f"  The opponent's hand was {game.hand(s, 1 - me)}. {result}. Total {total:+g}")
    except (EOFError, KeyboardInterrupt):
        pass
    say()
    if hands:
        say(f"Played {hands} hand{'s' if hands != 1 else ''}, total {total:+g}, {total / hands:+.2f} per hand on average.")
    say("Goodbye.")


def _default_dir() -> Path:
    root = Path(__file__).resolve().parents[3]  # repo root
    return (root if (root / "pyproject.toml").exists() else Path.cwd()) / "data" / "strategies"


def main(argv=None, input_fn=input, out=None) -> None:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="toy", description="Toy games: list the infosets, or play against a fixed strategy")
    parser.add_argument("game", nargs="?", default="kuhn", choices=sorted(GAMES))
    parser.add_argument("--list", action="store_true", help="list every infoset of this game")
    parser.add_argument("--opponent", choices=("random", "answer", "cfr"), default="random",
                        help="opponent: random plays at random (default), answer is the textbook solution, cfr is the trained strategy")
    parser.add_argument("--show", action="store_true", help="show what the trained strategy learned")
    parser.add_argument("--train", nargs="?", const=0, type=int, metavar="N",
                        help="train and save the strategy (default: Kuhn 100,000 iterations; "
                             "Leduc 10,000 with vanilla CFR, 500,000 with sampled CFR)")
    parser.add_argument("--algo", choices=sorted(ALGOS), default="cfr",
                        help="which algorithm: cfr walks the whole tree every iteration (default), mccfr samples a small part; "
                             "deep is the neural network version, here only for --show and --opponent cfr, "
                             "train it with pnpm poker:deep")
    parser.add_argument("--deck", type=int, choices=sorted(DECKS), default=3, metavar="RANKS",
                        help="Leduc only: how many ranks the deck has (3 / 6 / 13, two cards of each). More ranks, bigger tree")
    parser.add_argument("--stack", type=float, default=10, metavar="BB",
                        help="pushfold only: big blinds per player (default 10)")
    parser.add_argument("--race", nargs="?", const=10.0, type=float, metavar="SECONDS",
                        help="run both algorithms for this many seconds each (default 10) and compare whose exploitability is lower")
    parser.add_argument("--all", action="store_true", help="list everything even when there are many infosets (default: round 1 only)")
    parser.add_argument("--strategy-file", help="where the trained strategy is stored (default data/strategies/<game>-<algo>.json)")
    parser.add_argument("--measure", nargs="?", const="", metavar="NAME",
                        help="measure the exploitability of a few example strategies; with a name, also show the best response to it")
    parser.add_argument("--seed", type=int, help="fix the random seed")
    args = parser.parse_args(argv)

    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    if args.deck != 3 and args.game != "leduc":
        parser.error("--deck only applies to Leduc")
    if args.stack != 10 and args.game != "pushfold":
        parser.error("--stack only applies to pushfold")
    if args.stack <= 1:
        parser.error("--stack must be more than 1 big blind")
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
        parser.error(f"{ALGOS[args.algo]} is not trained here, use: {TRAINED_ELSEWHERE[args.algo]} {game.name} --train")
    if args.measure is not None:
        if args.measure and args.measure not in game.examples():
            parser.error(f"no strategy named {args.measure}, choose from: {' / '.join(game.examples())}")
        measure(game, args.measure or None, say, args.all)
        return
    if args.race is not None:
        if args.race <= 0:
            parser.error("--race needs more than 0 seconds")
        race(game, args.race, args.seed, say)
        return
    tag = game.name + (str(args.deck) if args.deck != 3 else "") + (f"{args.stack:g}" if args.game == "pushfold" else "")
    path = Path(args.strategy_file) if args.strategy_file else _default_dir() / f"{tag}-{args.algo}.json"
    if args.train is not None:
        if args.train < 0:
            parser.error("the number of training iterations must be at least 1")
        default = game.default_iterations_mccfr if args.algo == "mccfr" else game.default_iterations
        train(game, args.train or default, path, say, args.algo, args.seed, flags)
        return
    saved = None
    if args.show or args.opponent == "cfr":
        if not path.exists():
            parser.error(f"no trained strategy yet ({path}). Run first: pnpm poker:{game.name} --train{flags}")
        saved = json.loads(path.read_text(encoding="utf-8"))
    if args.show:
        show(game, saved, say, args.all)
        return
    if args.opponent == "cfr":
        opponent = saved["strategy"]
        label = (f"the strategy learned by {ALGOS[saved.get('algo', 'cfr')]} in {saved['iterations']} iterations"
                 f" (exploitability {saved['exploitability']:.4f})")
    elif args.opponent == "answer":
        if not hasattr(game, "answer"):
            parser.error(f"{game.title} has no textbook solution. Train first, then use --opponent cfr")
        opponent, label = game.answer(), "the textbook solution (in theory nobody beats it in the long run)"
    else:
        opponent, label = uniform(game), "a random opponent (every action equally likely)"
    play(game, opponent, label, random.Random(args.seed), input_fn, say)


if __name__ == "__main__":
    main()
