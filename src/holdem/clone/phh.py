"""Reading real hand histories: PHH files replayed on our own engine.

PHH (poker hand history) is a small TOML format used by the public hand-history dataset of the University of Toronto
(github.com/uoftcprg/phh-dataset). One hand looks like this:

    blinds_or_straddles = [50, 100, 0, 0, 0, 0]
    starting_stacks = [10000, 10000, 10000, 10000, 10000, 10000]
    actions = ['d dh p1 TcQc', ..., 'p3 f', 'p4 cbr 210', 'p1 cc', 'd db 7d5h9d', ...]
    players = ['MrBlue', 'MrBlonde', 'MrWhite', 'MrPink', 'MrBrown', 'Pluribus']
    finishing_stacks = [10310, 9900, 10000, 9790, 10000, 10000]

    d dh pN cards   deal hole cards        f     fold
    d db cards      deal board cards       cc    check or call
    pN sm [cards]   show or muck           cbr X bet or raise TO X (total on this street, the same meaning as our RAISE)

replay() feeds one hand to holdem.game.Game action by action and returns, for every decision, the View that
player had and the Action they took. So a network trained on these pairs sees exactly what a bot sees at our table.
The engine's final stacks must equal the file's finishing_stacks; that is the check that we read the hand right.

Only what the Pluribus hands need is supported: no-limit hold'em, no antes, three or more players. Stdlib only.

    uv run python -m holdem.phh            # replay every hand under data/phh and report
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from ..cards import card
from ..game import CALL, CHECK, FOLD, RAISE, Action, Game, IllegalAction, View


class Unsupported(ValueError):
    """This hand uses something we do not replay (another variant, antes, heads-up blinds...)."""


def default_dir() -> Path:
    """Where `git clone https://github.com/uoftcprg/phh-dataset` is expected: data/phh/phh-dataset (data/ is gitignored)."""
    return Path(__file__).parents[3] / "data" / "phh" / "phh-dataset" / "data"


def read(path: Path | str) -> dict:
    with open(path, "rb") as file:
        hand = tomllib.load(file)
    hand["path"] = str(path)
    return hand


def files(folder: Path | str) -> list[Path]:
    """All .phh files under folder, in a fixed order (session folder, then hand number)."""
    def order(p: Path):
        return (p.parent.name, int(p.stem) if p.stem.isdigit() else 0, p.name)
    return sorted(Path(folder).rglob("*.phh"), key=order)


def _cards(text: str) -> list[int]:
    return [card(text[i:i + 2]) for i in range(0, len(text), 2)]


def replay(hand: dict) -> tuple[Game, list[tuple[View, Action]]]:
    """Play one PHH hand on our engine. Returns the finished game and one (view, action) per decision, in order.

    Seat i at our table is player p(i+1) of the file. Raises Unsupported or IllegalAction if the hand does not fit.
    """
    if hand.get("variant") != "NT":
        raise Unsupported(f"variant {hand.get('variant')}")
    if any(hand.get("antes", ())):
        raise Unsupported("antes")
    blinds = hand["blinds_or_straddles"]
    n = len(hand["starting_stacks"])
    posted = [i for i, b in enumerate(blinds) if b]
    if n < 3 or len(posted) != 2 or posted[1] != (posted[0] + 1) % n or blinds[posted[0]] >= blinds[posted[1]]:
        raise Unsupported(f"blinds {blinds}")
    names = hand.get("players") or [f"p{i + 1}" for i in range(n)]
    game = Game(names, sb=blinds[posted[0]], bb=blinds[posted[1]], button=(posted[0] - 1) % n)
    game.stacks = list(hand["starting_stacks"])

    holes, board, moves = {}, [], []
    for text in hand["actions"]:
        who, verb, *rest = text.split()
        if who == "d":
            if verb == "dh":
                holes[int(rest[0][1:]) - 1] = _cards(rest[1])
            else:
                board += _cards(rest[0])
        elif verb != "sm":
            moves.append((int(who[1:]) - 1, verb, int(rest[0]) if rest else 0))

    game.start_hand(holes=holes, board=board)   # cards the hand never reached are filled at random and never seen
    steps = []
    for seat, verb, amount in moves:
        if game.hand_over or game.to_act != seat:
            raise IllegalAction(f"p{seat + 1} acts out of turn")
        view = game.view(seat)
        if verb == "f":
            action = FOLD
        elif verb == "cc":
            action = CHECK if view.legal.check else CALL
        elif verb == "cbr":
            action = RAISE(amount)
        else:
            raise Unsupported(f"action {verb}")
        game.apply(action)
        steps.append((view, action))
    if not game.hand_over:
        raise IllegalAction("the file ends before the hand does")
    if game.result.showdown and len(board) < 5:
        raise IllegalAction("showdown without a full board")
    final = hand.get("finishing_stacks")
    if final is not None and list(final) != game.stacks:
        raise IllegalAction(f"final stacks differ: file {final}, engine {game.stacks}")
    return game, steps


def load(folder: Path | str | None = None) -> tuple[list[tuple[dict, Game, list]], dict]:
    """Replay every hand under folder. Returns ([(hand, game, steps)], {reason: count of hands left out})."""
    folder = Path(folder) if folder else default_dir()
    good, skipped = [], {}
    for path in files(folder):
        hand = read(path)
        try:
            game, steps = replay(hand)
        except (Unsupported, IllegalAction) as error:
            reason = str(error).split(":")[0]
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        good.append((hand, game, steps))
    return good, skipped


def main(argv=None, out=None) -> None:
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="phh", description="Replay public PHH hand histories on our engine")
    p.add_argument("folder", nargs="?", help="folder with .phh files (default data/phh/phh-dataset/data/pluribus)")
    args = p.parse_args(argv)
    out = out or sys.stdout
    folder = Path(args.folder) if args.folder else default_dir() / "pluribus"
    if not folder.exists():
        raise SystemExit(f"No hands at {folder}. Get them first:\n"
                         f"  git clone --depth 1 https://github.com/uoftcprg/phh-dataset data/phh/phh-dataset")
    good, skipped = load(folder)
    decisions = sum(len(steps) for _, _, steps in good)
    showdowns = sum(game.result.showdown for _, game, _ in good)
    print(f"{len(good):,} hands replayed, final stacks equal to the file's; {decisions:,} decisions, "
          f"{showdowns:,} showdowns", file=out)
    for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
        print(f"  left out {count:,}: {reason}", file=out)


if __name__ == "__main__":
    main()
