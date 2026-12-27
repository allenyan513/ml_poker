"""Ring arena: every deal is played once per seat with the players moving round, chips add up to zero, results are reproducible."""

import io
import random

import pytest

from holdem import ring
from holdem.arena import make_bot
from holdem.cards import cards


def test_one_hand_at_a_full_table_moves_chips_but_makes_none():
    bots = [make_bot("c", i) for i in range(6)]
    holes = [cards(h) for h in ("As Ad", "7c 2d", "Kh Qh", "9s 9c", "5d 4d", "Jc 3s")]
    deltas = ring.play(bots, holes, cards("Ah 8s 3c 9d Kd"))
    assert len(deltas) == 6 and sum(deltas) == 0 and max(deltas) > 0


def test_a_duplicate_deal_gives_every_player_every_seat_once(monkeypatch):
    seen = []

    def spy(bots, holes, board, button=0):
        seen.append(([bot.name for bot in bots], [tuple(h) for h in holes], tuple(board)))
        return tuple(10 * (i + 1) if i else -10 * sum(range(2, len(bots) + 1)) for i in range(len(bots)))   # seat 0 pays the others

    monkeypatch.setattr(ring, "play", spy)

    class Named:
        def __init__(self, name):
            self.name = name

    bots = [Named(n) for n in "abcd"]
    won = ring.deal(bots, random.Random(1))
    assert len(seen) == 4 and len({(tuple(map(tuple, h)), b) for _, h, b in seen}) == 1      # the same cards every pass
    for i, name in enumerate("abcd"):
        assert sorted(order.index(name) for order, _, _ in seen) == [0, 1, 2, 3]             # each seat exactly once
    assert won == pytest.approx([0, 0, 0, 0])            # so a result that only depends on the seat cancels out


def test_session_is_reproducible_and_zero_sum():
    a = ring.session(("t", "l", "c", "random"), seats=3, deals=60, seed=3, workers=1)
    assert a == ring.session(("t", "l", "c", "random"), seats=3, deals=60, seed=3, workers=1)
    assert a != ring.session(("t", "l", "c", "random"), seats=3, deals=60, seed=4, workers=1)
    assert a == ring.session(("t", "l", "c", "random"), seats=3, deals=60, seed=3, workers=2)
    assert set(a) == {"t", "l", "c", "random"} and sum(r["deals"] for r in a.values()) == 3 * 60
    assert sum(r["mean"] * r["deals"] for r in a.values()) == pytest.approx(0, abs=1e-9)     # what one wins, another loses


def test_a_fixed_table_counts_a_repeated_player_once_per_deal():
    r = ring.session(table=ring.parse_table("random,c*3"), deals=40, seed=2, workers=1)
    assert set(r) == {"random", "c"} and r["random"]["deals"] == r["c"]["deals"] == 40
    assert r["random"]["mean"] + 3 * r["c"]["mean"] == pytest.approx(0, abs=1e-9)
    assert ring.parse_table("clone:maniac, clone:pro*5") == ["clone:maniac"] + ["clone:pro"] * 5
    with pytest.raises(ValueError):
        ring.parse_table("c*x")
    with pytest.raises(ValueError):
        ring.session(("t", "l"), seats=3, deals=10, workers=1)


def test_the_clone_characters_can_share_a_table():
    r = ring.session(("clone:pro", "clone:maniac", "clone:station", "t"), seats=4, deals=6, seed=1, workers=1)
    assert len(r) == 4 and all(x["deals"] == 6 for x in r.values())


def test_command_line_prints_a_ranking_and_refuses_heads_up_only_players():
    out = io.StringIO()
    ring.main(["--pool", "t,l,c,random", "--seats", "4", "--deals", "20", "--workers", "1"], out)
    text = out.getvalue()
    assert "Random tables" in text and text.count("±") == 4
    with pytest.raises(SystemExit):
        ring.main(["--table", "bp,c*5", "--deals", "5", "--workers", "1"], io.StringIO())
