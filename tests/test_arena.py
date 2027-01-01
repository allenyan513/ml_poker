"""Arena: duplicate deals, reproducible results, and the blueprint beating the random opponent on the real engine."""

import io

import pytest

from holdem.blueprint.bot import BlueprintBot
from holdem.arena import label, main, make_bot, match, play, verdict
from holdem.bots import Bot, RandomBot
from holdem.cards import cards


def test_make_bot_and_labels():
    assert isinstance(make_bot("t", 1), Bot) and isinstance(make_bot("random", 1), RandomBot)
    assert isinstance(make_bot("bp", 1), BlueprintBot)
    assert (label("c"), label("random"), label("bp"), label("bp:hp3-k10")) == ("Calling station", "Random", "Blueprint", "Blueprint (hp3-k10)")
    with pytest.raises(ValueError):
        make_bot("zzz", 1)
    with pytest.raises(FileNotFoundError):
        make_bot("bp:no-such-blueprint", 1)


def test_play_one_hand_resets_stacks():
    bots = (make_bot("c", 1), make_bot("c", 2))
    deltas = play(bots, (cards("As Ad"), cards("7c 2d")), cards("Ah 8s 3c 9d Kh"), button=0)
    assert sum(deltas) == 0 and deltas[0] > 0 and abs(deltas[0]) <= 200


def test_match_is_reproducible_and_uses_every_deal():
    a = match("t", "random", 60, seed=3, workers=1)
    b = match("t", "random", 60, seed=3, workers=1)
    assert a == b and a["deals"] == 60 and a["se"] > 0 and a["counts"] == {}
    assert match("t", "random", 60, seed=4, workers=1)["mean"] != a["mean"]
    assert match("random", "random", 520, seed=3, workers=2) == match("random", "random", 520, seed=3, workers=1)


def test_blueprint_beats_random_on_the_real_engine():
    r = match("bp", "random", 1500, seed=1, workers=1)
    assert r["mean"] > 3 * r["se"] and r["mean"] > 0.5             # wins over half a big blind per hand, and not by luck
    c = r["counts"]
    assert c["decisions"] > 3000 and c["unseen"] == 0 and c["off_tree"] < 0.1 * c["decisions"]


def test_verdict():
    assert verdict(0.5, 0.1) == "wins, very significant" and verdict(0.25, 0.1) == "wins, significant"
    assert verdict(-0.5, 0.1) == "loses, very significant" and verdict(0.1, 0.1).startswith("can't tell who wins")


def test_cli():
    out = io.StringIO()
    main(["--hero", "t", "--vs", "c,random", "--deals", "30", "--workers", "1"], out=out)
    text = out.getvalue()
    assert "Tight-aggressive vs 2 opponents" in text and "Calling station" in text and "Random" in text and "±" in text
    out = io.StringIO()
    main(["--vs", "random", "--deals", "30", "--workers", "1"], out=out)
    assert "left the blueprint" in out.getvalue()
    with pytest.raises(SystemExit):
        main(["--hero", "nobody"], out=io.StringIO())
