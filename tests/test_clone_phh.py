"""Hand histories in PHH format: replayed on our engine, checked against the file's final stacks."""

import io

import pytest

from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, IllegalAction
from holdem.clone.phh import Unsupported, files, load, main, read, replay

HAND = """variant = 'NT'
ante_trimming_status = true
antes = [0, 0, 0, 0, 0, 0]
blinds_or_straddles = [50, 100, 0, 0, 0, 0]
min_bet = 100
starting_stacks = [10000, 10000, 10000, 10000, 10000, 10000]
actions = ['d dh p1 TcQc', 'd dh p2 8s4c', 'd dh p3 9c3d', 'd dh p4 Ah4h', 'd dh p5 Th5s', 'd dh p6 6c7s', 'p3 f', 'p4 cbr 210', 'p5 f', 'p6 f', 'p1 cc', 'p2 f', 'd db 7d5h9d', 'p1 cc', 'p4 cc', 'd db 7c', 'p1 cc', 'p4 cc', 'd db Qh', 'p1 cbr 230', 'p4 f']
hand = 0
players = ['MrBlue', 'MrBlonde', 'MrWhite', 'MrPink', 'MrBrown', 'Pluribus']
finishing_stacks = [10310, 9900, 10000, 9790, 10000, 10000]
"""
SHOWDOWN = """variant = 'NT'
antes = [0, 0, 0]
blinds_or_straddles = [1, 2, 0]
starting_stacks = [200, 200, 200]
actions = ['d dh p1 2c3c', 'd dh p2 AsAd', 'd dh p3 KsKd', 'p3 cbr 200', 'p1 f', 'p2 cc', 'd db 7h8h2d', 'd db 9s', 'd db Jc', 'p2 sm AsAd', 'p3 sm KsKd']
finishing_stacks = [199, 401, 0]
"""


def write(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_replay_gives_each_player_their_own_view(tmp_path):
    game, steps = replay(read(write(tmp_path, "0.phh", HAND)))
    assert game.stacks == [10310, 9900, 10000, 9790, 10000, 10000] and not game.result.showdown
    assert [v.seat for v, _ in steps] == [2, 3, 4, 5, 0, 1, 0, 3, 0, 3, 0, 3]
    assert [a for _, a in steps] == [FOLD, RAISE(210), FOLD, FOLD, CALL, FOLD, CHECK, CHECK, CHECK, CHECK, RAISE(230), FOLD]
    view = steps[1][0]                                   # MrPink opening: sees only his own cards, button is the last seat
    assert view.hole == tuple(cards("Ah 4h")) and view.board == () and view.button == 5
    assert (view.sb, view.bb, view.pot, view.legal.call) == (50, 100, 150, 100) and view.names[3] == "MrPink"
    assert steps[-2][0].board == tuple(cards("7d 5h 9d 7c Qh")) and steps[-2][0].hole == tuple(cards("Tc Qc"))


def test_showdown_side_and_all_in(tmp_path):
    game, steps = replay(read(write(tmp_path, "1.phh", SHOWDOWN)))
    assert game.result.showdown and game.stacks == [199, 401, 0] and len(steps) == 3


def test_hands_that_do_not_fit_are_refused(tmp_path):
    wrong = read(write(tmp_path, "a.phh", HAND.replace("[10310, 9900", "[10300, 9910")))
    with pytest.raises(IllegalAction, match="final stacks differ"):
        replay(wrong)
    with pytest.raises(IllegalAction, match="out of turn"):
        replay(read(write(tmp_path, "b.phh", HAND.replace("'p3 f', 'p4 cbr 210'", "'p4 cbr 210', 'p3 f'"))))
    with pytest.raises(IllegalAction):                   # folding when a check is free is not a move our engine has
        replay(read(write(tmp_path, "c.phh", HAND.replace("'p1 cc', 'p4 cc', 'd db 7c'", "'p1 f', 'd db 7c'"))))
    for change in (("variant = 'NT'", "variant = 'FT'"), ("antes = [0, 0, 0, 0, 0, 0]", "antes = [10, 10, 10, 10, 10, 10]"),
                   ("[50, 100, 0, 0, 0, 0]", "[50, 100, 200, 0, 0, 0]")):
        with pytest.raises(Unsupported):
            replay(read(write(tmp_path, "d.phh", HAND.replace(*change))))


def test_load_a_folder_and_report(tmp_path):
    write(tmp_path, "30/1.phh", HAND)
    write(tmp_path, "30/10.phh", SHOWDOWN)
    write(tmp_path, "30/2.phh", HAND.replace("[10310, 9900", "[10300, 9910"))
    assert [p.name for p in files(tmp_path)] == ["1.phh", "2.phh", "10.phh"]
    good, skipped = load(tmp_path)
    assert len(good) == 2 and skipped == {"final stacks differ": 1}
    out = io.StringIO()
    main([str(tmp_path)], out)
    assert "2 hands replayed" in out.getvalue() and "15 decisions" in out.getvalue() and "left out 1" in out.getvalue()
