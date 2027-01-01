"""Subgame solving on Leduc (holdem/search/subgame.py)."""

import io

import pytest

from holdem.search.subgame import (CHOOSE, Gadget, Subgame, board_and_bets, conceded, hole_card, main, measure, resolve,
                                   resolve_safe, roots, second_round, weigh)
from holdem.toy.base import infosets
from holdem.toy.cfr import CFR
from holdem.toy.exploit import exploitability
from holdem.toy.leduc import Leduc


@pytest.fixture(scope="module")
def game():
    return Leduc()


@pytest.fixture(scope="module")
def rough(game):
    """A blueprint that is far from finished: 30 iterations of CFR."""
    solver = CFR(game)
    solver.run(30)
    return solver.average()


def test_leduc_has_fifteen_round_two_subgames(game):
    """3 board cards × 5 ways round 1 can end without a fold; a strategy that never folds reaches them with probability 1."""
    caller = game.examples()["caller"][1]
    found = roots(game, caller, second_round, board_and_bets)
    assert len(found) == 15
    assert sum(p for begins in found.values() for _, p in weigh(begins)) == pytest.approx(1.0)
    for (board, history), begins in found.items():
        assert history.endswith("/") and all(s[1] == board and s[2] == history for s, _ in begins)
        assert all(deal > 0 and first in (0, 1) and second in (0, 1) for _, (deal, first, second) in begins)   # it never mixes


def test_a_subgame_is_the_real_game_below_its_top(game, rough):
    begins = next(iter(roots(game, rough, second_round, board_and_bets).values()))
    sub = Subgame(game, weigh(begins))
    top = sub.root()
    assert sub.player(top) == -1 and not sub.is_over(top)
    deals = sub.chance(top)
    assert sum(p for _, p in deals) == pytest.approx(1.0)
    s = sub.next(top, deals[0][0])
    assert s == deals[0][0] and sub.infoset(s) == game.infoset(s) and sub.actions(s) == game.actions(s)


def test_the_solution_is_better_inside_every_subgame(game, rough):
    """Measured on the subgame alone (ranges fixed), solving it again must beat what the blueprint does there."""
    for begins in roots(game, rough, second_round, board_and_bets).values():
        sub = Subgame(game, weigh(begins))
        solver = CFR(sub)
        solver.run(300)
        assert exploitability(sub, {**rough, **solver.average()}) < exploitability(sub, rough)


def test_resolving_only_touches_round_two(game, rough):
    solved = resolve(game, rough, second_round, board_and_bets, iterations=50)
    assert solved.keys() == rough.keys()
    for key in rough:
        if "/" not in key:
            assert solved[key] == rough[key]
    assert any(solved[key] != rough[key] for key in rough if "/" in key)
    for probs in solved.values():
        assert sum(probs.values()) == pytest.approx(1.0)


def test_a_rough_blueprint_gets_better_on_the_whole_game(game, rough):
    solved = resolve(game, rough, second_round, board_and_bets, iterations=300)
    assert exploitability(game, solved) < 0.6 * exploitability(game, rough)


def test_a_subgame_nobody_reaches_keeps_the_blueprint(game):
    """Against a strategy that always folds to a bet, 'bet, call' never happens: that part has no ranges and is left alone."""
    sets = {key: acts for key, (_, acts) in infosets(game).items()}
    folder = {key: {a: 1.0 if a == ("f" if "f" in acts else acts[0]) else 0.0 for a in acts} for key, acts in sets.items()}
    solved = resolve(game, folder, second_round, board_and_bets, iterations=20)
    assert all(solved[key] == folder[key] for key in folder if key.split(":")[1].startswith("bc/"))


@pytest.fixture(scope="module")
def good(game):
    """A blueprint that is close to finished: 1,000 iterations of CFR (exploitability 0.04)."""
    solver = CFR(game)
    solver.run(1000)
    return solver.average()


def test_weights_can_leave_one_players_actions_out(game, rough):
    begins = next(iter(roots(game, rough, second_round, board_and_bets).values()))
    for (s, (deal, first, second)), (_, both), (_, no0), (_, no1) in zip(begins, weigh(begins), weigh(begins, 0), weigh(begins, 1)):
        assert both == pytest.approx(deal * first * second)
        assert no0 == pytest.approx(deal * second) and no1 == pytest.approx(deal * first)


def test_the_gadget_adds_one_decision_for_the_opponent(game, rough):
    begins = next(iter(roots(game, rough, second_round, board_and_bets).values()))
    weights = weigh(begins, without=1)
    values = conceded(game, rough, weights, 1, hole_card)
    assert set(values) == {0, 1, 2}                       # one number per card the opponent can hold
    gadget = Gadget(game, weights, 1, values, hole_card)
    real = gadget.chance(gadget.root())[0][0]
    choose = gadget.next(gadget.root(), real)
    assert gadget.player(choose) == 1 and gadget.actions(choose) == ("play", "take")
    assert gadget.infoset(choose) == f"{CHOOSE} {real[0][1]}"      # they see their own card, not mine
    assert gadget.next(choose, "play") == real
    taken = gadget.next(choose, "take")
    assert gadget.is_over(taken) and gadget.payoff(taken) == (-values[real[0][1]], values[real[0][1]])


def test_taking_pays_what_the_best_reply_to_the_blueprint_pays(game, good):
    """Weighted over the opponent's cards, the conceded amounts add up to their best-response value in the subgame."""
    from holdem.toy.exploit import best_response
    for begins in roots(game, good, second_round, board_and_bets).values():
        weights = weigh(begins, without=1)
        values = conceded(game, good, weights, 1, hole_card)
        total = sum(w for _, w in weights)
        mixed = sum(w * values[hole_card(s, 1)] for s, w in weights) / total
        assert mixed == pytest.approx(best_response(Subgame(game, weights), good, 1)[0])


def test_safe_solving_only_touches_round_two_and_adds_no_keys(game, rough):
    solved = resolve_safe(game, rough, second_round, board_and_bets, hole_card, iterations=50)
    assert solved.keys() == rough.keys()
    assert all(solved[key] == rough[key] for key in rough if "/" not in key)
    assert any(solved[key] != rough[key] for key in rough if "/" in key)


def test_on_a_good_blueprint_unsafe_hurts_and_safe_does_not(game, good):
    before = exploitability(game, good)
    unsafe = exploitability(game, resolve(game, good, second_round, board_and_bets, iterations=2000))
    safe = exploitability(game, resolve_safe(game, good, second_round, board_and_bets, hole_card, iterations=2000))
    assert unsafe > 2 * before
    assert safe < before


def test_command_line_and_table(game):
    lines = []
    rows = measure(game, lengths=(10,), iterations=20, say=lines.append)
    assert rows[0]["subgames"] == 15 and rows[0]["before"] > 0 and rows[0]["after"] > 0 and rows[0]["safe"] > 0
    assert any("10 iterations" in line for line in lines)
    with pytest.raises(SystemExit):
        main(["--deck", "4"], io.StringIO())
