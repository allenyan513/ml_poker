"""Web adapter: play through JSON strings only; check chip conservation, the information boundary and error handling."""

import json
import random
import re
from pathlib import Path

import pytest

from holdem import webapi
from holdem.cards import code, pretty
from holdem.game import View
from holdem.webapi import Session

SETUPS = [["hard"], ["medium"], ["hard", "medium"], ["hard", "hard", "medium", "easy", "easy"], ["easy"], ["easy", "easy", "easy"]]
TWO = ["hard", "hard"]


def pick(legal, rng):
    """The "human" in the tests: picks at random among the legal actions the page offers, folding rarely so hands reach later streets."""
    options = [{"kind": "check"} if legal["check"] else {"kind": "call"}] * 3
    if legal["fold"]:
        options.append({"kind": "fold"})
    for preset in legal["presets"]:
        options.append({"kind": "raise", "amount": preset["to"]})
    return rng.choice(options)


def replies(session, config, rng, hands=30):
    """Play one game and yield every reply the page would receive."""
    r = json.loads(session.new_game(json.dumps(config)))
    assert r["ok"], r
    yield r
    for _ in range(5000):  # every hand must end within a finite number of steps
        if r["waiting"] == "bot":
            r = json.loads(session.step())
        elif r["waiting"] == "you":
            assert r["to_act"] == 0 and r["legal"]
            r = json.loads(session.act(json.dumps(pick(r["legal"], rng))))
        elif r["waiting"] == "next_hand":
            if r["hand_no"] >= hands:
                return
            r = json.loads(session.next_hand())
        else:
            assert r["waiting"] == "game_over" and r["game_over"]
            return
        assert r["ok"], r
        yield r
    raise AssertionError("the game did not end")


@pytest.mark.parametrize("bots", SETUPS)
def test_chips_are_conserved_and_tables_match_the_engine(bots):
    for seed in range(4):
        s = Session(seed=seed)
        # Small stacks, and odd seeds allow rebuy: chips must be conserved under both rules, and someone really goes broke under both
        config = {"bots": bots, "stack": 60, "rebuy": seed % 2 == 1}
        for r in replies(s, config, random.Random(seed)):
            # The table on every event must conserve chips: they only move between stacks and the pot; each rebuy adds one starting stack
            total = 60 * (len(bots) + 1 + sum(r["buyins"]))
            assert config["rebuy"] or not any(r["buyins"])
            for e in r["events"]:
                t = e["table"]
                assert sum(t["stacks"]) + t["pot"] == total, e
                assert min(t["stacks"]) >= 0 and min(t["bets"]) >= 0 and t["pot"] >= 0
            # The table derived from public events must equal the real state in the engine
            game, t = s.game, r["table"]
            assert t["stacks"] == game.stacks
            assert t["board"] == [code(c) for c in game.board]
            assert t["in_hand"] == game.in_hand
            if game.hand_over:
                assert t["pot"] == 0 and not any(t["bets"])
                assert sum(r["result"]["deltas"]) == 0
                assert r["result"]["delta"] == game.stacks[0] - game.start_stacks[0]
            else:
                assert t["bets"] == game.bets and t["pot"] == sum(game.total)
            if r["events"]:
                assert r["events"][-1]["table"] == t
        assert s.game.hand_over and sum(s.game.stacks) == total
        assert r["stats"]["net"] == s.game.stacks[0] - 60 * (1 + r["buyins"][0])


def strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from strings(value)


def assert_hidden(node, hidden):
    codes = {code(c) for c in hidden}
    symbols = [pretty(c) for c in hidden]
    for text in strings(node):
        assert text not in codes, f"a card that should not appear: {text}"
        assert not any(sym in text for sym in symbols), f"a card that should not appear shows up in the text: {text}"


@pytest.mark.parametrize("bots", SETUPS)
def test_json_never_shows_cards_the_human_cannot_see(bots):
    """Other players' hole cards appear only after showdown (folded ones never do); undealt board cards never appear."""
    for seed in range(4):
        s = Session(seed=seed)
        for r in replies(s, {"bots": bots}, random.Random(seed)):
            game = s.game
            undealt = set(game._runout[len(game.board):])
            others = {c for seat in range(1, game.n) for c in (game.holes[seat] or ())}
            shown = set()
            if game.hand_over and game.result.showdown:
                shown = {c for seat, (hole, _) in game.result.shown.items() if seat for c in hole}
            hidden_after = undealt | (others - shown)
            # In this reply, events before the showdown event must not reveal any opponent's hole cards; the board on each event must not run ahead either
            before = True
            for e in r["events"]:
                if e["type"] == "showdown":
                    before = False
                assert_hidden(e, (undealt | others) if before else hidden_after)
            assert_hidden({k: v for k, v in r.items() if k != "events"}, hidden_after)
            assert r["hole"] == [code(c) for c in game.holes[0]]


def test_source_does_not_reach_for_hidden_state():
    # The adapter should use only the View and public events: it must not read where the engine keeps hole cards and the deck
    source = Path(webapi.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\.holes\b|_runout|\.rng\b", source)


def test_hint_is_computed_from_the_humans_view_only(monkeypatch):
    seen = []
    real = webapi.make_hint

    def spy(view, rng, iters):
        seen.append(view)
        return real(view, rng, 200)

    monkeypatch.setattr(webapi, "make_hint", spy)
    s = Session(seed=3)
    rng = random.Random(3)
    asked = 0
    for r in replies(s, {"bots": TWO}, rng, hands=6):
        if r["waiting"] != "you":
            assert not json.loads(s.hint())["ok"]  # no hint when it is not your turn
            continue
        tip = json.loads(s.hint())
        assert tip["ok"]
        h = tip["hint"]
        assert 0 <= h["equity"] <= 1 and 0 <= h["need"] < 1 and h["advice"] and h["reason"] and h["made"]
        assert h["to_call"] == r["legal"]["call"]
        assert (h["ratio"] is None) == (h["to_call"] == 0)
        assert isinstance(seen[-1], View) and seen[-1] == s.game.view(0)
        asked += 1
    assert asked and len(seen) == asked


def test_heads_up_hint_carries_the_blueprints_mix_from_the_humans_view(monkeypatch):
    # Heads-up, the hint has one more item: the share of each action if the blueprint sat in your seat. It too may only use your seat's View
    from holdem.agent import BlueprintBot

    seen = []
    real = BlueprintBot.locate

    def spy(self, view):
        seen.append(view)
        return real(self, view)

    monkeypatch.setattr(BlueprintBot, "locate", spy)
    monkeypatch.setattr(webapi, "make_hint", lambda view, rng, iters, real=webapi.make_hint: real(view, rng, 100))
    s = Session(seed=11)
    mixes = whys = 0
    for r in replies(s, {"bots": ["easy"], "stack": 200}, random.Random(11), hands=25):
        if r["waiting"] != "you":
            continue
        before = len(seen)
        text = s.hint()
        assert not any(name in text for name in webapi.CAST.values() if name != "Blueprint AI")   # the opponent's style is still secret
        bp = json.loads(text)["hint"]["blueprint"]
        if s.bots[1].__class__ is not BlueprintBot:       # when the opponent is the blueprint itself, its own moves call locate too
            assert len(seen) == before + 1
        assert seen[-1] == s.game.view(0)
        if bp["mix"] is None:
            assert bp["why"] in ("off_tree", "unseen")
            whys += 1
            continue
        mixes += 1
        lg = r["legal"]
        shares = [m["share"] for m in bp["mix"]]
        assert shares == sorted(shares, reverse=True) and 0.97 < sum(shares) <= 1.001
        assert len({(m["kind"], m["amount"]) for m in bp["mix"]}) == len(bp["mix"])  # each action appears only once
        for m in bp["mix"]:   # every item is an action you really can take now, with a legal amount
            if m["kind"] == "raise":
                assert lg["raise_min"] <= m["amount"] <= lg["raise_max"] and str(m["amount"]) in m["label"]
            else:
                assert m["amount"] == 0 and (lg[m["kind"]] if m["kind"] != "call" else lg["call"] > 0)
    assert mixes > 20 and mixes > whys


def test_multiway_hint_has_no_blueprint_and_does_not_load_it(monkeypatch):
    monkeypatch.setattr(webapi, "make_hint", lambda view, rng, iters, real=webapi.make_hint: real(view, rng, 100))
    s = Session(seed=2)
    asked = 0
    for r in replies(s, {"bots": TWO}, random.Random(2), hands=4):
        if r["waiting"] == "you":
            assert json.loads(s.hint())["hint"]["blueprint"] == {"mix": None, "why": "table"}
            asked += 1
    assert asked and s._advisor is None   # the blueprint only trained heads-up: at a multi-player table the file is not even read


def test_bad_requests_are_refused_and_change_nothing():
    s = Session(seed=1)
    assert json.loads(s.step()) == {"ok": False, "error": "No game has been started yet"}
    for bad in ['{"bots": ["expert"]}', '{"bots": []}', '{"bots": ["easy", "easy", "easy", "easy", "easy", "easy"]}', '{"bots": "easy"}',
                '{"bots": [1]}', '{"bots": ["a"]}', '{"bots": ["p:pro"]}', '{"rebuy": 1}',
                '{"sb": 5, "bb": 2}', '{"stack": 1}', '{"stack": "200"}', "not json", "[1]"]:
        r = json.loads(s.new_game(bad))
        assert not r["ok"] and r["error"], bad
    assert s.game is None

    r = json.loads(s.new_game('{"bots": ["hard"], "seed": 5}'))
    while r["waiting"] == "bot":
        r = json.loads(s.step())
    assert r["waiting"] == "you"
    before = json.loads(s.state())
    assert json.loads(s.step())["events"] == []  # step does nothing when it is your turn
    for bad in ['{"kind": "raise", "amount": 100000}', '{"kind": "raise", "amount": 1}',
                '{"kind": "raise", "amount": 7.5}', '{"kind": "raise"}', '{"kind": "dance"}', "{}", "oops",
                '{"kind": "fold"}' if r["legal"]["check"] else '{"kind": "check"}']:
        reply = json.loads(s.act(bad))
        assert not reply["ok"] and reply["error"], bad
    assert not json.loads(s.next_hand())["ok"]  # this hand is not finished yet
    assert json.loads(s.state()) == before
    # Mid-hand results do not count this hand: the big blind is already posted, but net win/loss is still 0
    assert before["table"]["stacks"][0] < 200 and before["stats"]["net"] == 0 and before["stats"]["hands"] == 0

    # Numbers from the page are floats: whole values such as 12.0 must be accepted
    lg = r["legal"]
    ok = json.loads(s.act(json.dumps({"kind": "raise", "amount": float(lg["raise_min"])})))
    assert ok["ok"] and ok["events"][0]["to"] == lg["raise_min"]


def test_game_ends_when_someone_is_out_of_chips():
    s = Session(seed=2)
    last = None
    r = json.loads(s.new_game('{"bots": ["hard", "hard"], "stack": 20, "rebuy": false}'))
    for _ in range(5000):
        if r["waiting"] == "bot":
            r = json.loads(s.step())
        elif r["waiting"] == "you":
            lg = r["legal"]
            action = {"kind": "raise", "amount": lg["raise_max"]} if lg["raise_max"] else \
                {"kind": "check"} if lg["check"] else {"kind": "call"}
            r = json.loads(s.act(json.dumps(action)))
        elif r["waiting"] == "next_hand":
            if any(st == 0 for st in r["table"]["stacks"]):
                last = r
            r = json.loads(s.next_hand())
            if last is not None:  # a bot that is out of chips is no longer dealt in; the rest play on
                out = [seat["out"] for seat in r["seats"]]
                assert out == [st == 0 for st in last["table"]["stacks"]]
                assert all(not r["table"]["in_hand"][i] for i, o in enumerate(out) if o)
        else:
            break
    assert r["waiting"] == "game_over"
    assert r["game_over"]["reason"] == ("busted" if r["table"]["stacks"][0] == 0 else "won")
    assert r["stats"]["hands"] == r["hand_no"] and r["stats"]["net"] == r["table"]["stacks"][0] - 20
    assert not r["busted"] and r["buyins"] == [0, 0, 0] and r["stats"]["buyins"] == 1
    assert not json.loads(s.next_hand())["ok"]
    again = json.loads(s.new_game('{"bots": ["hard", "hard"], "stack": 20, "rebuy": false}'))  # restart: stacks reset
    assert again["ok"] and again["game_no"] == 2 and again["hand_no"] == 1
    assert sum(again["table"]["stacks"]) + again["table"]["pot"] == 60


def test_same_seed_plays_the_same_game():
    def run():
        return [json.dumps(r, sort_keys=True, ensure_ascii=False)
                for r in replies(Session(seed=9), {"bots": TWO}, random.Random(9), hands=8)]
    assert run() == run()


def test_options_list_matches_what_new_game_accepts():
    opts = json.loads(Session().options())
    menu = opts["levels"]
    assert [lv["key"] for lv in menu] == ["easy", "medium", "hard"]
    assert all(set(lv) == {"key", "name", "about"} and lv["name"] and lv["about"] for lv in menu)   # the pools stay on the Python side
    assert opts["defaults"]["bots"] == ["medium"] and opts["defaults"]["rebuy"] is True
    first = json.loads(Session(seed=1).new_game("{}"))
    assert first["ok"] and first["config"]["bots"] == ["medium"]
    assert [(seat["key"], seat["level"], seat["style"]) for seat in first["seats"]] == [("human", None, None), ("medium", "Medium", None)]
    for lv in menu:
        for n in range(1, opts["max_bots"] + 1):
            assert json.loads(Session(seed=1).new_game(json.dumps({"bots": [lv["key"]] * n})))["ok"], (lv["key"], n)


def test_levels_cover_the_whole_cast_and_the_blueprint_only_sits_heads_up():
    pooled = [key for lv in webapi.LEVELS for key in lv["pool"] + lv["solo"]]
    assert sorted(pooled) == sorted(webapi.CAST) and len(set(webapi.CAST.values())) == len(webapi.CAST)
    assert [lv["solo"] for lv in webapi.LEVELS] == [(), (), ("a",)]
    seen = {1: set(), 3: set()}
    for seed in range(200):
        for n in seen:
            levels = ["hard"] * n
            keys = webapi.cast(levels, random.Random(seed))
            assert len(keys) == n and all(k in webapi.POOLS["hard"]["pool"] + webapi.POOLS["hard"]["solo"] for k in keys)
            seen[n].update(keys)
    assert seen[1] == {"a", "p:pro", "p:rock", "p:gambler"}      # heads-up, the blueprint is one of the hard opponents
    assert seen[3] == {"p:pro", "p:rock", "p:gambler"}           # it never sits at a table with more players


def test_each_seat_gets_a_character_of_its_level_and_keeps_it_secret_until_the_end():
    from holdem.agent import BlueprintBot
    from holdem.bots import Bot
    from holdem.clone import CloneBot
    levels = ["hard", "medium", "easy", "easy"]
    for seed in range(12):
        s = Session(seed=seed)
        r = json.loads(s.new_game(json.dumps({"bots": levels})))
        for bot, key, level in zip(s.bots[1:], s.keys[1:], levels):
            assert key in webapi.POOLS[level]["pool"]
            if key.startswith("p:"):
                assert isinstance(bot, CloneBot) and bot.persona.key == key[2:]
            else:
                assert isinstance(bot, Bot) and not isinstance(bot, BlueprintBot) and bot.style.key == key
        assert [(seat["key"], seat["level"], seat["style"]) for seat in r["seats"][1:]] == [
            (lv, webapi.POOLS[lv]["name"], None) for lv in levels]
        told = json.loads(s.end())
        assert [seat["style"] for seat in told["seats"][1:]] == [webapi.CAST[k] for k in s.keys[1:]]


def shove(r):
    """Shove every hand (call when raising is not possible): players go broke fast."""
    lg = r["legal"]
    if lg["raise_max"]:
        return {"kind": "raise", "amount": lg["raise_max"]}
    return {"kind": "check"} if lg["check"] else {"kind": "call"}


def test_rebuy_gives_a_fresh_stack_between_hands():
    """With rebuy allowed nobody goes out: a player out of chips gets a fresh stack before the next hand, and the number of rebuys is recorded."""
    s = Session(seed=2)
    r = json.loads(s.new_game('{"bots": ["hard", "hard"], "stack": 20, "rebuy": true}'))
    seen = [0, 0, 0]
    human_waited = False
    for _ in range(5000):
        assert r["ok"] and r["waiting"] != "game_over" and not any(seat["out"] for seat in r["seats"])
        if r["waiting"] == "bot":
            r = json.loads(s.step())
        elif r["waiting"] == "you":
            r = json.loads(s.act(json.dumps(shove(r))))
        else:
            if r["hand_no"] >= 40:
                break
            broke = [i for i, chips in enumerate(r["table"]["stacks"]) if chips == 0]
            assert r["busted"] == (0 in broke)  # you are out of chips: the page must stop and wait for you to click "Rebuy"
            human_waited |= r["busted"]
            r = json.loads(s.next_hand())
            events = r["events"]
            assert events[0]["type"] == "hand" and events[0]["table"]["stacks"] == s.game.start_stacks
            again = [e for e in events if e["type"] == "rebuy"]
            assert [e["seat"] for e in again] == broke and all(e["amount"] == 20 for e in again)
            assert events[1:1 + len(again)] == again  # right after the "Hand N" event, before the blinds are posted
            for seat in broke:
                seen[seat] += 1
                assert s.game.start_stacks[seat] == 20
            assert r["buyins"] == seen
    assert seen[0] >= 1 and max(seen[1:]) >= 1 and human_waited, seen  # both you and a bot really did rebuy
    st = r["stats"]
    assert st["buyins"] == 1 + seen[0] and st["paid"] == 20 * st["buyins"]
    assert st["net"] == r["table"]["stacks"][0] - st["paid"]
    assert sum(r["table"]["stacks"]) == 20 * (3 + sum(seen))


def test_ending_a_game_stops_play_and_keeps_the_results():
    for seed in range(3):
        for bots in SETUPS:
            s = Session(seed=seed)
            for r in replies(s, {"bots": bots, "rebuy": True}, random.Random(seed), hands=4):
                assert [(seat["key"], seat["style"]) for seat in r["seats"][1:]] == [(k, None) for k in bots]
                assert not any(name in json.dumps(r) for name in webapi.CAST.values())      # nothing tells who sits there
            done = json.loads(s.end())
            assert done["ok"] and done["waiting"] == "game_over" and done["game_over"]["reason"] == "ended"
            # After the end nothing more can be done, but the results can still be read
            for refused in (s.step(), s.act('{"kind": "fold"}'), s.next_hand(), s.hint()):
                assert not json.loads(refused)["ok"]
            assert json.loads(s.state())["stats"] == done["stats"]


def test_the_web_table_never_loads_torch():
    """The pro clone is computed in plain Python (holdem/clone.py): the browser has no PyTorch."""
    import subprocess
    import sys
    code = ("import sys, json; from holdem.webapi import Session; s = Session(seed=1)\n"
            "r = json.loads(s.new_game(json.dumps({'bots': ['hard', 'medium', 'easy']})))\n"
            "while r['waiting'] == 'bot': r = json.loads(s.step())\n"
            "assert r['ok'] and not {'torch', 'numpy'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_heads_up_preflop_hint_carries_the_blueprints_whole_range(monkeypatch):
    # Preflop, the hint also has the 13 x 13 chart: the blueprint's play with every starting hand at this spot
    from holdem.preflop import hand_class

    monkeypatch.setattr(webapi, "make_hint", lambda view, rng, iters, real=webapi.make_hint: real(view, rng, 100))
    s = Session(seed=11)
    charts = later = 0
    for r in replies(s, {"bots": ["easy"], "stack": 200}, random.Random(11), hands=25):
        if r["waiting"] != "you":
            continue
        view = s.game.view(0)
        bp = json.loads(s.hint())["hint"]["blueprint"]
        if view.street > 0 or bp["why"] == "off_tree":
            assert bp.get("chart") is None                    # after the flop there is no starting-hand chart
            later += 1
            continue
        chart = bp["chart"]
        assert chart["hand"] == hand_class(*view.hole)
        assert chart["passive"] == ("call" if view.legal.call else "check")
        assert len(chart["cells"]) == 13 and all(len(row) == 13 for row in chart["cells"])
        filled = [cell for row in chart["cells"] for cell in row if cell]
        assert len(filled) > 100 and all(len(cell) == 4 and abs(sum(cell) - 1000) <= 2 for cell in filled)
        if not view.legal.call:
            assert all(cell[0] == 0 for cell in filled)       # nobody folds when checking is free
        charts += 1
    assert charts >= 5 and later >= 5
