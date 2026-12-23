"""网页适配层：只通过 JSON 字符串打牌，检查筹码守恒、信息边界和出错时的表现。"""

import json
import random
import re
from pathlib import Path

import pytest

from holdem import webapi
from holdem.cards import code, pretty
from holdem.game import View
from holdem.webapi import Session

SETUPS = [["t"], ["a"], ["r"], ["c", "l"], ["c", "t", "l", "r", "t"]]


def pick(legal, rng):
    """测试里的“人”：在页面给的合法动作里随机选，少弃牌，这样能打到后面几条街。"""
    options = [{"kind": "check"} if legal["check"] else {"kind": "call"}] * 3
    if legal["fold"]:
        options.append({"kind": "fold"})
    for preset in legal["presets"]:
        options.append({"kind": "raise", "amount": preset["to"]})
    return rng.choice(options)


def replies(session, config, rng, hands=30):
    """打一局，把页面会收到的每一个回复都交出来。"""
    r = json.loads(session.new_game(json.dumps(config)))
    assert r["ok"], r
    yield r
    for _ in range(5000):  # 每手牌都必须在有限步内结束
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
    raise AssertionError("牌局没有结束")


@pytest.mark.parametrize("bots", SETUPS)
def test_chips_are_conserved_and_tables_match_the_engine(bots):
    for seed in range(4):
        s = Session(seed=seed)
        total = 200 * (len(bots) + 1)
        for r in replies(s, {"bots": bots}, random.Random(seed)):
            # 每个事件带的牌桌都要守恒：筹码只会在各人手里和底池之间挪动
            for e in r["events"]:
                t = e["table"]
                assert sum(t["stacks"]) + t["pot"] == total, e
                assert min(t["stacks"]) >= 0 and min(t["bets"]) >= 0 and t["pot"] >= 0
            # 靠公开事件推出来的牌桌，要和引擎里的真实状态一样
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
        assert text not in codes, f"不该出现的牌 {text}"
        assert not any(sym in text for sym in symbols), f"文字里出现了不该出现的牌：{text}"


@pytest.mark.parametrize("bots", SETUPS)
def test_json_never_shows_cards_the_human_cannot_see(bots):
    """别人的底牌只有摊牌以后才出现（弃掉的永远不出现），没发的公共牌永远不出现。"""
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
            # 这个回复里，摊牌事件之前的事件还不能露出任何对手的底牌；每个事件带的公共牌也不能超前
            before = True
            for e in r["events"]:
                if e["type"] == "showdown":
                    before = False
                assert_hidden(e, (undealt | others) if before else hidden_after)
            assert_hidden({k: v for k, v in r.items() if k != "events"}, hidden_after)
            assert r["hole"] == [code(c) for c in game.holes[0]]


def test_source_does_not_reach_for_hidden_state():
    # 适配层只该用 View 和公开事件：不许直接读引擎存底牌、存牌堆的地方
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
    for r in replies(s, {"bots": ["t", "l"]}, rng, hands=6):
        if r["waiting"] != "you":
            assert not json.loads(s.hint())["ok"]  # 没轮到你就没有提示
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


def test_bad_requests_are_refused_and_change_nothing():
    s = Session(seed=1)
    assert json.loads(s.step()) == {"ok": False, "error": "还没有开局"}
    for bad in ['{"bots": ["a", "t"]}', '{"bots": []}', '{"bots": "tttttt"}', '{"bots": ["x"]}',
                '{"sb": 5, "bb": 2}', '{"stack": 1}', '{"stack": "200"}', "not json", "[1]"]:
        r = json.loads(s.new_game(bad))
        assert not r["ok"] and r["error"], bad
    assert s.game is None

    r = json.loads(s.new_game('{"bots": ["c"], "seed": 5}'))
    while r["waiting"] == "bot":
        r = json.loads(s.step())
    assert r["waiting"] == "you"
    before = json.loads(s.state())
    assert json.loads(s.step())["events"] == []  # 轮到你时 step 什么都不做
    for bad in ['{"kind": "raise", "amount": 100000}', '{"kind": "raise", "amount": 1}',
                '{"kind": "raise", "amount": 7.5}', '{"kind": "raise"}', '{"kind": "dance"}', "{}", "oops",
                '{"kind": "fold"}' if r["legal"]["check"] else '{"kind": "check"}']:
        reply = json.loads(s.act(bad))
        assert not reply["ok"] and reply["error"], bad
    assert not json.loads(s.next_hand())["ok"]  # 这一手还没打完
    assert json.loads(s.state()) == before
    # 打到一半时的战绩不算这一手：大盲已经下了，但净输赢还是 0
    assert before["table"]["stacks"][0] < 200 and before["stats"]["net"] == 0 and before["stats"]["hands"] == 0

    # 页面里的数字是浮点：12.0 这样的整数值要认
    lg = r["legal"]
    ok = json.loads(s.act(json.dumps({"kind": "raise", "amount": float(lg["raise_min"])})))
    assert ok["ok"] and ok["events"][0]["to"] == lg["raise_min"]


def test_game_ends_when_someone_is_out_of_chips():
    s = Session(seed=2)
    last = None
    r = json.loads(s.new_game('{"bots": ["l", "c"], "stack": 20}'))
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
            if last is not None:  # 输光的机器人不再发牌，其余的人继续
                out = [seat["out"] for seat in r["seats"]]
                assert out == [st == 0 for st in last["table"]["stacks"]]
                assert all(not r["table"]["in_hand"][i] for i, o in enumerate(out) if o)
        else:
            break
    assert r["waiting"] == "game_over"
    assert r["game_over"]["reason"] == ("busted" if r["table"]["stacks"][0] == 0 else "won")
    assert r["stats"]["hands"] == r["hand_no"] and r["stats"]["net"] == r["table"]["stacks"][0] - 20
    assert not json.loads(s.next_hand())["ok"]
    again = json.loads(s.new_game('{"bots": ["l", "c"], "stack": 20}'))  # 重来：筹码重置
    assert again["ok"] and again["game_no"] == 2 and again["hand_no"] == 1
    assert sum(again["table"]["stacks"]) + again["table"]["pot"] == 60


def test_same_seed_plays_the_same_game():
    def run():
        return [json.dumps(r, sort_keys=True, ensure_ascii=False)
                for r in replies(Session(seed=9), {"bots": ["t", "r"]}, random.Random(9), hands=8)]
    assert run() == run()


def test_options_list_matches_what_new_game_accepts():
    opts = json.loads(Session().options())
    assert [o["key"] for o in opts["opponents"]] == ["c", "t", "l", "r", "a"]
    for o in opts["opponents"]:
        assert json.loads(Session(seed=1).new_game(json.dumps({"bots": [o["key"]]})))["ok"]
        two = json.loads(Session(seed=1).new_game(json.dumps({"bots": [o["key"]] * 2})))
        assert two["ok"] == (not o.get("heads_up_only"))
