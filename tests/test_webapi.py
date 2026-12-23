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

SETUPS = [["t"], ["a"], ["r"], ["?"], ["c", "l"], ["?", "?", "t"], ["c", "t", "l", "r", "t"]]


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
        # 筹码小一点、单数种子允许再买入：两种规则都要守恒，也都真的会有人输光
        config = {"bots": bots, "stack": 60, "rebuy": seed % 2 == 1}
        for r in replies(s, config, random.Random(seed)):
            # 每个事件带的牌桌都要守恒：筹码只会在各人手里和底池之间挪动，再买入一次多一份起始筹码
            total = 60 * (len(bots) + 1 + sum(r["buyins"]))
            assert config["rebuy"] or not any(r["buyins"])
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


def test_heads_up_hint_carries_the_blueprints_mix_from_the_humans_view(monkeypatch):
    # 单挑时提示里多一项：蓝图坐在你这个位置各个动作打几成。它也只能用你这个座位的 View
    from holdem.agent import BlueprintBot

    seen = []
    real = BlueprintBot.locate

    def spy(self, view):
        seen.append(view)
        return real(self, view)

    monkeypatch.setattr(BlueprintBot, "locate", spy)
    monkeypatch.setattr(webapi, "make_hint", lambda view, rng, iters, real=webapi.make_hint: real(view, rng, 100))
    styles = {o["name"] for o in webapi.OPPONENTS}
    s = Session(seed=11)
    mixes = whys = 0
    for r in replies(s, {"bots": ["?"], "stack": 200}, random.Random(11), hands=25):
        if r["waiting"] != "you":
            continue
        before = len(seen)
        text = s.hint()
        assert not any(name in text for name in styles)   # 对手的风格还保密：提示里也不能说漏
        bp = json.loads(text)["hint"]["blueprint"]
        if s.bots[1].__class__ is not BlueprintBot:       # 对手自己就是蓝图时，它行动也会调 locate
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
        assert len({(m["kind"], m["amount"]) for m in bp["mix"]}) == len(bp["mix"])  # 同一个动作只出现一次
        for m in bp["mix"]:   # 每一项都是你现在真的能做的动作，数额也是合法的
            if m["kind"] == "raise":
                assert lg["raise_min"] <= m["amount"] <= lg["raise_max"] and str(m["amount"]) in m["label"]
            else:
                assert m["amount"] == 0 and (lg[m["kind"]] if m["kind"] != "call" else lg["call"] > 0)
    assert mixes > 20 and mixes > whys


def test_multiway_hint_has_no_blueprint_and_does_not_load_it(monkeypatch):
    monkeypatch.setattr(webapi, "make_hint", lambda view, rng, iters, real=webapi.make_hint: real(view, rng, 100))
    s = Session(seed=2)
    asked = 0
    for r in replies(s, {"bots": ["t", "l"]}, random.Random(2), hands=4):
        if r["waiting"] == "you":
            assert json.loads(s.hint())["hint"]["blueprint"] == {"mix": None, "why": "table"}
            asked += 1
    assert asked and s._advisor is None   # 蓝图只练过单挑：多人桌连文件都不读


def test_bad_requests_are_refused_and_change_nothing():
    s = Session(seed=1)
    assert json.loads(s.step()) == {"ok": False, "error": "还没有开局"}
    for bad in ['{"bots": ["a", "t"]}', '{"bots": []}', '{"bots": "tttttt"}', '{"bots": ["x"]}', '{"rebuy": 1}',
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
    r = json.loads(s.new_game('{"bots": ["l", "c"], "stack": 20, "rebuy": false}'))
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
    assert not r["busted"] and r["buyins"] == [0, 0, 0] and r["stats"]["buyins"] == 1
    assert not json.loads(s.next_hand())["ok"]
    again = json.loads(s.new_game('{"bots": ["l", "c"], "stack": 20, "rebuy": false}'))  # 重来：筹码重置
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
    assert opts["mystery"]["key"] == "?" and opts["defaults"]["bots"] == ["?"] and opts["defaults"]["rebuy"] is True
    assert json.loads(Session(seed=1).new_game("{}"))["ok"]  # 什么都不填：一个风格保密的对手
    for o in opts["opponents"]:
        assert json.loads(Session(seed=1).new_game(json.dumps({"bots": [o["key"]]})))["ok"]
        two = json.loads(Session(seed=1).new_game(json.dumps({"bots": [o["key"]] * 2})))
        assert two["ok"] == (not o.get("heads_up_only"))


def shove(r):
    """把把全下（不能加注就跟）：让人很快输光。"""
    lg = r["legal"]
    if lg["raise_max"]:
        return {"kind": "raise", "amount": lg["raise_max"]}
    return {"kind": "check"} if lg["check"] else {"kind": "call"}


def test_rebuy_gives_a_fresh_stack_between_hands():
    """允许再买入时没有人出局：输光的人下一手开始前拿到一份新筹码，买了几次记在账上。"""
    s = Session(seed=4)
    r = json.loads(s.new_game('{"bots": ["l", "c"], "stack": 20, "rebuy": true}'))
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
            assert r["busted"] == (0 in broke)  # 你输光了：页面要停下来等你点“再买入”
            human_waited |= r["busted"]
            r = json.loads(s.next_hand())
            events = r["events"]
            assert events[0]["type"] == "hand" and events[0]["table"]["stacks"] == s.game.start_stacks
            again = [e for e in events if e["type"] == "rebuy"]
            assert [e["seat"] for e in again] == broke and all(e["amount"] == 20 for e in again)
            assert events[1:1 + len(again)] == again  # 紧跟在“第几手”后面，下盲注之前
            for seat in broke:
                seen[seat] += 1
                assert s.game.start_stacks[seat] == 20
            assert r["buyins"] == seen
    assert seen[0] >= 1 and max(seen[1:]) >= 1 and human_waited, seen  # 你和机器人都真的买过
    st = r["stats"]
    assert st["buyins"] == 1 + seen[0] and st["paid"] == 20 * st["buyins"]
    assert st["net"] == r["table"]["stacks"][0] - st["paid"]
    assert sum(r["table"]["stacks"]) == 20 * (3 + sum(seen))


def test_mystery_opponents_stay_secret_until_the_game_is_over():
    """随机抽的对手：打的时候回复里找不到它的风格，结束以后才公布。"""
    styles = {o["name"] for o in webapi.OPPONENTS}
    picked = set()
    for seed in range(12):
        for bots in (["?"], ["?", "t", "?"]):
            s = Session(seed=seed)
            for r in replies(s, {"bots": bots, "rebuy": True}, random.Random(seed), hands=4):
                assert r["config"]["bots"] == bots
                for seat, key in zip(r["seats"][1:], bots):
                    assert seat["mystery"] == (key == "?")
                    assert (seat["key"], seat["style"]) == (("?", None) if key == "?" else ("t", "紧凶"))
                hidden = styles - ({"紧凶"} if "t" in bots else set())
                assert not any(name in text for text in strings(r) for name in hidden), r
            done = json.loads(s.end())
            assert done["ok"] and done["waiting"] == "game_over" and done["game_over"]["reason"] == "ended"
            for seat, key, real in zip(done["seats"][1:], bots, s.keys[1:]):
                assert seat["key"] == real and seat["style"] == webapi.NAMES[real] and seat["mystery"] == (key == "?")
                if key == "?":
                    assert real in ("c", "t", "l", "a") and (real != "a" or len(bots) == 1)
                    picked.add((len(bots), real))
            # 结束以后什么都不能再做，战绩还能看
            for refused in (s.step(), s.act('{"kind": "fold"}'), s.next_hand(), s.hint()):
                assert not json.loads(refused)["ok"]
            assert json.loads(s.state())["stats"] == done["stats"]
    assert {real for n, real in picked if n == 1} == {"c", "t", "l", "a"}  # 单挑时蓝图 AI 也在抽的范围里
    assert {real for n, real in picked if n == 3} == {"c", "t", "l"}


def test_game_over_without_rebuy_reveals_mystery_opponents():
    s = Session(seed=6)
    r = json.loads(s.new_game('{"bots": ["?"], "stack": 20, "rebuy": false}'))
    for _ in range(5000):
        if r["waiting"] == "game_over":
            break
        assert r["seats"][1]["style"] is None
        r = json.loads(s.step() if r["waiting"] == "bot" else
                       s.act(json.dumps(shove(r))) if r["waiting"] == "you" else s.next_hand())
    assert r["game_over"]["reason"] in ("busted", "won") and r["seats"][1]["style"] == webapi.NAMES[s.keys[1]]
