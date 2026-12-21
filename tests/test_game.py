import random

import pytest

from holdem.bots import RandomBot
from holdem.cards import cards
from holdem.game import CALL, CHECK, FOLD, RAISE, Game, IllegalAction


def play(game, *actions):
    for a in actions:
        game.apply(a)


def test_heads_up_positions():
    g = Game(["a", "b"], button=0)
    g.start_hand()
    assert (g.sb_seat, g.bb_seat) == (0, 1)      # 单挑：庄家是小盲
    assert g.stacks == [199, 198]
    assert g.to_act == 0                          # 翻牌前庄家先说话
    g.apply(CALL)
    assert g.to_act == 1                          # 大盲还有一次表态的机会
    assert g.legal().check and g.legal().raise_min == 4
    g.apply(CHECK)
    assert g.street == 1 and g.to_act == 1        # 翻牌后大盲先说话
    g.apply(CHECK)
    g.apply(CHECK)
    assert g.street == 2


def test_three_handed_positions_and_button_moves():
    g = Game(["a", "b", "c"], button=0)
    g.start_hand()
    assert (g.button, g.sb_seat, g.bb_seat, g.to_act) == (0, 1, 2, 0)
    play(g, FOLD, FOLD)
    assert g.hand_over and g.stacks == [200, 199, 201]
    g.start_hand()
    assert (g.button, g.sb_seat, g.bb_seat, g.to_act) == (1, 2, 0, 1)


def test_min_raise_and_illegal_actions_leave_state_alone():
    g = Game(["a", "b"], button=0)
    g.start_hand()
    before = (list(g.stacks), list(g.bets), g.to_act, len(g.events))
    for bad in (CHECK, RAISE(3), RAISE(500), RAISE(-4)):
        with pytest.raises(IllegalAction):
            g.apply(bad)
    assert (list(g.stacks), list(g.bets), g.to_act, len(g.events)) == before
    g.apply(RAISE(6))                       # 加了 4
    assert g.legal().raise_min == 10        # 再加至少也要加 4
    with pytest.raises(IllegalAction):
        g.apply(RAISE(9))
    g.apply(RAISE(20))                      # 加了 14
    assert g.legal().raise_min == 34
    g.apply(CALL)
    with pytest.raises(IllegalAction):
        g.apply(FOLD)                       # 没人下注时不能弃牌
    with pytest.raises(IllegalAction):
        g.apply(CALL)


def test_fold_wins_and_uncalled_bet_returns():
    g = Game(["a", "b"], button=0)
    g.start_hand()
    play(g, RAISE(6), CALL, RAISE(50), FOLD)   # 翻牌圈 b 下 50，a 弃牌
    assert g.hand_over and not g.result.showdown
    assert g.stacks == [194, 206]
    assert g.result.pot_total == 12            # 没人跟的 50 不算进底池
    assert g.result.shown == {}                # 没摊牌就不亮牌


def test_short_all_in_does_not_reopen_raising():
    g = Game(["a", "b", "c"], button=0)
    g.stacks = [500, 500, 150]
    g.start_hand()
    play(g, CALL, CALL, CHECK)                 # 都进翻牌，底池 6
    play(g, RAISE(100))                        # b 下 100
    play(g, RAISE(148))                        # c 只剩 148 全下，不够一次完整加注
    assert g.to_act == 0
    assert g.legal().raise_min == 248          # a 还没表态，可以加：148 + 100
    g.apply(CALL)
    lg = g.legal()                             # 回到 b：只差 48，不能再加
    assert g.to_act == 1 and lg.call == 48 and lg.raise_max == 0
    with pytest.raises(IllegalAction):
        g.apply(RAISE(400))
    g.apply(CALL)
    assert g.street == 2 and g.to_act == 1     # c 全下了，a 和 b 继续


def test_side_pots():
    g = Game(["a", "b", "c"], button=0)
    g.stacks = [50, 120, 300]
    g.start_hand(holes={0: cards("As Ad"), 1: cards("Ks Kd"), 2: cards("7c 2h")},
                 board=cards("3s 8d Jc 4h 9s"))
    play(g, RAISE(50), RAISE(120), CALL)       # a 全下 50，b 全下 120，c 跟
    assert g.hand_over and g.result.showdown
    assert [p["amount"] for p in g.result.pots] == [150, 140]
    assert g.result.pots[0]["winners"] == {0: 150}   # 主池三人都有份，AA 赢
    assert g.result.pots[1]["winners"] == {1: 140}   # 边池只有 b 和 c，KK 赢
    assert g.stacks == [150, 140, 180]


def test_all_in_runs_out_board_and_refunds_extra():
    g = Game(["a", "b"], button=0)
    g.stacks = [40, 200]
    g.start_hand(holes={0: cards("As Ad"), 1: cards("7c 2h")}, board=cards("3s 8d Jc 4h 9s"))
    play(g, RAISE(40), CALL)
    assert g.hand_over and len(g.board) == 5
    assert g.stacks == [80, 160]
    g2 = Game(["a", "b"], button=1)
    g2.stacks = [40, 200]
    g2.start_hand(holes={0: cards("7c 2h"), 1: cards("As Ad")}, board=cards("3s 8d Jc 4h 9s"))
    play(g2, RAISE(200), CALL)                 # b 全下 200，a 只能跟 40，多的 160 退回
    assert g2.stacks == [0, 240]
    assert g2.result.pot_total == 80


def test_split_pot_and_odd_chip():
    g = Game(["a", "b", "c"], button=0)
    board = cards("As Ks Qd Jc Th")            # 公共牌就是顺子，大家平分
    g.start_hand(holes={0: cards("2c 3d"), 1: cards("2d 3h"), 2: cards("4c 4d")}, board=board)
    play(g, FOLD, CALL, CHECK, *[CHECK] * 6)
    assert g.result.pots[0]["winners"] == {1: 2, 2: 2}
    g = Game(["a", "b", "c"], button=0)
    g.start_hand(holes={0: cards("2c 3d"), 1: cards("2d 3h"), 2: cards("4c 4d")}, board=board)
    play(g, RAISE(5), FOLD, CALL, *[CHECK] * 6)   # 底池 11，a 和 c 平分，零头给庄家左手边先轮到的 c
    assert g.result.pots[0]["winners"] == {2: 6, 0: 5}
    assert sum(g.stacks) == 600


def test_blind_all_in():
    g = Game(["a", "b"], button=0)
    g.stacks = [1, 200]                        # a 下完小盲就全下了
    g.start_hand()
    assert g.hand_over and sum(g.stacks) == 201
    assert g.result.pot_total == 2


def test_record_is_json_ready():
    import json
    g = Game(["a", "b"], button=0, seed=1)
    g.start_hand()
    play(g, CALL, CHECK, *[CHECK] * 6)
    rec = json.loads(json.dumps(g.record()))
    assert rec["showdown"] and len(rec["board"]) == 5 and sum(rec["deltas"]) == 0
    assert all(len(h) == 2 for h in rec["holes"])


@pytest.mark.parametrize("players", [2, 3, 6])
def test_soak_random_play(players):
    """随机乱打 1 万手（三种人数合计）：筹码总数不变、每手都能打完、不出现非法状态。"""
    hands = {2: 4000, 3: 3000, 6: 3000}[players]
    rng = random.Random(players)
    g = Game([str(i) for i in range(players)], seed=players)
    bots = [RandomBot(seed=rng.random()) for _ in range(players)]
    total = 200 * players
    showdowns = side_pots = 0
    for _ in range(hands):
        if not g.can_start():
            g.stacks = [200] * players
        g.start_hand()
        steps = 0
        while not g.hand_over:
            seat = g.to_act
            assert g.in_hand[seat] and g.stacks[seat] > 0
            g.apply(bots[seat].act(g.view(seat)))
            steps += 1
            assert steps < 400, "这手牌打不完了"
        assert sum(g.stacks) == total
        assert all(s >= 0 for s in g.stacks)
        assert sum(g.result.deltas) == 0
        showdowns += g.result.showdown
        side_pots += len(g.result.pots) > 1
    assert showdowns > hands // 20
    if players > 2:
        assert side_pots > 20      # 确实压到了边池
