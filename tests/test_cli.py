import io
import json

from holdem.cli import main


def run(lines, *argv):
    """用写好的输入跑一遍命令行；输入用完相当于按了 Ctrl-D。"""
    feed = iter(lines)

    def fake_input(prompt=""):
        out.write(prompt)
        try:
            line = next(feed)
        except StopIteration:
            raise EOFError
        out.write(line + "\n")
        return line

    out = io.StringIO()
    main(list(argv), input_fn=fake_input, out=out)
    return out.getvalue()


def test_full_session(tmp_path):
    lines = ["2", "tl"] + ["c", ""] * 200      # 一路过牌 / 跟注，打到有人输光或输入用完
    text = run(lines, "--seed", "1", "--log-dir", str(tmp_path))
    assert "新的一局：你 对 机器人1（紧凶）、机器人2（松凶）" in text
    assert "提示" in text and "估算胜率" in text and "建议" in text
    assert "这一局的战绩" in text and text.rstrip().endswith("再见。")
    assert "Traceback" not in text
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    records = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert records and records[0]["hand"] == 1
    assert all(sum(r["deltas"]) == 0 for r in records)
    assert records[0]["players"] == ["human", "t", "l"]


def test_bad_input_never_crashes(tmp_path):
    junk = ["abc", "9", "tt"]                   # 开局设置里乱输
    setup = ["1", "c"]
    play = ["", "x", "r", "r 0", "r 99999", "-5", "raise", "?", "t", "t", "f f", "h", "p", "a", "c", ""]
    text = run(junk + setup + play * 6, "--seed", "2", "--no-log", "--log-dir", str(tmp_path))
    assert "请输入 1 到 5 之间的数字" in text
    assert "没看懂" in text and "加注要带数额" in text
    assert "加注太小" in text and "筹码不够" in text
    assert "Traceback" not in text
    assert not list(tmp_path.iterdir())         # --no-log 不写文件


def test_quit_restart_and_flags(tmp_path):
    text = run(["c", "n", "y", "q"], "--bots", "c", "--seed", "3", "--no-hint", "--log-dir", str(tmp_path))
    assert text.count("新的一局") >= 1 and "再见。" in text
    assert "估算胜率" not in text               # --no-hint
    text = run(["n", "y", "f", "q"], "--bots", "t", "--seed", "4", "--log-dir", str(tmp_path))
    assert text.count("新的一局") == 2          # 牌局中 n + y 重来


def test_same_seed_same_cards(tmp_path):
    a = run(["c", "", "c", "q"], "--bots", "t", "--seed", "9", "--no-log")
    b = run(["c", "", "c", "q"], "--bots", "t", "--seed", "9", "--no-log")
    assert a == b


def test_blueprint_ai_as_opponent(tmp_path):
    text = run(["c", ""] * 40, "--bots", "a", "--seed", "6", "--fast", "--log-dir", str(tmp_path))
    assert "新的一局：你 对 机器人（蓝图 AI）" in text and "机器人·蓝图 AI" in text
    assert "Traceback" not in text and "这一局的战绩" in text
    records = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert records[0]["players"] == ["human", "a"] and all(sum(r["deltas"]) == 0 for r in records)
    text = run(["2", "ta", "a", "tt", "q"], "--no-log")                 # 蓝图 AI 只会单挑：两个机器人时不能选
    assert text.count("a（蓝图 AI）只能单独一个") == 2
    for bad in ("ta", "aa"):
        try:
            run([], "--bots", bad)
        except SystemExit:
            continue
        raise AssertionError(f"--bots {bad} 应该被拒绝")
