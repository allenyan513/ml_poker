import io
import json

from holdem.cli import main


def run(lines, *argv):
    """Run the command line once with scripted input; running out of input is like pressing Ctrl-D."""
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
    lines = ["2", "tl"] + ["c", ""] * 200      # check / call all the way, until someone busts or the input runs out
    text = run(lines, "--seed", "1", "--log-dir", str(tmp_path))
    assert "New game: You vs Bot 1 (Tight-aggressive), Bot 2 (Loose-aggressive)" in text
    assert "Hint" in text and "Estimated equity" in text and "Advice" in text
    assert "This game's results" in text and text.rstrip().endswith("Goodbye.")
    assert "Traceback" not in text
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    records = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert records and records[0]["hand"] == 1
    assert all(sum(r["deltas"]) == 0 for r in records)
    assert records[0]["players"] == ["human", "t", "l"]


def test_bad_input_never_crashes(tmp_path):
    junk = ["abc", "9", "tt"]                   # garbage typed during game setup
    setup = ["1", "c"]
    play = ["", "x", "r", "r 0", "r 99999", "-5", "raise", "?", "t", "t", "f f", "h", "p", "a", "c", ""]
    text = run(junk + setup + play * 6, "--seed", "2", "--no-log", "--log-dir", str(tmp_path))
    assert "Please enter a number from 1 to 5" in text
    assert "Didn't understand" in text and "A raise needs an amount" in text
    assert "Raise too small" in text and "Not enough chips" in text
    assert "Traceback" not in text
    assert not list(tmp_path.iterdir())         # --no-log writes no file


def test_quit_restart_and_flags(tmp_path):
    text = run(["c", "n", "y", "q"], "--bots", "c", "--seed", "3", "--no-hint", "--log-dir", str(tmp_path))
    assert text.count("New game") >= 1 and "Goodbye." in text
    assert "Estimated equity" not in text       # --no-hint
    text = run(["n", "y", "f", "q"], "--bots", "t", "--seed", "4", "--log-dir", str(tmp_path))
    assert text.count("New game") == 2          # n + y during a hand starts over


def test_same_seed_same_cards(tmp_path):
    a = run(["c", "", "c", "q"], "--bots", "t", "--seed", "9", "--no-log")
    b = run(["c", "", "c", "q"], "--bots", "t", "--seed", "9", "--no-log")
    assert a == b


def test_blueprint_ai_as_opponent(tmp_path):
    text = run(["c", ""] * 40, "--bots", "a", "--seed", "6", "--fast", "--log-dir", str(tmp_path))
    assert "New game: You vs Bot (Blueprint AI)" in text and "Bot · Blueprint AI" in text
    assert "Traceback" not in text and "This game's results" in text
    records = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert records[0]["players"] == ["human", "a"] and all(sum(r["deltas"]) == 0 for r in records)
    text = run(["2", "ta", "a", "tt", "q"], "--no-log")                 # Blueprint AI only plays heads-up: it cannot be chosen with two bots
    assert text.count("a (Blueprint AI) must be on its own") == 2
    for bad in ("ta", "aa"):
        try:
            run([], "--bots", bad)
        except SystemExit:
            continue
        raise AssertionError(f"--bots {bad} should have been rejected")
