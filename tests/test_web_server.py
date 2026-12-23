"""本地开发服务器打的包：浏览器里的 Pyodide 只有这个包，蓝图 AI 要用的数据文件必须在里面。"""

import importlib.util
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_server():
    spec = importlib.util.spec_from_file_location("poker_web_server", ROOT / "web" / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_zip_has_code_and_data():
    names = set(zipfile.ZipFile(io.BytesIO(load_server().package_zip())).namelist())
    for needed in ("holdem/webapi.py", "holdem/game.py", "holdem/agent.py", "holdem/toy/mccfr.py",
                   "holdem/data/blueprint.json.gz", "holdem/data/strength_cuts.json",
                   "holdem/data/preflop_equity.json"):
        assert needed in names, needed
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)


def test_page_only_uses_what_the_adapter_offers():
    # 页面调的每个方法，Session 上都得有
    import re

    from holdem.webapi import Session
    source = (ROOT / "web" / "main.js").read_text(encoding="utf-8")
    called = set(re.findall(r"call\('(\w+)'", source))
    assert called and all(callable(getattr(Session, name, None)) for name in called), called
