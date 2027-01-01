"""The package zipped by the local dev server: it is all Pyodide has in the browser, so the data files the Blueprint AI needs must be inside."""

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
    for needed in ("holdem/webapi.py", "holdem/game.py", "holdem/blueprint/bot.py", "holdem/clone/bot.py", "holdem/toy/mccfr.py",
                   "holdem/data/blueprint.json.gz", "holdem/data/strength_cuts.json",
                   "holdem/data/preflop_equity.json"):
        assert needed in names, needed
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)


def test_page_only_uses_what_the_adapter_offers():
    # every method the page calls must exist on Session
    import re

    from holdem.webapi import Session
    source = (ROOT / "web" / "main.js").read_text(encoding="utf-8")
    called = set(re.findall(r"call\('(\w+)'", source))
    assert called and all(callable(getattr(Session, name, None)) for name in called), called


def test_build_makes_a_complete_static_site(tmp_path):
    # the directory that goes live: every local file the page refers to must be in it, and so must the package with the game code
    import re
    import sys

    sys.path.insert(0, str(ROOT))
    try:
        from web.build import build
    finally:
        sys.path.remove(str(ROOT))
    out = tmp_path / "dist"
    names = {f.name for f in build(out)}
    page = (out / "index.html").read_text(encoding="utf-8")
    local = {ref for ref in re.findall(r'(?:src|href)="([^"]+)"', page) if "/" not in ref and ":" not in ref}
    script = (out / "main.js").read_text(encoding="utf-8")
    local |= {ref for ref in re.findall(r"from '\./([^']+)'", script)}
    local |= set(re.findall(r"fetch\('([^']+)'\)", script))
    assert {"style.css", "main.js", "sound.js", "holdem.zip"} <= local, local
    assert local <= names, local - names
    with zipfile.ZipFile(out / "holdem.zip") as z:
        assert "holdem/webapi.py" in z.namelist()
