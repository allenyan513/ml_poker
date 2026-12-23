"""Build the web version into a static directory that can go live as is: uv run python -m web.build [--out dist]

There is no server logic online. dist/ holds only the page's few files plus a pre-built holdem.zip
(in local development web/server.py zips this package on the fly; both use the same package_zip, so the code
that runs online is the code that runs locally).
Deploy: pnpm deploy:poker (runs this script first, then wrangler deploy -c wrangler.jsonc).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .server import ROOT, package_zip

PAGE = ("index.html", "main.js", "sound.js", "style.css")  # the page's own files; a newly added file must be listed here
OUT = ROOT.parent / "dist"


def build(out: Path = OUT) -> list[Path]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in PAGE:
        shutil.copyfile(ROOT / name, out / name)
    (out / "holdem.zip").write_bytes(package_zip())
    return sorted(out.iterdir())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    for f in build(args.out):
        print(f"{f.stat().st_size:>9,}  {f.name}")


if __name__ == "__main__":
    main()
