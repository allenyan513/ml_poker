"""把网页版打成一个可以直接上线的静态目录：uv run python -m web.build [--out dist]

线上没有任何服务器逻辑。dist/ 里只有页面的几个文件，加上预先打好的 holdem.zip
（本地开发时这个包是 web/server.py 现打的；两边用同一个 package_zip，所以线上和本地跑的是同一份代码）。
部署：pnpm deploy:poker（先跑这个脚本，再 wrangler deploy -c apps/poker/wrangler.jsonc）。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .server import ROOT, package_zip

PAGE = ("index.html", "main.js", "sound.js", "style.css")  # 页面自己的文件；新加了文件要记在这里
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
