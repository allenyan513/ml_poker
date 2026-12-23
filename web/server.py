"""Local development server: uv run python -m web.server [--port 8020]

No game logic at all: static files come from web/; /holdem.zip is src/holdem zipped on the fly (the code plus
the data files shipped with it in data/). Pyodide in the page unpacks it and imports it directly, so after
editing the Python you just refresh the page.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent / "src" / "holdem"
KEEP = {".py", ".json", ".gz"}  # .gz is the Blueprint AI's strategy file


def package_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PKG.rglob("*")):
            if f.is_file() and f.suffix in KEEP and "__pycache__" not in f.parts:
                z.write(f, f"holdem/{f.relative_to(PKG).as_posix()}")
    return buf.getvalue()


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/holdem.zip":
            body = package_zip()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT)))
    print(f"Texas hold'em: http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
