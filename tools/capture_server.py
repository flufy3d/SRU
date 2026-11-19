#!/usr/bin/env python
"""Tiny local sink for the viewer capture hook (M3.3/M3.5).

The browser capture page (`?capture=1`) POSTs PNGs, masks, JSON state and
live-latency samples here.  This keeps the reference-capture path inside the
normal browser (same as the M2 viewer screenshots) instead of adding a second
headless renderer.

  python -m tools.capture_server --port 8898 --out-dir tmp/m3b/capture

Endpoints:
  POST /save?name=<file>   raw body -> <out-dir>/<file>
  POST /latency            one JSON object per line -> <out-dir>/latency.jsonl
  GET  /health             {"ok": true, "saved": N}
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.3 viewer capture sink")
    ap.add_argument("--port", type=int, default=8898)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "capture_server" / "capture")
    args = ap.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    saved = {"count": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *values):  # quiet
            pass

        def _send(self, code: int, body: bytes = b"", ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if urlparse(self.path).path == "/health":
                self._send(200, json.dumps({"ok": True, "saved": saved["count"]}).encode())
            else:
                self._send(404)

        def do_OPTIONS(self):  # noqa: N802
            self._send(204)

        def do_POST(self):  # noqa: N802
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if parsed.path == "/latency":
                with lock, (out_dir / "latency.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(body.decode("utf-8", errors="replace").strip() + "\n")
                self._send(200, b'{"ok": true}')
                return
            if parsed.path == "/save":
                name = parse_qs(parsed.query).get("name", ["unnamed.bin"])[0]
                name = NAME_RE.sub("_", Path(name).name)[:120] or "unnamed.bin"
                path = out_dir / name
                path.write_bytes(body)
                with lock:
                    saved["count"] += 1
                self._send(200, b'{"ok": true}')
                return
            self._send(404)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"capture sink http://{args.host}:{args.port} -> {out_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print(f"saved {saved['count']} files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
