"""Local web server for the GUI. Standard library only (plus the project's own deps).

    python -m gui.server            # opens http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from gui import decision_api
from gui.engine import ENGINE

STATIC = Path(__file__).parent / "static"


def _clean(o):
    """NaN/inf are not valid JSON; the browser would refuse the whole response."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the terminal quiet
        pass

    def _json(self, obj, status=200):
        body = json.dumps(_clean(obj), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith(decision_api.PREFIX):
            return decision_api.handle(self, "GET", u)
        try:
            if u.path == "/api/meta":
                return self._json(ENGINE.meta())
            if u.path == "/api/job":
                job = ENGINE.jobs.get(parse_qs(u.query).get("id", [""])[0])
                if not job:
                    return self._json({"error": "Unknown job"}, 404)
                return self._json({k: job[k] for k in ("steps", "done", "error", "learner")}
                                  | ({"result": job["result"]} if job["done"] else {}))
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
        f = (STATIC / rel).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            self.send_error(404)
            return
        data = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path.startswith(decision_api.PREFIX):
            return decision_api.handle(self, "POST", u)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if u.path == "/api/run":
                return self._json({"id": ENGINE.start(body.get("learner", "T"))})
            if u.path == "/api/whatif":
                return self._json(ENGINE.whatif(body["learner"], body["features"]))
            self.send_error(404)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    ENGINE.load()
    srv = None
    for port in range(a.port, a.port + 20):          # port busy (e.g. a second copy running)? try the next one
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"No free port between {a.port} and {a.port + 19}. Close other apps and try again.")
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"\n  Uplift Lab is running at {url}\n  Press Ctrl+C to stop.\n")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")


if __name__ == "__main__":
    main()
