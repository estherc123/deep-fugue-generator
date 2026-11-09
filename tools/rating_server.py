"""Local server for the preference-rating page (127.0.0.1 only).

Serves data/review/rating/site and appends each rating to
data/review/rating/ratings.jsonl:  {"id", "choice": "a"|"b"|"same", "time"}.

    .venv/bin/python tools/rating_server.py        # http://127.0.0.1:8791/
"""
import json
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "review" / "rating"
SITE = BASE / "site"
LOG = BASE / "ratings.jsonl"


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (ROOT / "tools" / "rating_page.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/ratings"):
            rows = [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()] if LOG.exists() else []
            body = json.dumps(rows).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/pairs.json"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write((SITE / "pairs.json").read_bytes() if (SITE / "pairs.json").exists() else b"[]")
            return
        return super().do_GET()

    def do_POST(self):
        if self.path != "/rate":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", 0))
        try:
            r = json.loads(self.rfile.read(n))
            assert isinstance(r.get("id"), str) and r.get("choice") in ("a", "b", "same")
        except Exception:
            self.send_error(400)
            return
        r = {"id": r["id"], "choice": r["choice"], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
             "swapped": bool(r.get("swapped"))}
        with LOG.open("a") as f:
            f.write(json.dumps(r) + "\n")
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    SITE.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 8791), partial(Handler, directory=str(SITE)))
    print("http://127.0.0.1:8791/", flush=True)
    srv.serve_forever()
