# OpenAI-compatible relay for /v1/embeddings.
# tu-zi WAF challenges httpx TLS fingerprints; CPython ssl (urllib) passes.
import os
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("UPSTREAM_BASE_URL", "https://api.tu-zi.com").rstrip("/")
KEY = os.environ["EMBEDDER_API_KEY"]

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        req = urllib.request.Request(
            UPSTREAM + self.path, data=body, method="POST")
        req.add_header("Authorization", "Bearer " + KEY)
        req.add_header("content-type", self.headers.get("content-type", "application/json"))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                out, code, ct = resp.read(), resp.status, resp.headers.get("content-type", "application/json")
        except urllib.error.HTTPError as e:
            out, code, ct = e.read(), e.code, e.headers.get("content-type", "application/json")
        self.send_response(code)
        self.send_header("content-type", ct)
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass

ThreadingHTTPServer(("0.0.0.0", 8777), Handler).serve_forever()
