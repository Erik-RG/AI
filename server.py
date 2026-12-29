"""Serves ui.html and connects it to tiny_gpt.py. Run, then open http://localhost:8000"""
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import tiny_gpt as g

model = g.GPT()
if os.path.exists(g.MODEL_FILE):
    model.p = dict(g.np.load(g.MODEL_FILE))
else:
    print("First run: training, this takes a few minutes...")
    g.train(model, 3000)

class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path != "/": return self.send(404, "{}")
        self.send(200, open("ui.html", encoding="utf-8").read(), "text/html")

    def do_POST(self):
        # JSON only, so other websites can't silently post lessons to this server
        if self.headers.get("Content-Type") != "application/json": return self.send(400, "{}")
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = " ".join(d.get("q", "").split())
        a = " ".join(d.get("a", "").split())
        if self.path == "/chat" and q:
            self.send(200, json.dumps({"reply": g.reply(model, q)}))
        elif self.path == "/teach" and q and a and len(g.fmt(q, a)) < g.BLOCK:
            with open(g.DATA_FILE, "a") as f: f.write(f"{q}\t{a}\n")
            self.send(200, json.dumps({"loss": g.train(model, 1000)}))
        else:
            self.send(400, "{}")

print("Open http://localhost:8000")
HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
