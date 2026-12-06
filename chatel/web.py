"""The web chat: python -m chatel web, then open http://localhost:8765 (it opens by itself).

Standard library only. One conversation at a time; a new one starts a new Olvasó and a new log.
"""
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import llm
from .bridge import speak, weights_from
from .reader import Reader
from .self12 import DIMS, HU

PAGE = os.path.join(os.path.dirname(__file__), "web.html")
SYSTEM_PLAIN = "You are a helpful assistant. Answer briefly, in the language the user writes in."


class Session:
    def __init__(self, cfg, mode="olvaso"):
        self.cfg, self.mode = cfg, mode
        o = cfg["olvaso"]
        os.makedirs(cfg["log"]["folder"], exist_ok=True)
        self.log = os.path.join(cfg["log"]["folder"],
                                f"{time.strftime('%Y%m%d-%H%M%S')}-{'web' if mode == 'olvaso' else 'web-plain'}.jsonl")
        self.rd = Reader(o["seed"], o["language"], o["max_quiet_ticks"], self.log,
                         settings=dict(mode="web-" + mode, llm=cfg["llm"], bridge=cfg.get("bridge", {})))
        self.llm = llm.make(cfg["llm"])
        self.n = int(cfg.get("bridge", {}).get("candidates", 3))
        self.t0 = time.monotonic()
        self.hist = [dict(role="system", content=SYSTEM_PLAIN)] if mode == "plain" else []
        self.messages = []
        self.timeline = [self._point(None)]
        self.why = None
        self.turn = 0

    def _point(self, who):
        return dict(who=who, read=self.rd.s12.read_state(), state=self.rd.s12.state())

    def say(self, text):
        rd = self.rd
        rd.read(text, "you", round(time.monotonic() - self.t0, 2))
        self.messages.append(dict(who="you", text=text))
        self.timeline.append(self._point("you"))
        self.hist.append(dict(role="user", content=text))
        self.turn += 1
        at = round(time.monotonic() - self.t0, 2)
        try:
            if self.mode == "plain":
                ans = self.llm.chat(self.hist, seed=self.cfg["olvaso"]["seed"])
                rd.note(kind="plain", llm=self.cfg["llm"].get("model"), answer=ans)
                rd.read(ans, "llm", at)
                self.why = None
            else:
                ans, self.why = speak(rd, self.llm, self.hist, at, n=self.n,
                                      seed=self.cfg["olvaso"]["seed"] * 1000 + self.turn * 10,
                                      instructions=self.cfg.get("bridge", {}).get("instructions", "en"),
                                      weights=weights_from(self.cfg.get("bridge")))
        except Exception as ex:
            self.hist.pop()
            self.messages.append(dict(who="error", text=str(ex)))
            return
        self.hist.append(dict(role="assistant", content=ans))
        self.messages.append(dict(who="olvaso" if self.mode == "olvaso" else "llm", text=ans))
        self.timeline.append(self._point("olvaso" if self.mode == "olvaso" else "llm"))

    def snapshot(self):
        e = self.rd.e
        return dict(mode=self.mode, log=os.path.abspath(self.log), model=self.cfg["llm"].get("model"),
                    provider=self.cfg["llm"].get("provider"), dims=DIMS, hu=HU, messages=self.messages,
                    timeline=self.timeline, why=self.why, patterns=len(e.n), age=e.age,
                    words=e.top_words(), came=self.rd.last_came, lang=self.rd.reply_lang)


class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.session = Session(cfg)


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if self.path == "/api/session":
                return self._send(200, app.session.snapshot())
            self._send(404, dict(error="not found"))

        def do_POST(self):
            try:
                b = self._body()
            except ValueError:
                return self._send(400, dict(error="bad json"))
            if self.path == "/api/say":
                text = (b.get("text") or "").strip()
                if not text:
                    return self._send(400, dict(error="empty"))
                with app.lock:
                    app.session.say(text)
                    return self._send(200, app.session.snapshot())
            if self.path == "/api/new":
                with app.lock:
                    app.session = Session(app.cfg, "plain" if b.get("mode") == "plain" else "olvaso")
                    return self._send(200, app.session.snapshot())
            self._send(404, dict(error="not found"))

    return H


def serve(cfg, port=8765, open_browser=True):
    app = App(cfg)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    url = f"http://localhost:{port}"
    print(f"ChatEL web chat: {url}   (Ctrl+C stops it)")
    print(f"log: {os.path.abspath(app.session.log)}")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
