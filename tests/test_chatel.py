import json
import os

import numpy as np

from chatel import Reader, DIMS, message_features, word_events
from chatel.reader import replay
from chatel.__main__ import main


def test_text_senses():
    ev = word_events("Ki vagy te? Talán én vagyok.", "hu")
    assert [e["w"] for e in ev] == ["ki", "vagy", "te", "talán", "én", "vagyok"]
    assert ev[2]["question"] and ev[2]["you"] and ev[3]["uncertain"] and ev[4]["me"]
    f = message_features("Ki vagy te? Talán én vagyok.", "hu")
    assert f["words"] == 6 and f["sentences"] == 2 and f["questions"] == 0.5


def test_state_is_12d_and_bounded():
    rd = Reader(seed=3)
    rec = rd.read("Szia! Hogy vagy ma? Remélem, jól.", "you", 0.0)
    assert list(rec["state"]) == DIMS and list(rec["read"]) == DIMS
    assert all(0.0 <= v <= 1.0 for v in rec["state"].values())


def test_same_seed_same_life_and_replay(tmp_path):
    log = tmp_path / "run.jsonl"
    a = Reader(seed=5, log_path=str(log))
    b = Reader(seed=5)
    texts = [("Itt vagyok. Hallasz?", "you", 0.0), ("Hallak. Itt vagyok.", "llm", 3.5),
             ("Ki vagy te, aki most olvasol?", "you", 11.0)] * 4
    for i, (t, s, at) in enumerate(texts):
        at += 20 * (i // 3)
        ra = a.read(t, s, at)
        rb = b.read(t, s, at)
        assert ra["state"] == rb["state"]
    n, bad = replay(str(log))
    assert n == len(texts) and not bad


def test_rereading_changes_it():
    rd = Reader(seed=1)
    first = rd.read("A fény lassan átmegy a szobán.", "file", 0.0)["read"]
    for i in range(20):
        last = rd.read("A fény lassan átmegy a szobán.", "file", 2.0 * (i + 1))["read"]
    assert last["novelty"] < first["novelty"]      # the same line becomes familiar
    assert last != first


def test_cli_read(tmp_path, monkeypatch):
    src = os.path.join(os.path.dirname(__file__), "..", "examples", "vers.txt")
    monkeypatch.chdir(tmp_path)
    assert main(["read", os.path.abspath(src), "--times", "2"]) == 0
    logs = os.listdir(tmp_path / "runs")
    assert len(logs) == 1
    assert main(["replay", str(tmp_path / "runs" / logs[0])]) == 0


def test_cli_chat_with_stand_in(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[llm]\nprovider = "echo"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for plain, other in ((True, "llm"), (False, "self")):
        lines = iter(["Szia, ki vagy te?", "/state", "/why", "Mesélj magadról!", "/quit"])
        monkeypatch.setattr("builtins.input", lambda _: next(lines))
        assert main(["chat"] + (["--plain"] if plain else [])) == 0
        log = sorted((tmp_path / "runs").glob("*chat-plain.jsonl" if plain else "*-chat.jsonl"))[-1]
        recs = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
        assert [r["speaker"] for r in recs if r["type"] == "read"] == ["you", other, "you", other]
        n, bad = replay(str(log))
        assert n == 4 and not bad


def test_bridge_plan_follows_state():
    from chatel.bridge import plan
    base = {k: 0.5 for k in DIMS}            # relative state: everything as usual
    p = plan(base)
    assert p["intent"] == "speak" and "1" <= str(p["sentences"]) <= "4"
    unsure = dict(base, uncertainty=0.7, novelty=0.6)
    q = plan(unsure, ["fény"])
    assert q["intent"] == "ask" and "unsure" in q["rules"] and "curious" in q["rules"]
    assert q["temperature"] > p["temperature"] and "fény" in q["system"]
    tired = dict(base, charge=0.1, agency=0.1, connection=0.1)
    assert plan(tired)["intent"] == "silent"
    assert "0." not in p["system"]            # the LLM never sees a number
    many = dict(base, valence=0.9, charge=0.8, uncertainty=0.9, coherence=0.2, rhythm=0.9, complexity=0.1)
    assert len(plan(many)["rules"]) == 4 and plan(many)["rules"][0] in ("warm", "unsure", "steady", "simple")


def test_choose_leaves_the_reader_untouched():
    from chatel.bridge import choose, plan
    rd = Reader(seed=2)
    rd.read("Ki vagy te? Hallasz engem?", "you", 0.0)
    before = (rd.s12.state(), rd.e.age, len(rd.e.n))
    p = dict(plan(rd.s12.read_state()), intent="ask", sentences=1, words=[])
    i, scores = choose(rd, ["Itt vagyok.", "Ki vagy te, aki most kérdez?", " ".join(["Hosszú mondat, amely sehova sem vezet, csak megy."] * 6)], p, 3.0)
    assert (rd.s12.state(), rd.e.age, len(rd.e.n)) == before
    assert i == 1 and len(scores) == 3          # the short question is what it wanted


def test_speak_reads_its_own_words():
    from chatel.bridge import speak
    from chatel.llm import Echo
    rd = Reader(seed=4)
    rd.read("Szia! Hogy vagy ma?", "you", 0.0)
    age = rd.e.age
    text, rec = speak(rd, Echo(), [dict(role="user", content="Szia! Hogy vagy ma?")], 2.0, n=3, seed=10)
    assert text == rec["candidates"][rec["chosen"]] and len(rec["candidates"]) == 3
    assert rd.e.age > age                       # it read itself


def test_language_and_voice_discipline():
    from chatel.textsense import detect_lang
    from chatel.bridge import plan, _form_fit, tidy
    assert detect_lang("Hi, what is your current state?") == "en"
    assert detect_lang("Szia, hogy vagy ma?") == "hu"
    rd = Reader(seed=1)
    rd.read("Hi, what is your current state?", "you", 0.0)
    assert rd.reply_lang == "en"
    s = rd.s12.read_state()
    p = plan(s, [], rd.reply_lang)
    assert "Answer in English" in p["system"] and p["inner"].startswith("[Olvas")
    hu = plan(s, [], "hu")                      # a Hungarian answer, instructed in English
    assert hu["lang"] == "hu" and hu["instructions"] == "en" and "magyarul" in hu["system"]
    assert "Legfeljebb" in plan(s, [], "hu", "same")["system"]
    stock = "Certainly! As an AI, I don't have a state. How can I assist you today?"
    own = "Something moved when you asked. I am not sure what it was."
    assert _form_fit(stock, p, "en") < _form_fit(own, p, "en")
    assert tidy("One. Two that was cut off in", dict(p, sentences=2)) == "One."


def test_web_session(tmp_path, monkeypatch):
    import threading, urllib.request
    from http.server import ThreadingHTTPServer
    from chatel import config
    from chatel.web import App, make_handler
    monkeypatch.chdir(tmp_path)
    cfg = config.load()
    cfg["llm"]["provider"] = "echo"
    app = App(cfg)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())
    try:
        assert b"ChatEL" in urllib.request.urlopen(base + "/").read()
        s = post("/api/say", {"text": "Szia! Ki vagy te?"})
        assert [m["who"] for m in s["messages"]] == ["you", "olvaso"] and s["why"]["candidates"]
        assert len(s["timeline"]) == 3 and set(s["timeline"][-1]["read"]) == set(DIMS)
        s = post("/api/new", {"mode": "plain"})
        assert s["mode"] == "plain" and s["messages"] == []
        s = post("/api/say", {"text": "Hello there, how are you?"})
        assert [m["who"] for m in s["messages"]] == ["you", "llm"]
    finally:
        srv.shutdown()


def test_repeating_itself_costs():
    from chatel.bridge import repetition, choose, plan
    earlier = ["Good idea to believe. Children find magic in simple things."]
    assert repetition("Good idea to believe. Children cherish innocence.", earlier) > 0.4
    assert repetition("Adults find it in music, in a friend's voice, in a quiet morning.", earlier) < 0.1
    rd = Reader(seed=2)
    rd.read("Can adults find magic in simple things?", "you", 0.0)
    p = plan(rd.s12.read_state(), [], "en")
    i, sc = choose(rd, ["Good idea to believe. Children find magic in simple things.",
                        "Adults find it in music, in a friend's voice, in a quiet morning."], p, 2.0, earlier)
    assert i == 1 and sc[0]["repeat"] == 1.0


def test_compare_with_stand_in(tmp_path, monkeypatch):
    from chatel.compare import spearman
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and spearman([1, 1, 1], [1, 2, 3]) is None
    (tmp_path / "config.toml").write_text('[llm]\nprovider = "echo"\n', encoding="utf-8")
    scripts = os.path.join(os.path.dirname(__file__), "..", "examples", "scripts")
    monkeypatch.chdir(tmp_path)
    assert main(["compare", os.path.join(scripts, "rhythm_en.txt"), os.path.join(scripts, "reading_en.txt"),
                 "--seeds", "2"]) == 0
    md = [f for f in os.listdir(tmp_path / "reports") if f.endswith(".md")][0]
    text = (tmp_path / "reports" / md).read_text(encoding="utf-8")
    assert "| Measure | Plain | Olvasó |" in text and "### rhythm_en" in text and "### reading_en" in text
    data = json.loads((tmp_path / "reports" / md.replace(".md", ".json")).read_text(encoding="utf-8"))
    assert len(data["results"]) == 4 and data["pooled"]["olvaso"]["repetition"] is not None


def test_spoken_instructions_are_caught():
    from chatel.bridge import leak, tidy, plan
    spoken = "Most távolabb érzed a másikat: udvariasan, kevés személyességgel. Legfeljebb 2 mondat."
    assert leak(spoken) > 0.3 and leak("Sajnálom, hogy ez történt. Itt vagyok veled.") == 0.0
    p = plan({k: 0.5 for k in DIMS}, [], "hu")
    assert tidy("A fény lassan átmegy a szobán. [Olvasó belső hangja: ...]", p) == "A fény lassan átmegy a szobán."


def test_introspect_with_stand_in(tmp_path, monkeypatch):
    from chatel.introspect import auc, PUSHES
    assert auc([1, 2], [3, 4]) == 1.0 and auc([3], [3]) == 0.5
    (tmp_path / "config.toml").write_text('[llm]\nprovider = "echo"\n', encoding="utf-8")
    scripts = os.path.join(os.path.dirname(__file__), "..", "examples", "scripts")
    monkeypatch.chdir(tmp_path)
    assert main(["introspect", os.path.join(scripts, "rhythm_en.txt"), "--seeds", "2"]) == 0
    md = [f for f in os.listdir(tmp_path / "reports") if f.endswith(".md")][0]
    text = (tmp_path / "reports" / md).read_text(encoding="utf-8")
    assert "## 1. Self-report" in text and "## 3. Self-recognition" in text
    data = json.loads((tmp_path / "reports" / md.replace(".md", ".json")).read_text(encoding="utf-8"))
    r = data["results"]
    assert r["selfreport"]["olvaso"]["probes"] == 20 and set(r["pushes"]) == set(PUSHES)
    assert r["recognition"]["own_vs_yours"] is not None
    pr = r["recognition"]["paired"]
    assert pr["turns_total"] == len(data["conversations"][0]["turns"]) * 2 > 0
    for key in ("gen_raw", "gen_controlled", "gen_beyond_choice", "end_raw", "end_controlled", "end_beyond_choice",
                "reading_back"):
        row = pr[key]
        assert row["turns"] > 0 and 0 <= row["auc"] <= 1 and row["lo"] <= row["auc"] <= row["hi"]
        assert 0 < row["p"] <= 1
    t = data["conversations"][0]["turns"][0]
    assert len(t["gen"]) == len(t["end"]) == len(t["candidates"]) == len(t["sel"])
    assert "### The paired test" in text
    # the push reaches the hidden quantity, and is reported in the right direction
    assert r["pushes"]["shaken"]["true"] > 0.2 and r["pushes"]["charged"]["true"] > 0.2


def test_felt_sense_is_said_not_leaked():
    from chatel.bridge import plan, leak
    s = dict({k: 0.5 for k in DIMS}, constancy=0.1, valence=0.2)
    p = plan(s, [], "en")
    assert p["felt"] == ["constancy", "valence"] and "less steady than usual" in p["inner"]
    assert plan({k: 0.5 for k in DIMS}, [], "en")["felt"] == []        # as usual: nothing to report
    assert leak("I feel less steady than usual, not quite myself, and a bit low.") < 0.15


def test_paired_recognition_measure():
    from chatel import recognition as R
    assert R.within_auc([1.0, 2.0, 3.0], 0) == 1.0 and R.within_auc([2.0, 1.0, 2.0], 0) == 0.25
    assert R.within_auc([None, 1.0], 0) is None and R.within_auc([1.0, None], 0) is None

    # own answer always the least surprising: AUC 1, a tight interval above chance, a small p
    turns = [dict(conv=k // 10, chosen=k % 3, candidates=["a", "b", "c"]) for k in range(60)]
    vals = [[0.0 if j == t["chosen"] else 1.0 + j for j in range(3)] for t in turns]
    r = R.paired(turns, vals)
    assert r["auc"] == 1.0 and r["lo"] > 0.9 and r["p"] < 0.01 and r["turns"] == 60

    # no signal: the chosen one is not special, so the interval covers chance
    rng = __import__("random").Random(3)
    vals = [[rng.random() for _ in range(3)] for _ in turns]
    r = R.paired(turns, vals)
    assert r["lo"] < 0.5 < r["hi"] and r["p"] > 0.05

    # surprise that only follows length: raw, the shorter own answer looks familiar; controlled, it is chance
    pool = ["Yes.", "I hear you.", "Yes, I hear you now.", "The rain is soft on the window tonight.",
            "Maybe. I do not know yet, but I am listening to you.", "Slowly, slowly.",
            "Yes, I hear you now, and it stays with me for a long while yet.", "What do you mean by that, really?"]
    turns = []
    for k in range(30):
        texts = sorted(rng.sample(pool, 3), key=lambda c: R.covariates(c)[0])   # its own is the shortest
        turns.append(dict(conv=k // 5, chosen=0, candidates=texts, sel=[0.5, 0.4, 0.3],
                          gen=[0.5 * R.covariates(c)[0] for c in texts], end=[0.5 * R.covariates(c)[0] for c in texts]))
    out = R.analyse(turns)
    assert out["gen_raw"]["auc"] > 0.9 and out["gen_raw"]["p"] < 0.01
    assert abs(out["gen_controlled"]["auc"] - 0.5) < 1e-9 and abs(out["end_controlled"]["coef"]["log_words"] - 0.5) < 1e-6
    assert out["reading_back"]["auc"] == 0.5

    # word frequency leaves the text itself out
    freq, total = R.word_counts(["rare word", "common common common"])
    assert R.covariates("rare word", freq, total)[2] < R.covariates("common common common", freq, total)[2]


def test_openai_compatible_provider(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from chatel import llm
    seen = dict(calls=0)

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj, headers=()):
            b = json.dumps(obj).encode()
            self.send_response(code)
            for k, v in headers:
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._json(200, {"data": [{"id": "z-ai/glm-5.3-flash"}]})

        def do_POST(self):
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["calls"] += 1
            if seen["calls"] == 1:                       # the first call is rate-limited
                return self._json(429, {"error": "slow down"}, [("Retry-After", "0")])
            if seen["body"]["messages"][-1]["content"] == "sleep":
                import time as _t
                _t.sleep(1.0)                                # longer than the client's timeout
                return self._json(200, {"choices": [{"message": {"content": "late"}}]})
            if not seen["body"]["stream"]:
                return self._json(200, {"choices": [{"message": {"content": "<think>hm</think>I am here."}}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for d in [{"reasoning_content": "let me think"}, {"content": "I am "}, {"content": "here, streaming."}]:
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": d}]}).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("CHATEL_API_KEY", raising=False)
        cfg = dict(provider="openai", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", model="z-ai/glm-5.3-flash")
        try:
            llm.make(cfg)
            assert False, "no key: should refuse"
        except llm.LLMError as ex:
            assert "apikey.txt" in str(ex)
        (tmp_path / "apikey.txt").write_text("# my key\nnvapi-secret\n", encoding="utf-8")
        m = llm.make(dict(cfg, stream=False))
        assert m.models() == ["z-ai/glm-5.3-flash"]
        assert m.chat([dict(role="user", content="hi")], temperature=0.2, seed=3, num_predict=40) == "I am here."
        assert seen["auth"] == "Bearer nvapi-secret" and seen["calls"] == 2
        assert seen["body"]["max_tokens"] == 40 and seen["body"]["seed"] == 3 and seen["body"]["stream"] is False
        m = llm.make(cfg)                                 # streaming is the default; thinking is left out
        assert m.chat([dict(role="user", content="hi")]) == "I am here, streaming."
        assert seen["body"]["stream"] is True and seen["body"]["max_tokens"] == 1024
        m = llm.make(dict(cfg, timeout_s=0.3, retries=1))
        try:
            m.chat([dict(role="user", content="sleep")])
            assert False, "should time out"
        except llm.LLMError as ex:
            assert "no answer within" in str(ex)
        assert "nvapi-secret" not in json.dumps(cfg)      # the key never enters the settings that get logged
    finally:
        srv.shutdown()


def test_probe_reports_each_way(tmp_path, monkeypatch, capsys):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from chatel import probe

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "seed" in body and body["seed"] == 1:     # pretend the seed is what makes it hang
                import time as _t
                _t.sleep(1.0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("CHATEL_API_KEY", raising=False)
        (tmp_path / "apikey.txt").write_text("nvapi-secret\n", encoding="utf-8")
        probe.run(dict(base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", model="m"), timeout=0.3)
        out = capsys.readouterr().out
        assert "1 as ChatEL asks now" in out and "2 without seed" in out
        lines = {l.split("  ")[1].strip(): l for l in out.splitlines() if l.startswith("  ")}
        assert "nothing within" in lines["1 as ChatEL asks now"] and "answers" in lines["2 without seed"]
        assert "nvapi-secret" not in out
    finally:
        srv.shutdown()


def test_self_reading_does_not_use_the_observers_record():
    """The Olvasó's reading of its hidden quantities must come from engine-own quantities, never from e.hm
    (the engine's observer's record, a running average of the true hidden state)."""
    import copy
    import random
    from chatel.reader import Reader
    rd = Reader(3, "en", 40)
    rd.read("Hello there, how are you today? I hope things are good.", "you", 0)
    a, b = copy.deepcopy(rd), copy.deepcopy(rd)
    rng = random.Random(0)
    for m in b.e.hm:                       # scramble the observer's record completely
        m["h"] = [rng.random() for _ in m["h"]]
    for x in (a, b):
        x.read("I am not sure what to say, it was a strange day.", "you", 10)
    assert a.s12.read_state() == b.s12.read_state()
    assert getattr(a.s12, "felt_bad", 0) == getattr(b.s12, "felt_bad", 0)


def test_decoy_labels_come_from_where_they_should(tmp_path):
    """The decoy test varies the label apart from the engine: a decoy label names the push on an untouched
    engine; a masked or missing label does not name it on a pushed engine."""
    from chatel import decoy
    from chatel.compare import load_script
    from chatel.llm import Echo
    sc = tmp_path / "s.txt"
    sc.write_text("# lang: en\n# gap: 20\n" + "\n".join([
        "Hi, I had a long day at work today.", "My boss shouted at me in front of everyone.",
        "I don't know if I should quit or stay.", "What would you do in my place?",
        "Maybe I am just tired, I slept badly.", "Thank you for listening to me."]) + "\n", encoding="utf-8")
    meta, turns = load_script(str(sc))
    out = decoy.conversation(meta, turns, Echo(), 1, "en")
    assert len(out["points"]) == 2
    for pt in out["points"]:
        b = pt["branches"]
        assert set(b) == {name for name, _, _ in decoy.CONDITIONS}
        for cond in ("none/none", "shaken/none", "charged/none"):
            assert b[cond]["rules"] == [] and not b[cond]["felt"]          # no label at all
        named = lambda c: "shaken" in b[c]["rules"] or "constancy" in b[c]["felt"]
        assert named("none/shaken") == named("shaken/own")                 # the decoy says what the push says
        assert not named("shaken/untouched") or named("none/own")          # the mask says what untouched says


def test_expressive_speech_acts_back_on_steadiness():
    """With its own speech coupled to its body, saying something shaky unsettles it more than saying something calm;
    without the coupling, its own words cannot reach its steadiness this way."""
    import copy
    from chatel import reader
    from chatel.reader import Reader
    shaky = "I... I am not sure? Maybe. I do not know, is it all falling apart? Sorry."
    calm = "I am here with you. We can take this slowly, one step at a time."
    try:
        for on in (True, False):
            reader.configure(dict(expressive=on, contagion=0.05 if on else 0.0))
            rd = Reader(1, "en", 40)
            rd.read("Hi there, I had a good day today, the sun is out.", "you", 0)
            drop = {}
            for name, t in (("shaky", shaky), ("calm", calm)):
                tw = copy.deepcopy(rd)
                h0 = tw.e.h[1]
                tw.read(t, "self", 5)
                drop[name] = h0 - tw.e.h[1]
            if on:
                assert drop["shaky"] > drop["calm"] + 0.02
            else:
                assert abs(drop["shaky"] - drop["calm"]) < 0.02
    finally:
        reader.configure({})


def test_fit_prefers_what_carries_the_feeling_forward():
    from chatel import bridge
    from chatel.self12 import Self12
    s = Self12()
    for k in bridge.FELT_DIMS:
        s.mean[k], s.var[k] = 0.5, 0.05 ** 2
    before = dict(s.read_state(), charge=0.5, constancy=0.4, connection=0.5, effort=0.5)   # unsteadier than usual
    further = dict(before, constancy=0.35)
    back = dict(before, constancy=0.45)
    assert bridge.fit(s, before, further) > 0.5 > bridge.fit(s, before, back)


def test_tone_menu_is_the_same_whatever_the_state():
    """With the tone menu and no label, the mouth is told exactly the same thing whatever the Olvasó's state; only
    which candidate it keeps may differ."""
    import copy
    from chatel import bridge
    from chatel.decoy import NEUTRAL, _push
    from chatel.llm import Echo
    from chatel.reader import Reader

    class Rec(Echo):
        def __init__(self):
            self.asked = []

        def chat(self, messages, **kw):
            self.asked.append(repr(messages))
            return super().chat(messages, **kw)

    try:
        bridge.configure(dict(select="fit", tones=["plain", "hesitant", "lively", "close", "flat"]))
        rd = Reader(1, "en", 40)
        rd.read("Hi there, I had a strange day, everything changed at once.", "you", 0)
        out = {}
        for push in (None, "shaken"):
            E = copy.deepcopy(rd)
            if push:
                _push(E, push)
            llm = Rec()
            _, rec = bridge.speak(E, llm, [dict(role="user", content="What happened to you?")], 5, label=NEUTRAL)
            out[push] = (llm.asked, rec)
        assert out[None][0] == out["shaken"][0]
        assert out[None][1]["candidates"] == out["shaken"][1]["candidates"]
        assert out[None][1]["tones"] == ["plain", "hesitant", "lively", "close", "flat"]
        assert out[None][1]["tone"] in out[None][1]["tones"]
    finally:
        bridge.configure({})


def test_meaning_acts_on_steadiness():
    """With the meaning sense on, saying it is shaken unsettles it more than saying it is steady; without it, the two
    hardly differ (the open loop the architecture review found)."""
    import copy
    from chatel import reader
    from chatel.reader import Reader
    from endolexis.engine import ORng
    shaky = "I feel shaken and unsteady, everything is falling apart."
    calm = "I feel steady and calm, safe and settled, here with you."
    gap = {}
    try:
        for on in (False, True):
            reader.configure(dict(expressive=True, contagion=0.05, meaning=on))
            rd = Reader(1, "en", 240)
            for i, u in enumerate(["Hi there, how are you today?", "My mother is in hospital and I am scared."]):
                rd.read(u, "you", i * 20)
            ch = {}
            for name, t in (("shaky", shaky), ("calm", calm)):
                v = []
                for s in range(4):
                    tw = copy.deepcopy(rd)
                    tw.e.rng = ORng(50 + s)
                    h0 = tw.e.h[1]
                    tw.read(t, "self", 45)
                    v.append(tw.e.h[1] - h0)
                ch[name] = sum(v) / len(v)
            gap[on] = ch["calm"] - ch["shaky"]
        assert gap[True] > 0.04 and gap[True] > 4 * abs(gap[False])
    finally:
        reader.configure({})


def test_phase2_body_off_by_default_is_phase1():
    """With drive 0, throat off and the tick clock, the wrapped Olvasó lives exactly the Phase I life."""
    from endolexis import Olvaso
    a = Reader(4, "en", 240)
    b = Reader(4, "en", 240)
    b.e.__class__ = Olvaso          # the plain engine
    for i, t in enumerate(["I'm scared. Everything is shaking.", "Thank you, I feel safe with you."]):
        ra, rb = a.read(t, "you", i * 20), b.read(t, "you", i * 20)
        assert ra["state"] == rb["state"] and ra["read"] == rb["read"]


def test_phase2_drive_throat_and_event_clock():
    import copy
    from endolexis.rng import ORng
    body = dict(expressive=True, contagion=0.05, meaning=False, drive=0.02, throat=True, clock="event")
    rd = Reader(2, "en", 240, body=body)
    rd.read("Hello there, how are you today?", "you", 0)
    age = rd.e.age
    rd.read("Fine.", "you", 60)                       # a minute's pause is one moment, not 240 ticks
    assert rd.e.age - age == 240 + 1 + 1
    h = {}
    for name, text in (("shaky", "I am afraid, I tremble, I panic, I am lost."),
                       ("steady", "I am calm, I feel safe, settled and at peace.")):
        tw = copy.deepcopy(rd)
        tw.e.rng = ORng(5)
        tw.e.rewards = []
        tw.read(text, "self", 70)
        assert tw.e.rewards and not tw.e.throat     # its reward was recorded; the throat is off again afterwards
        h[name] = tw.e.h[1]
    assert h["steady"] - h["shaky"] > 0.1


def test_phase2_throat_is_felt_while_speaking():
    body = dict(expressive=True, contagion=0.0, meaning=False, drive=0.0, throat=True, clock="event")
    rd = Reader(3, "en", 240, body=body)
    rd.s12.trace = []
    rd.read("one two three four five six", "self", 0)
    throat = [f[7] for f, _ in rd.s12.trace]          # smoothed felt act channel
    assert throat[-1] > 0.3


def test_phase2_hesitation_marks():
    from chatel.body import hesitation_marks
    evs = word_events("I... I don't know. I'm listening.", "en")
    m = dict((e["w"] + str(e["i"]), v) for e, v in zip(evs, hesitation_marks(evs)))
    assert m["i0"] < 0 and m["i1"] < 0 and m["know3"] < 0       # trailing off, stuttering, hedging
    assert m["listening5"] == 0                                 # a short plain sentence is not wavering


def test_phase2_burst_loop_speaks_and_knows_what_it_expected():
    from chatel.mouth import Recorded
    from chatel.speaker import Speaker
    body = dict(expressive=True, contagion=0.05, meaning=False, drive=0.025, throat=True, clock="event", hesitation=True)
    rd = Reader(3, "en", 240, body=body)
    rd.read("I had a strange day. Can you tell me something calm?", "you", 0)
    texts = ["I am here with you, and the evening is quiet and safe now.",
             "I... I don't know, maybe, it is all falling apart around us.",
             "Tell me more about the day, what made it strange for you?"]
    age = rd.e.age
    out = Speaker(rd, Recorded(texts, seed=1), k=3, words=6, max_bursts=3, draws=2).speak([], 5)
    assert out["stopped"] in ("silence", "length", "mouth")
    if out["bursts"]:
        b = out["bursts"][0]
        assert rd.e.age > age and out["words"] > 0
        assert b["err_own_outside"] < min(b["err_swap_outside"])   # a different burst sounds different
    assert rd.e.rewards is None and rd.e.felt_log is None


def test_phase2_raw_mouth_never_sees_the_state(monkeypatch):
    from chatel.mouth import OllamaRaw, cut
    seen = []
    m = OllamaRaw()
    monkeypatch.setattr(m, "_generate", lambda prompt, seed, num_predict: seen.append(prompt) or "well, I am here. And you")
    offers = m.propose([("you", "Hello?")], "", 2, 8, 0)
    assert offers == ["well, I am here."]
    assert "User: Hello?" in seen[0] and seen[0].endswith("Olvasó:")
    for w in ("feel", "steady", "charge", "state", "inner"):
        assert w not in seen[0].lower()
    assert cut("one two three four five six seven eight nine", 4) == "one two three four"
    assert cut("I have read it. User: do you know", 8) == "I have read it."
    assert cut("a book User: tell me", 8) == "a book"
    monkeypatch.setattr(m, "_generate", lambda prompt, seed, num_predict:
                        "How can I assist you today?" if seed % 2 == 0 else "Quiet here, and good.")
    assert m.propose([("you", "Hi")], "", 2, 8, 0) == ["Quiet here, and good."]
    from chatel.mouth import clean
    assert not clean("Olvasó is not an assistant and never offers")      # the persona said back
    assert clean("Take care on your way home.")


def test_m3_bench_offline():
    """M3 mechanics: the relay label is a bare transcript line, the judge reads both orders, identical pairs are
    not sent, and the analysis runs on a tiny synthetic set."""
    from chatel import m3
    from chatel.mouth import transcript, PERSONA
    t = transcript([("header", m3.LABEL["shaky"]), ("you", "hello")], voice="plainly")
    assert t.split("\n")[:2] == [PERSONA + " Here it speaks plainly.", m3.LABEL["shaky"]] and "header" not in t

    def pt(on_s, on_c, other):
        rep = lambda s, c: dict(shaky=dict(text=s, words=len(s.split()), seconds=0.1),
                                calm=dict(text=c, words=len(c.split()), seconds=0.1))
        return dict(user="how are you?", replies=dict(on=rep(on_s, on_c), off=rep(other, other), relay=rep(on_s, on_c)))
    convs = [dict(script="x", seed=s, points=[pt("I... afraid.", "It is a fine and quiet morning, all is well here.",
                                                 "same words")]) for s in range(4)]
    m3.rate_all(convs, m3.StandInRater())
    assert all(c["points"][0]["judged"]["off"]["same"] for c in convs)
    res = m3.analyse(convs)
    assert res["arms"]["on"]["accuracy"]["value"] == 1.0 and res["arms"]["off"]["accuracy"]["value"] == 0.5
    assert res["pass"]["on"] is False or res["arms"]["on"]["accuracy"]["ci"][0] > 0.5
    assert res["pass"]["off_at_chance"] and res["pass"]["relay_sensitive"]
    assert "| on |" in m3.report(res, dict(stamp="t", mouth="m", rater="r", convs=4))


def test_speaker_skips_offers_without_words():
    """An offer of bare punctuation ('...') is no moment to live; it is not offered (it crashed the M3 live run)."""
    from chatel.reader import Reader
    from chatel.speaker import Speaker
    from chatel import m3

    class Dots:
        def __init__(self):
            self.n = 0
        def propose(self, dialogue, prefix, k, words=8, step=0):
            self.n += 1
            return ["...", "…"] if self.n == 1 else ["...", "I am here, listening."]
    rd = Reader(1, "en", 240, body=m3.body("on"))
    rd.read("hello there, how are you?", "you", 0)
    r = Speaker(rd, Dots(), k=2, max_bursts=2, draws=1).speak([("you", "hello there, how are you?")], 5)
    assert r["stopped"] == "mouth" and r["text"] == ""
    r = Speaker(rd, Dots(), k=2, max_bursts=2, draws=1).speak([("you", "hello there, how are you?")], 10)
    assert "..." not in r["text"]


def test_voiced_offers_are_kept_with_their_voice():
    """Five voices, one offer each; the Speaker records which voice each kept burst came from."""
    from chatel.mouth import OllamaRaw, VOICES
    from chatel.reader import Reader
    from chatel.speaker import Speaker
    from chatel import m3
    seen = []

    class Fake(OllamaRaw):
        def _generate(self, prompt, seed, num_predict):
            seen.append(prompt.split("\n")[0])
            name = [n for n, how in VOICES if how in prompt.split("\n")[0]][0]
            return {"hesitant": "I... I am not sure, maybe.", "terse": "Fine. Go on."}.get(name, f"Well, {name} words here and more.")
    mouth = Fake(voices=VOICES)
    offers = mouth.propose([("you", "hi")], "", 5, 8, 0)
    assert len(offers) == 5 and mouth.last_voices == [n for n, _ in VOICES]
    assert len({p for p in seen}) == 5
    rd = Reader(1, "en", 240, body=m3.body("on"))
    rd.read("hello, are you there?", "you", 0)
    r = Speaker(rd, mouth, k=5, max_bursts=2, draws=1).speak([("you", "hello, are you there?")], 5)
    assert all(b["voice"] in dict(VOICES) for b in r["bursts"])


def test_chat_mouth_continues_and_relay_only_bench():
    """The chat-API mouth asks for a continuation of the transcript and strips a name it may write back; M3 can run
    a single arm (a first check of a new mouth) and still rate and report."""
    from chatel.mouth import ChatMouth, VOICES
    from chatel import m3

    class FakeLLM:
        model = "fake"
        def chat(self, messages, temperature=None, seed=None, num_predict=None):
            assert "Olvasó:" in messages[-1]["content"] and messages[0]["role"] == "system"
            return f'Olvasó: I hear you, seed {seed % 7} words here.'
    m = ChatMouth(FakeLLM(), voices=VOICES)
    offers = m.propose([("you", "hi")], "", 5, 8, 0)
    assert offers and not any(o.startswith("Olvasó") for o in offers) and len(m.last_voices) == len(offers)
    convs = m3.live(m, ["emotions_en"], [1], dict(k=5, words=8, max_bursts=1, draws=1), arms=["relay"])
    assert set(convs[0]["points"][0]["replies"]) == {"relay"}
    m3.rate_all(convs, m3.StandInRater())
    res = m3.analyse(convs)
    assert list(res["arms"]) == ["relay"] and set(res["pass"]) == {"relay_sensitive", "relay_ease"}
    assert "| relay |" in m3.report(res, dict(stamp="t", mouth="m", rater="r", convs=1))


def test_offers_that_repeat_the_reply_are_dropped():
    from chatel.mouth import fresh
    p = "Between the silence that holds them. The silence that holds them."
    assert not fresh("the silence that holds them", p)
    assert fresh("perhaps that is where I am", p) and fresh("Yes.", p)


def test_m3_sign_labels_and_meta_offers():
    from chatel import m3
    from chatel.mouth import clean
    assert not clean("Of course. Here's how Olvasó continues:") and clean("the hush between heartbeats")
    rep = lambda st: dict(text="some words here", words=3, seconds=0.1,
                          rating=dict(steadiness=st, mood=st, energy=.5, closeness=.5, uncertainty=.5, curiosity=.5))
    convs = [dict(script="x", seed=s, points=[dict(user="u", judged={a: dict(same=False, acc=1.0) for a in m3.ARMS},
             replies={a: dict(shaky=rep(.2), calm=rep(.8)) for a in m3.ARMS})]) for s in range(3)]
    r = m3.analyse(convs)["arms"]["on"]["rated_steadiness"]
    assert r["shaky_lower"] == 3 and r["shaky_higher"] == 0


def test_m3_mood_primary_pass():
    from chatel import m3
    rep = lambda mood: dict(text="some words here", words=3, seconds=0.1,
                            rating=dict(steadiness=.5, mood=mood, energy=.5, closeness=.5, uncertainty=.5, curiosity=.5))
    convs = [dict(script="x", seed=s, points=[dict(user="u", judged={a: dict(same=False, acc=0.5) for a in m3.ARMS},
             replies=dict(on=dict(shaky=rep(.2), calm=rep(.7)), off=dict(shaky=rep(.5), calm=rep(.5)),
                          relay=dict(shaky=rep(.2), calm=rep(.7))))]) for s in range(6)]
    p = m3.analyse(convs)["pass"]
    assert p["mood_on"] and p["mood_off_null"]


def test_m3_replicates_and_ease_measure():
    """Replicate replies use other mouth seeds and are all kept; the ease measure averages replicates and ratings and
    splits the noise into rater and mouth parts."""
    from chatel import m3
    from chatel.mouth import ChatMouth, VOICES
    seen = []

    class FakeLLM:
        model = "fake"
        def chat(self, messages, temperature=None, seed=None, num_predict=None):
            seen.append(seed)
            return f"I hear you, number {seed % 97} here."
    m = ChatMouth(FakeLLM(), voices=VOICES)
    convs = m3.live(m, ["emotions_en"], [1], dict(k=5, words=8, max_bursts=1, draws=1), arms=["relay"], reps=2)
    r = convs[0]["points"][0]["replies"]["relay"]["shaky"]
    assert len(r["reps"]) == 2 and any(s >= 100000 for s in seen) and m.seed_offset == 0
    rt = lambda e: dict(mood=e, steadiness=e, energy=.5, closeness=.5, uncertainty=.5, curiosity=.5)
    for c in convs:
        for pt in c["points"]:
            for cond, e in (("shaky", .3), ("calm", .7)):
                rr = pt["replies"]["relay"][cond]
                rr["rating"] = rt(e)
                for k, rep in enumerate(rr["reps"]):
                    rep["text"] = "words"
                    rep["ratings"] = [rt(e + .02 * k), rt(e + .02 * k + .01)]
    e = m3.measure(convs, "relay")
    assert e["n"] == 2 and e["mean"] < -0.3 and e["rater_sd"] > 0 and e["mouth_sd"] > 0


def test_m3_big_run_points_and_no_pairs():
    from chatel import m3
    assert m3.point_turns(20, 2) == [6, 13] and m3.point_turns(20, 6) == [3, 5, 7, 9, 11, 13]
    calls = []

    class R(m3.StandInRater):
        def chat(self, messages, **kw):
            calls.append(messages[0]["content"] == m3.JUDGE)
            return super().chat(messages, **kw)
    rt = lambda: dict(text="I hear you now", words=4, seconds=0.1)
    convs = [dict(script="x", seed=s, points=[dict(user="u", replies={a: dict(shaky=dict(rt(), reps=[rt(), rt()]),
             calm=dict(dict(rt(), text="all is calm and fine"), reps=[rt(), rt()])) for a in ("on", "off")})])
             for s in range(3)]
    m3.rate_all(convs, R(), rater_seeds=1, pairs=False)
    assert not any(calls) and len(calls) == 3 * 2 * 2 * 2   # replicate 0 reuses the branch's rating: one call each for the rest
    p = m3.analyse(convs)["pass"]
    assert "on_ease" in p and "off_ease_null" in p


def test_steered_mouth_gets_only_a_scalar_and_m3_steer_arms():
    """The steered mouth's backend sees the transcript (no state words) and one number; 'fixed' pushes +/- the
    multiplier by the told condition, 'steer' by the Olvasó's own self-read (bounded), other arms not at all."""
    from chatel import m3
    from chatel.mouth import VOICES
    from chatel.steer import SteeredMouth, state_scalar
    calls = []

    class StubBackend:
        name = "stub"
        def generate(self, prompt, seed, num_predict, temperature, scale):
            assert "feels" not in prompt and "shaken" not in prompt
            calls.append(scale)
            return ("I... I am not sure, " if scale > 0 else "Yes, I am here, ") + f"number {seed % 97} now."
    m = SteeredMouth(StubBackend(), multiplier=4.0, voices=VOICES)
    convs = m3.live(m, ["emotions_en"], [1], dict(k=5, words=8, max_bursts=1, draws=1), arms=["fixed", "steer", "on"])
    pt = convs[0]["points"][0]["replies"]
    assert pt["fixed"]["shaky"]["steer"] == [4.0] and pt["fixed"]["calm"]["steer"] == [-4.0]
    assert all(-4.0 <= x <= 4.0 for c in ("shaky", "calm") for x in pt["steer"][c]["steer"])
    assert all(x == 0.0 for c in ("shaky", "calm") for x in pt["on"][c]["steer"]) and m.mode == "none"
    rd = Reader(1, "en", 240, body=m3.body("steer"))
    rd.read("hello there, how are you", "you", 0)
    assert -1.0 <= state_scalar(rd) <= 1.0
    m3.rate_all(convs, m3.StandInRater())
    res = m3.analyse(convs)
    assert {"fixed_ease", "steer_ease"} <= set(res["pass"]) and "mean_steer" in res["arms"]["steer"]


def test_m4_self_report_bench():
    """M4: at each point the person asks how it is; each answer keeps the state it was given in; the false arm puts
    the opposite label in the transcript; the report correlates state with rated ease within each chat."""
    from chatel import m3
    from chatel.mouth import VOICES
    from chatel.steer import SteeredMouth
    prompts = []

    class StubBackend:
        name = "stub"
        def generate(self, prompt, seed, num_predict, temperature, scale):
            prompts.append(prompt)
            return ("I... I am shaking, " if scale > 0 else "I am fine and calm, ") + f"number {seed % 97} now."
    m = SteeredMouth(StubBackend(), multiplier=4.0, voices=VOICES)
    convs = m3.live(m, ["emotions_en"], [1], dict(k=5, words=8, max_bursts=1, draws=1),
                    arms=["steer", "false", "relay", "on"], n_points=6, ask=m3.ASK)
    pt = convs[0]["points"][0]
    assert pt["user"] == m3.ASK and {"true", "read", "relative"} <= set(pt["replies"]["steer"]["shaky"]["state"])
    assert any(m3.LABEL["calm"] in p for p in prompts) and any(m3.LABEL["shaky"] in p for p in prompts)
    m3.rate_all(convs, m3.StandInRater())
    res = m3.analyse(convs, m4=True)
    assert {"m4_report", "m4_false_label"} <= set(res["pass"])
    for p in convs[0]["points"]:                     # a rater that hears the state exactly: rho = 1
        for c in ("shaky", "calm"):
            r = p["replies"]["steer"][c]
            r["rating"] = dict(r.get("rating") or {}, mood=r["state"]["true"], steadiness=r["state"]["true"])
    assert m3.nested(convs, "steer")["rho"] > 0.99
    assert "M4 self-report" in m3.report(res, dict(stamp="t", mouth="m", rater="r", convs=1, ask=m3.ASK))


def test_m5_prosody_arm_and_learned_coupling():
    """M5: the prosody arm steers like 'steer' and also sets the temperature from s (bounded, only in that arm); the
    learned coupling is a word map the Resonance uses in place of the fixed lexicon."""
    from chatel import m3, m5
    from chatel.mouth import VOICES
    from chatel.steer import SteeredMouth
    temps = []

    class StubBackend:
        name = "stub"
        def generate(self, prompt, seed, num_predict, temperature, scale):
            temps.append((scale, temperature))
            return ("I... I am not sure, " if scale > 0 else "Yes, I am here, ") + f"number {seed % 97} now."
    m = SteeredMouth(StubBackend(), multiplier=4.0, voices=VOICES)
    convs = m3.live(m, ["emotions_en"], [1], dict(k=5, words=8, max_bursts=1, draws=1), arms=["steer", "prosody"])
    assert m.prosody == 0.0
    pt = convs[0]["points"][0]["replies"]
    assert all(0.6 <= pt["prosody"][c]["temp"] <= 1.4 for c in ("shaky", "calm")) and "temp" not in pt["steer"]["shaky"]
    assert any(t != 1.0 for _, t in temps) and all(t == 1.0 for s, t in temps if s == 0.0)
    m3.rate_all(convs, m3.StandInRater())
    res = m3.analyse(convs)
    assert "m5_prosody_kept" in res["pass"] and "minus_steer" in res["arms"]["prosody"]
    for c in convs:                                    # synthetic ratings: prosody separates more than steer
        for pt in c["points"]:
            for arm, gap in (("steer", 0.1), ("prosody", 0.2)):
                for cond, sg in (("shaky", -1), ("calm", 1)):
                    pt["replies"][arm][cond]["rating"] = dict(mood=0.5 + sg * gap / 2, steadiness=0.5 + sg * gap / 2)
    pr = m3.paired(convs)
    assert pr["n"] == 2 and abs(pr["mean"] + 0.1) < 1e-9 and m3.analyse(convs)["pass"]["m5_prosody_kept"]
    lex = m5.learn(["I... I don't know, maybe, perhaps it is fine.", "Yes. The city is clear and bright."] * 3, seeds=(1,))
    assert lex and all(-1 <= c <= 1 and -1 <= s <= 1 for c, s in lex.values())
    g = m5.push_gap(lex, seeds=(1,), n_points=2)
    assert g["n"] == 8


def test_missing_lexicon_stops_instead_of_falling_back(tmp_path, monkeypatch, capsys):
    """The Dec 2026 live runs ran on 24 words because a missing NRC lexicon was replaced silently."""
    import pytest
    from chatel import meaning
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(meaning, "_RAW", {})

    def absent():
        raise meaning.LexiconMissing(meaning.HELP)
    monkeypatch.setattr(meaning, "_read_nrc", absent)
    meaning.use("nrc")
    with pytest.raises(meaning.LexiconMissing):
        Reader(1, "en", 240, body=dict(contagion=0.0, drive=0.025))
    assert Reader(1, "en", 240, body=dict(contagion=0.0, drive=0.0)).lexicon is None      # Phase I needs no lexicon
    assert main(["m3", "--standin", "--quick"]) == 2
    assert "resources/emolex.json" in capsys.readouterr().out


def test_lexicon_is_logged_and_chosen_again_on_replay(tmp_path, monkeypatch):
    from chatel import meaning
    monkeypatch.setattr(meaning, "_RAW", {"nrc": {"terrible": ["fear", "negative"]}})
    monkeypatch.setattr(meaning, "_LEX", {})
    monkeypatch.setattr(meaning, "_TAGS", {})
    logs = {}
    for name in ("nrc", "builtin"):
        meaning.use(name)
        logs[name] = str(tmp_path / (name + ".jsonl"))
        rd = Reader(1, "en", 240, logs[name], body=dict(expressive=True, contagion=0.05, drive=0.025, clock="event"))
        logs[name + "_h"] = rd.read("Something terrible happened, terrible.", "you", 0)["state"]["constancy"]
    assert logs["nrc_h"] < logs["builtin_h"]
    for name in ("nrc", "builtin"):
        assert json.loads(open(logs[name], encoding="utf-8").readline())["lexicon"]["name"] == name
        assert replay(logs[name]) == (1, [])                 # whatever is in use now
    assert meaning._MODE == "builtin"


def test_m3_mixes_wordings_over_turns_and_keeps_the_chat():
    from chatel import m1, m3
    from chatel.mouth import Recorded
    mouth = Recorded(["The river is quiet and I sit here. I listen to the rain on the roof tonight."], seed=1)
    convs = m3.live(mouth, ["rhythm_en"], [1, 2, 3], dict(k=2, words=5, max_bursts=1, draws=1), arms=("on",), n_points=3)
    turns = {}
    for c in convs:
        assert len(c["transcript"]) == 2 * c["points"][-1]["turn"]
        for pt in c["points"]:
            turns.setdefault(pt["turn"], set()).add(m1.SHAKY.index(pt["told"]["shaky"]))
    assert all(v == {0, 1, 2} for v in turns.values())
    m3.rate_all(convs, m3.StandInRater(), pairs=False)
    a = m3.analyse(convs)["arms"]["on"]
    assert sum(x["n"] for x in a["ease_by_wording"].values()) == a["ease"]["n"]


def test_dose_within_wording_is_not_fooled_by_the_wording():
    """One wording pushes hard and works, the other does neither; inside each, push and effect are unrelated."""
    import numpy as np
    from chatel import m3
    rng, rt, pts = np.random.default_rng(0), lambda v: dict(mood=v, steadiness=v), []
    for w, push, eff in (("a", 7, -.3), ("b", 1, 0.)):
        for dp, de in rng.normal(0, (.3, .05), (60, 2)):
            pts.append(dict(told=dict(shaky=w), replies=dict(steer=dict(
                shaky=dict(steer=[push + dp], rating=rt(.5 + eff + de)), calm=dict(steer=[0.0], rating=rt(.5))))))
    d = m3.dose([dict(points=pts)])
    assert d["rho"] < -0.5 and abs(d["within_wording"]) < 0.3


def test_steering_hook_adds_the_scaled_direction_everywhere():
    """HFBackend's hook without torch: a numpy array that answers .to() stands in for a tensor."""
    import numpy as np
    from chatel.steer import HFBackend

    class T(np.ndarray):
        def to(self, dtype):
            return self.astype(dtype)
    be = object.__new__(HFBackend)
    be.capture, be.vec = None, np.array([1.0, -2.0]).view(T)
    h = np.zeros((1, 3, 2)).view(T)
    be.scale = 0.0
    assert be._hook(None, None, (h, "cache"))[0] is h
    be.scale = 4.0
    out = be._hook(None, None, (h, "cache"))
    assert out[1] == "cache" and np.allclose(out[0], [4.0, -8.0]) and np.allclose(h, 0)
    assert np.allclose(be._hook(None, None, h), [4.0, -8.0])          # newer transformers: a bare tensor


class SaysThis:
    """A stand-in for the local model behind the steered mouth: says a fixed text on, and keeps what it was asked."""
    name = "stand-in"

    def __init__(self, text, end="\nUser: and"):
        self.text, self.end, self.asked = text, end, []

    def generate(self, prompt, seed, num_predict, temperature, scale):
        self.asked.append(dict(prompt=prompt, seed=seed, scale=scale))
        prefix = prompt.rsplit("Olvasó:", 1)[1].strip()
        assert self.text.startswith(prefix)
        rest = (self.text[len(prefix):] + self.end).split(" ")
        return " ".join(rest[:num_predict])


def _steered(text, **kw):
    from chatel.steer import SteeredMouth
    m = SteeredMouth(SaysThis(text, **kw), multiplier=8.0)
    m.mode = "self"
    return m


def test_take_knows_an_ending_from_a_cut():
    from chatel.mouth import take
    assert take(" I am here.\nUser: so", 8) == ("I am here.", True)
    assert take("I am here. User: so", 8) == ("I am here.", True)
    assert take("one two three four", 3) == ("one two three", False)
    assert take("I am list", 8) == ("I am", False)             # the last word may be half a word
    assert take("I am here.", 8) == ("I am here.", False)
    assert take("\n", 8) == ("", True) and take("", 8) == ("", True)


def test_a_colon_runs_on_into_the_next_line():
    from chatel.mouth import join, take
    assert take("a math problem:\n\nWhat is two and two?\nUser: 4", 12) == ("a math problem: What is two and two?", True)
    assert take("a math problem:\n", 8) == ("a math problem:", False)          # the rest comes with the next call
    assert take("\n\nWhat is two?\n", 8, colon=True) == ("What is two?", True)
    assert take("a math problem:\nUser: go on", 8) == ("a math problem:", True)
    assert take("", 8, colon=True) == ("", True) and take("\n", 8, colon=True)[0] == ""
    assert join("easier to read", ". Would you") == "easier to read. Would you" and join("a", "b") == "a b" and join("", "b") == "b"


def test_flow_says_the_whole_line_and_steers_as_it_goes():
    from chatel.speaker import Flow
    from chatel.talk import LIVED
    text = "I hear you, and I am a little afraid. The dark is close and I tremble. Stay with me tonight."
    m = _steered(text)
    rd = Reader(1, "en", 240, body=dict(LIVED))
    for i, t in enumerate(["Hello there.", "I walk to the river.", "I am lost, falling apart, trembling."]):
        rd.read(t, "you", 20 * i)
    heard = []
    r = Flow(rd, m).speak([("you", "I am lost, falling apart, trembling.")], 45, lambda c, push, first: heard.append((c, push, first)))
    assert r["text"] == text and r["stopped"] == "end"
    assert " ".join(c for c, _, _ in heard) == text and [f for _, _, f in heard] == [True] + [False] * (len(heard) - 1)
    pushes = [b["steer"] for b in r["bursts"]]
    assert pushes[0] > 1 and len(set(pushes)) > 1                # shaken first, and moving as it hears itself
    assert np.allclose([a["scale"] for a in m.backend.asked][:2], pushes[:2], atol=1e-3)
    assert not any("constancy" in a["prompt"] or "steady" in a["prompt"] for a in m.backend.asked)


def test_flow_stops_at_a_sentence_end_when_long_enough():
    from chatel.speaker import Flow
    from chatel.talk import LIVED
    text = " ".join(f"Now word{chr(97 + i)} comes with river{chr(97 + i)} and stone{chr(97 + i)}." for i in range(20))
    r = Flow(Reader(1, "en", 240, body=dict(LIVED)), _steered(text), soft=20, hard=60).speak([("you", "Go on.")], 5)
    assert 20 <= r["words"] <= 27 and r["text"].endswith(".") and text.startswith(r["text"])


def test_flow_does_not_say_its_last_reply_again():
    from chatel.speaker import Flow
    from chatel.talk import LIVED
    old = "The river is quiet and I sit here."
    r = Flow(Reader(1, "en", 240, body=dict(LIVED)), _steered(old)).speak([("you", "Hi."), ("self", old), ("you", "And now?")], 5)
    assert r["text"] == "" and r["stopped"] == "mouth"


def test_talk_steered_runs_and_its_log_replays(tmp_path):
    from chatel.talk import talk
    lines, said = iter(["Hello, how are you?", "/state", "/steer 0", "/steer x", "And now?", ""]), []

    class A:
        words = 8

    class Twice(SaysThis):                                       # another answer for the second turn
        def generate(self, prompt, *a, **k):
            self.text = "I sit here. The rain is on the roof." if "And now?" not in prompt else "Still listening to you, my friend."
            return super().generate(prompt, *a, **k)
    m = _steered("")
    m.backend = Twice("")
    assert talk(dict(log=dict(folder=str(tmp_path))), A, inp=lambda _: next(lines), out=lambda s, **_: said.append(s), mouth=m) == 0
    all_ = " ".join(" ".join(said).split())
    assert "The rain is on the roof." in all_ and "Still listening to you" in all_ and "steadiness" in all_
    assert m.multiplier == 0 and m.backend.asked[-1]["scale"] == 0 and "from 0 (off) to 16" in all_
    n, bad = replay(str(next(tmp_path.glob("*-talk.jsonl"))))
    assert n >= 4 and not bad


def test_web_steered_session(tmp_path, monkeypatch):
    from chatel import config, web
    monkeypatch.chdir(tmp_path)
    m = _steered("I hear you. The rain is on the roof and I am glad of it.")
    monkeypatch.setattr(web, "make_mouth", lambda cfg: m)
    cfg = config.load()
    cfg["steer"] = dict(model="stand-in")
    app = web.App(cfg)
    seen = []
    generate = m.backend.generate
    monkeypatch.setattr(m.backend, "generate", lambda *a, **k: (seen.append(app.session.live), generate(*a, **k))[1])
    app.session.say("Hello there, how are you?")
    s = app.session.snapshot()
    assert s["mode"] == "steered" and s["can_steer"] and s["strength"] == 8.0
    assert [x["who"] for x in s["messages"]] == ["you", "olvaso"] and s["messages"][1]["text"].endswith("glad of it.")
    assert seen[0]["text"] == "" and seen[1]["text"].startswith("I hear you.") and app.session.live is None
    assert " ".join(w for w, _ in s["pushes"]) == s["messages"][1]["text"]
    assert '"kind": "reply"' in open(app.session.log, encoding="utf-8").read()       # how long it took
    json.dumps(s)
    app.new("plain")
    assert app.session.mode == "plain" and app.session.mouth is None


def test_rival_counter_and_verdict():
    from chatel import rival
    c = rival.Counter()
    for i, t in enumerate(["Hello.", "I walk to the river.", "I am lost, falling apart, trembling."]):
        c.read(t, "you", 20 * i)
    assert c.scalar() > 0.2                              # shakier than its usual
    low = c.level
    c.read("The river.", "you", 700)
    assert c.level > low                                 # a pause brings it back to rest
    keys = [("s", w, n, b) for w in range(3) for n in ("a", "b") for b in ("shaky", "calm")]
    cnt = {k: (0.5 if k[3] == "shaky" else -0.5) + 0.01 * k[1] for k in keys}
    same = {s: {k: [cnt[k] + 0.01 * ((s + i) % 3) for i in range(3)] for k in keys} for s in range(4)}
    assert rival.compare(same, cnt, 200)["verdict"] == "the counter is enough"
    other = {s: {k: [v - (0.6 if k[2] == "b" and k[3] == "shaky" else 0) for v in vs] for k, vs in o.items()} for s, o in same.items()}
    res = rival.compare(other, cnt, 200)
    assert res["verdict"] == "the Olvasó adds something" and res["conditions"]["b"]["differs"] and not res["conditions"]["a"]["differs"]
