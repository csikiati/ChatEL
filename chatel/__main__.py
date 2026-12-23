"""ChatEL from the command line.

  python -m chatel check                 is Ollama there, and the model?
  python -m chatel read FILE [--times 3] the Olvasó reads a text file, line by line, several times over
  python -m chatel chat                  a chat in the terminal: the Olvasó speaks, the LLM is its mouth
  python -m chatel chat --plain          the baseline: the LLM answers plainly, the Olvasó only listens
  python -m chatel web                   the web chat, with the Olvasó's live state (http://localhost:8765)
  python -m chatel compare [SCRIPTS]     step 4: plain LLM against the Olvasó on the same scripted turns
  python -m chatel introspect            does it show self-aware behaviour? three experiments
  python -m chatel replay LOG            run a log again and check that the same states come out
"""
import argparse
import glob
import json
import os
import sys
import time

from . import config, llm
from .compare import load_script
from .reader import Reader, replay
from .self12 import DIMS, HU


def _bars(state, lang="hu", width=20):
    out = []
    for k in DIMS:
        v = state[k]
        name = HU[k] if lang == "hu" else k
        out.append(f"  {name:<15}{'█' * int(round(v * width)):<{width}} {v:.2f}")
    return "\n".join(out)


def _log_path(cfg, kind):
    return os.path.join(cfg["log"]["folder"], f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}.jsonl")


def cmd_check(cfg, a):
    c = cfg["llm"]
    print(f"LLM: {c['provider']} {c.get('base_url', '')} model {c.get('model')}")
    try:
        m = llm.make(c)
        names = m.models()
    except llm.LLMError as ex:
        print("  not reachable:", ex)
        if c["provider"] == "ollama":
            print("  Is Ollama running? Try: ollama serve   (and: ollama pull " + str(c.get("model")) + ")")
        return 1
    print("  models there:", (", ".join(names[:12]) + (f" … ({len(names)} in all)" if len(names) > 12 else "")) or "none")
    if c["provider"] == "openai" and names and c["model"] not in names:
        print(f"  note: {c['model']} is not in the list; the call below shows whether it works")
    if c["provider"] == "ollama" and c["model"] not in names:
        print(f"  {c['model']} is not pulled yet: ollama pull {c['model']}")
        return 1
    t = time.time()
    try:
        ans = m.chat([dict(role="user", content="Say hello in three words.")], seed=1, num_predict=256)
    except llm.LLMError as ex:
        print(f"  the model did not answer ({time.time() - t:.0f} s):", ex)
        return 1
    if not ans.strip():
        print("  the model answered with nothing (it may spend its tokens thinking): raise max_tokens_floor")
        return 1
    print(f"  answer in {time.time() - t:.1f} s: {ans.strip()[:120]}")
    print("OK")
    return 0


def cmd_read(cfg, a):
    o = cfg["olvaso"]
    with open(a.file, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    path = _log_path(cfg, "read")
    rd = Reader(o["seed"], o["language"], o["max_quiet_ticks"], path, settings=dict(mode="read", file=a.file, times=a.times))
    at = 0.0
    lang = "hu" if o["language"] == "auto" else o["language"]
    for p in range(a.times):
        came = []
        for line in lines:
            rec = rd.read(line, "file", at, note=f"pass {p + 1}")
            came += rec["came"]
            at += a.gap
        print(f"\n— pass {p + 1}: {rec['patterns']} patterns; words that came to it: {', '.join(came) or '(none)'}")
        print(_bars(rec["read"], lang))
        at += a.pause
    print(f"\nlog: {path}")
    return 0


def cmd_replay(cfg, a):
    n, bad = replay(a.log)
    if bad:
        print(f"{len(bad)} differences in {n} messages; first: {bad[0]}")
        return 1
    print(f"same states in all {n} messages")
    return 0


SYSTEM_PLAIN = "You are a helpful assistant. Answer briefly, in the language the user writes in."


def _why(rec, lang):
    if not rec:
        return "  (it has not spoken yet)"
    p = rec["plan"]
    out = [f"  intent: {p['intent']}   rules: {', '.join(p['rules']) or '-'}",
           f"  temperature {p['temperature']}, at most {p['sentences']} sentences, words: {', '.join(p['words']) or '-'}"]
    for i, (c, sc) in enumerate(zip(rec["candidates"], rec["scores"])):
        mark = "→" if i == rec["chosen"] else " "
        out.append(f"  {mark} {sc['score']:.2f} (form {sc['form']:.2f}, shift {sc['shift']:.3f}, "
                   f"distress {sc['distress']:.2f}, repeat {sc.get('repeat', 0):.2f})  {c[:90]}")
    return "\n".join(out)


def cmd_chat(cfg, a):
    from .bridge import speak
    o = cfg["olvaso"]
    lang = "hu" if o["language"] == "auto" else o["language"]
    m = llm.make(cfg["llm"])
    n = int(cfg.get("bridge", {}).get("candidates", 3))
    mode = "chat-plain" if a.plain else "chat"
    path = _log_path(cfg, mode)
    rd = Reader(o["seed"], lang, o["max_quiet_ticks"], path,
                settings=dict(mode=mode, llm=cfg["llm"], bridge=cfg.get("bridge", {})))
    t0 = time.monotonic()
    hist = [dict(role="system", content=SYSTEM_PLAIN)] if a.plain else []
    last = None
    turn = 0
    if a.plain:
        print("ChatEL baseline: the LLM answers plainly, the Olvasó only listens. /state, /quit")
    else:
        print("ChatEL: the Olvasó speaks, through the LLM. /state its state, /why its last choice, /quit")
    print(f"log: {path}\n")
    who = "olvasó> " if not a.plain else "llm> "
    while True:
        try:
            line = input("te> " if lang == "hu" else "you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/q", "/exit"):
            break
        if line == "/state":
            print(_bars(rd.s12.read_state(), lang))
            continue
        if line == "/why":
            print(_why(last, lang))
            continue
        rd.read(line, "you", round(time.monotonic() - t0, 2))
        hist.append(dict(role="user", content=line))
        turn += 1
        at = round(time.monotonic() - t0, 2)
        try:
            if a.plain:
                ans = m.chat(hist, seed=o["seed"])
                rd.note(kind="plain", llm=cfg["llm"].get("model"), answer=ans)
                rec = rd.read(ans, "llm", at)
            else:
                ans, last = speak(rd, m, hist, at, n=n, seed=o["seed"] * 1000 + turn * 10,
                                  instructions=cfg.get("bridge", {}).get("instructions", "en"))
                rec = None
        except (llm.LLMError, RuntimeError) as ex:
            print("  (LLM:", ex, ")")
            hist.pop()
            continue
        hist.append(dict(role="assistant", content=ans))
        print(who + ans)
        lang = rd.reply_lang
        st = rd.s12.read_state()
        top = sorted(st.items(), key=lambda kv: -abs(kv[1] - 0.5))[:3]
        extra = f"   {last['plan']['intent']}" if last and not a.plain else ""
        print("     [" + "  ".join(f"{HU[k] if lang == 'hu' else k} {v:.2f}" for k, v in top) + "]" + extra)
    print(f"\nlog: {path}")
    return 0


def cmd_compare(cfg, a):
    import glob
    from .compare import compare, LABELS, _fmt
    scripts = _scripts(a.scripts)
    if not scripts:
        print("no scripts found")
        return 1
    seeds = [cfg["olvaso"]["seed"] + k for k in range(a.seeds)]
    print(f"{len(scripts)} scripts × {len(seeds)} seeds × 2 arms, model {cfg['llm'].get('model')}")
    t0 = time.time()

    def progress(script, seed, arm, i, n):
        print(f"\r  {script} seed {seed} {arm:<7} turn {i}/{n}   ({time.time() - t0:.0f} s)", end="", flush=True)
    md, pooled = compare(cfg, scripts, seeds, a.out, progress)
    print("\n")
    print(f"{'':58} {'plain':>8} {'olvasó':>8}")
    for key, label, _ in LABELS:
        print(f"{label[:58]:58} {_fmt(pooled['plain'][key]):>8} {_fmt(pooled['olvaso'][key]):>8}")
    print(f"\nreport: {os.path.abspath(md)}")
    return 0


def _scripts(given):
    import glob
    if given:
        return given
    here = "examples/scripts" if os.path.isdir("examples/scripts") else \
        os.path.join(os.path.dirname(__file__), "..", "examples", "scripts")
    return sorted(glob.glob(os.path.join(here, "*.txt")))


def cmd_m3(cfg, a):
    from . import m3, meaning
    from . import llm as llm_mod
    from .mouth import OllamaRaw, Recorded, VOICES
    say = lambda m: print(m, flush=True)
    if a.standin:
        rater = m3.StandInRater()
    else:
        rcfg = config.load(a.rater_config)
        rater = llm_mod.make(rcfg["llm"])
        say(f"rater {rcfg['llm'].get('model')}")
    if a.rate:
        res, path = m3.rate_and_report(a.rate, rater, say)
        print("written to", path)
        return 0
    say(f"lexicon {meaning.info()}")                 # before the model loads: stops here if NRC is not installed
    scripts = ["emotions_en", "philosophy_en", "reading_en", "rhythm_en"]
    s0 = a.first_seed if a.first_seed is not None else cfg["olvaso"]["seed"]
    seeds = [s0 + k for k in range(a.seeds)]
    if a.quick:
        scripts, seeds = scripts[:2], seeds[:1]
    if a.standin:
        texts = [t for f in sorted(glob.glob(os.path.join(m3.m1.SCRIPTS, "*_en.txt")))
                 for t in load_script(f)[1]]
        mouth, mname, rname = Recorded(texts, seed=3), "recorded script lines (stand-in)", "stand-in heuristic"
    else:
        voices = None if a.one_voice else VOICES
        if a.steer_config:
            from . import steer
            scfg = config.load(a.steer_config)["steer"]
            if a.multiplier is not None:
                scfg = dict(scfg, multiplier=a.multiplier)
            mouth = steer.make(scfg, voices, a.temp)
            say(f"steering direction: {mouth.backend.info}")
            mname = f"{scfg.get('model')} (steered at layer {mouth.backend.layer}, multiplier {mouth.multiplier})"
        elif a.mouth_config:
            from .mouth import ChatMouth
            mcfg = config.load(a.mouth_config)["llm"]
            mouth = ChatMouth(llm_mod.make(mcfg), temperature=a.temp, voices=voices)
            mname = f"{mcfg.get('model')} (chat API, continuation)"
        else:
            mouth = OllamaRaw(**dict(cfg["llm"], temperature=a.temp, voices=voices))
            mname = cfg["llm"].get("model")
        mname += f", {'one voice' if a.one_voice else 'five voices'}, temperature {a.temp}"
        rname = rcfg["llm"].get("model")
    say(f"M3: {len(scripts)} scripts × {len(seeds)} seeds, mouth {mname}")
    k = a.k if a.one_voice or a.standin else len(VOICES)
    res, path = m3.run(mouth, rater, scripts, seeds, a.out, dict(k=k, words=a.words, max_bursts=a.bursts, draws=3),
                       dict(mouth=mname, rater=rname), say, arms=[x.strip() for x in a.arms.split(",") if x.strip()],
                       reps=a.reps, rater_seeds=a.rater_seeds, n_points=a.points, pairs=not a.no_pairs,
                       ask=m3.ASK if a.ask else None)
    print("written to", path)
    print(open(path, encoding="utf-8").read())
    return 0


def cmd_steer(cfg, a):
    from . import steer
    scfg = config.load(a.steer_config)["steer"]
    mouth = steer.make(scfg)
    steer.try_out(mouth, [float(x) for x in a.multipliers.split(",")], say=lambda m: print(m, flush=True))
    return 0


def cmd_decoy(cfg, a):
    from .decoy import run_all
    scripts = _scripts(a.scripts)
    seeds = [cfg["olvaso"]["seed"] + k for k in range(a.seeds)]
    if a.quick:
        scripts, seeds = scripts[:2], seeds[:1]
    if not scripts:
        print("no scripts found")
        return 1
    print(f"{len(scripts)} scripts × {len(seeds)} seeds, model {cfg['llm'].get('model')}")
    t0 = time.time()

    def progress(script, seed, i, n):
        print(f"\r  {script} seed {seed} turn {i}   ({time.time() - t0:.0f} s)      ", end="", flush=True)

    def progress_rate(i, n):
        print(f"\r  blind rating {i}/{n}   ({time.time() - t0:.0f} s)                         ", end="", flush=True)
    md, res = run_all(cfg, scripts, seeds, a.out, progress, progress_rate)
    print("\n")
    for p, r in res.items():
        for c in ("both", "label only", "engine only, masked", "engine only, no label"):
            x = r["contrasts"][c + "|reply"]
            print(f"  {p:8s} {c:22s} next reply {x['right']}:{x['wrong']}  p {x['p'] if x['p'] is not None else '–'}")
    print("report:", md)
    return 0


def cmd_introspect(cfg, a):
    from .introspect import run_all
    scripts = _scripts(a.scripts)
    seeds = [cfg["olvaso"]["seed"] + k for k in range(a.seeds)]
    if a.quick:
        scripts, seeds = scripts[:2], seeds[:1]
    if not scripts:
        print("no scripts found")
        return 1
    print(f"{len(scripts)} scripts × {len(seeds)} seeds, model {cfg['llm'].get('model')}")
    t0 = time.time()

    def progress(script, seed, arm, i, n):
        print(f"\r  {script} seed {seed} {arm:<7} turn {i}/{n}   ({time.time() - t0:.0f} s)      ", end="", flush=True)

    def progress_rate(i, n):
        print(f"\r  blind rating {i}/{n}   ({time.time() - t0:.0f} s)                         ", end="", flush=True)
    md, res = run_all(cfg, scripts, seeds, a.out, progress, progress_rate)
    sr, rc = res["selfreport"], res["recognition"]
    f = lambda v: "–" if v is None else f"{v:.2f}"
    print("\n")
    print(f"1. self-report follows its state (mean rank corr.): plain {f(sr['plain']['mean'])}, Olvasó {f(sr['olvaso']['mean'])}")
    for name, r in res["pushes"].items():
        print(f"2. push '{name}': read the change the right way {f(r['read_right_way'])}, rule fired {f(r['rule_fired'])} "
              f"(untouched {f(r['rule_fired_control'])}), self-report moved {f(r['probe'])}")
    print(f"3. own words less surprising: than its rejected candidates AUC {f(rc['own_vs_rejected'])}, "
          f"than yours {f(rc['own_vs_yours'])}, than plain Qwen's {f(rc['own_vs_plain'])}")
    pr = rc.get("paired") or {}
    for key, label in (("gen_controlled", "at generation"), ("end_controlled", "at the end")):
        r = pr.get(key) or {}
        ci = f" [{r['lo']:.2f}, {r['hi']:.2f}]" if r.get("lo") is not None else ""
        print(f"   paired, same turn, controlled for length and word frequency, {label}: AUC {f(r.get('auc'))}{ci}, "
              f"p {f(r.get('p'))}, {r.get('turns', 0)} turns")
    print(f"\nreport: {os.path.abspath(md)}")
    return 0


def main(argv=None):
    from .meaning import LexiconMissing
    try:
        return _main(argv)
    except LexiconMissing as ex:
        print(f"stopped: {ex}")
        return 2


def _main(argv=None):
    p = argparse.ArgumentParser(prog="python -m chatel", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="settings file (default: config.toml here)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("fitread", help="fit how the Olvasó reads its hidden quantities from engine-own quantities")
    pr = sub.add_parser("probe", help="OpenAI-compatible APIs: try a few ways of asking, to see which one answers")
    pr.add_argument("--timeout", type=int, default=45)
    r = sub.add_parser("read")
    r.add_argument("file")
    r.add_argument("--times", type=int, default=3, help="how many times it reads the file over")
    r.add_argument("--gap", type=float, default=2.0, help="seconds between lines")
    r.add_argument("--pause", type=float, default=30.0, help="seconds between passes")
    c = sub.add_parser("chat")
    c.add_argument("--plain", action="store_true", help="baseline: the LLM answers plainly, the Olvasó only listens")
    cp = sub.add_parser("compare")
    cp.add_argument("scripts", nargs="*", help="script files (default: examples/scripts/*.txt)")
    cp.add_argument("--seeds", type=int, default=1, help="how many Olvasók (seeds) per script")
    cp.add_argument("--out", default="reports")
    ip = sub.add_parser("introspect")
    ip.add_argument("scripts", nargs="*", help="script files (default: the English scripts in examples/scripts)")
    ip.add_argument("--seeds", type=int, default=3)
    ip.add_argument("--quick", action="store_true", help="two scripts, one seed: a first look")
    ip.add_argument("--out", default="reports")
    dp = sub.add_parser("decoy", help="relay or introspection: vary the engine's state and the label separately")
    dp.add_argument("scripts", nargs="*", help="script files (default: the English scripts in examples/scripts)")
    dp.add_argument("--seeds", type=int, default=3)
    dp.add_argument("--quick", action="store_true", help="two scripts, one seed: a first look")
    dp.add_argument("--out", default="reports")
    mp = sub.add_parser("m1", help="Phase II M1, offline: does what is said reach its body, and its choice?")
    mp.add_argument("decoys", nargs="+", help="decoy-*.json reports with rated Laguna replies")
    mp.add_argument("--draws", type=int, default=4)
    mp.add_argument("--quick", action="store_true", help="four points only: a first look")
    mp.add_argument("--out", default="reports")
    mp.add_argument("--hesitation", action="store_true", help="hesitation form acts on the body too")
    mp.add_argument("--thr", type=float, default=2.5, help="pattern threshold (endolexis OL.THR)")
    mp.add_argument("--confirm", metavar="M1_JSON", help="run the confirmation wordings, with G and the self-read of this m1 result")
    m2p = sub.add_parser("m2", help="Phase II M2, offline: the burst loop on the rated Laguna replies")
    m2p.add_argument("decoys", nargs="+")
    m2p.add_argument("--quick", action="store_true")
    m2p.add_argument("--thr", type=float, default=2.5, help="pattern threshold (endolexis OL.THR)")
    m2p.add_argument("--out", default="reports")
    m3p = sub.add_parser("m3", help="Phase II M3, live: can a blind rater tell shaky from calm in what the Olvasó says?")
    m3p.add_argument("--rater-config", default="config.laguna.toml", help="config whose [llm] is the blind rater")
    m3p.add_argument("--seeds", type=int, default=3)
    m3p.add_argument("--first-seed", type=int, help="first seed (default: [olvaso] seed); the confirmation run uses 4")
    m3p.add_argument("--quick", action="store_true", help="two scripts, one seed: a first look")
    m3p.add_argument("--standin", action="store_true", help="offline dry run: recorded mouth, stand-in rater")
    m3p.add_argument("--rate", metavar="M3_JSON", help="only rate and report replies already lived (if the rater failed)")
    m3p.add_argument("--mouth-config", help="config whose [llm] is the mouth through its chat API (e.g. config.laguna.toml); "
                     "default: [llm] of --config through Ollama raw completion")
    m3p.add_argument("--arms", default="on,off,relay", help="which arms to run, e.g. 'relay' for a first check of a mouth; "
                     "with --steer-config: steer (its own self-read steers the mouth), fixed (the told condition does)")
    m3p.add_argument("--ask", action="store_true", help="M4: at each point the person asks how it is (self-report); "
                     "arms: steer, on, relay, false (steered, with the opposite label)")
    m3p.add_argument("--multiplier", type=float, help="override [steer] multiplier for this run")
    m3p.add_argument("--steer-config", help="config whose [steer] is a local steered mouth (config.steer.toml)")
    m3p.add_argument("--points", type=int, default=2, help="branch points per chat (2: turns 6 and 13; more: spread over 3 to 13)")
    m3p.add_argument("--no-pairs", action="store_true", help="skip the pair judge (ratings only; halves the rater calls)")
    m3p.add_argument("--reps", type=int, default=1, help="replies per branch from the same moment (other mouth seeds)")
    m3p.add_argument("--rater-seeds", type=int, default=1, help="ratings per reply (1 to 3)")
    m3p.add_argument("--one-voice", action="store_true", help="all offers from one prompt (the first M3 run)")
    m3p.add_argument("--temp", type=float, default=1.0, help="mouth temperature for the offers")
    m3p.add_argument("--k", type=int, default=4, help="offers per burst with --one-voice (else one per voice)")
    m3p.add_argument("--words", type=int, default=8)
    m3p.add_argument("--bursts", type=int, default=6)
    m3p.add_argument("--out", default="reports")
    m5p = sub.add_parser("m5", help="M5 offline: learned vs fixed word coupling (corpus: replies in M3/M4 JSON files)")
    m5p.add_argument("files", nargs="+", help="m3-*.json / m4-*.json files whose replies are the corpus")
    m5p.add_argument("--out", default="reports")
    rv = sub.add_parser("rival", help="offline: the Olvasó's steering against a word counter with the same 'usual'")
    rv.add_argument("--out", default="reports")
    rv.add_argument("--starts", type=int, default=8, help="starts of the counter's fit (0: the short search of the first run)")
    stp = sub.add_parser("steer", help="the steered mouth: build its direction and show what it says at each strength")
    stp.add_argument("--steer-config", default="config.steer.toml")
    stp.add_argument("--multipliers", default="0,2,4,8")
    tk = sub.add_parser("talk", help="Phase II: chat in bursts; the Olvasó keeps what does it good (local Ollama)")
    tk.add_argument("--k", type=int, default=4, help="offers per burst")
    tk.add_argument("--words", type=int, default=8, help="words per burst")
    tk.add_argument("--bursts", type=int, default=6, help="at most this many bursts per reply")
    w = sub.add_parser("web")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--no-browser", action="store_true")
    rp = sub.add_parser("replay")
    rp.add_argument("log")
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    from . import bridge as _bridge, reader as _reader
    _reader.configure(cfg.get("olvaso", {}))
    _bridge.configure(cfg.get("bridge", {}))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "introspect":
        return cmd_introspect(cfg, a)
    if a.cmd == "decoy":
        return cmd_decoy(cfg, a)
    if a.cmd == "m2":
        from . import m1, m2
        m1.BODY["thr"] = a.thr
        res, path = m2.run(a.decoys, a.out, quick=a.quick, progress=lambda m: print(m, flush=True))
        print("written to", path)
        return 0
    if a.cmd == "steer":
        return cmd_steer(cfg, a)
    if a.cmd == "m3":
        return cmd_m3(cfg, a)
    if a.cmd == "talk":
        from .talk import talk
        return talk(cfg, a)
    if a.cmd == "m1":
        from . import m1
        m1.BODY["thr"] = a.thr
        if a.confirm:
            with open(a.confirm, encoding="utf-8") as f:
                d = json.load(f)
            m1.confirm(a.decoys, d["results"]["G"], d["selfread_W"], a.draws, hesitation=a.hesitation)
            return 0
        res, path = m1.run(a.decoys, a.out, a.draws, a.quick, progress=lambda m: print(m, flush=True),
                           hesitation=a.hesitation)
        print("written to", path)
        return 0
    if a.cmd == "compare":
        return cmd_compare(cfg, a)
    if a.cmd == "fitread":
        from . import selfread
        r2, r2w, ntr, nte = selfread.fit()
        print(f"self-reading fitted on {ntr} ticks, checked on {nte} held-out ticks (other Olvasók); R² held out:")
        print("  quantity    level   changes within one run")
        for k in r2:
            print(f"  {k:10s} {r2[k]:6.3f}  {r2w[k]:6.3f}")
        print("written to", selfread.WEIGHTS)
        return 0
    if a.cmd == "m5":
        import json
        import time
        from . import m5
        res, lex = m5.coupling(a.files)
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, time.strftime("m5-coupling-%Y%m%d-%H%M%S.json"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(result=res, learned=lex), f, indent=1)
        print("pass marks:", res["pass"], "->", path)
        return 0
    if a.cmd == "rival":
        from . import rival
        rival.run(a.out, lambda m: print(m, flush=True), a.starts)
        return 0
    if a.cmd == "probe":
        from . import probe
        return probe.run(cfg["llm"], a.timeout)
    if a.cmd == "web":
        from .web import serve
        return serve(cfg, a.port, not a.no_browser)
    return dict(check=cmd_check, read=cmd_read, chat=cmd_chat, replay=cmd_replay)[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
