"""ChatEL from the command line.

  python -m chatel check                 is Ollama there, and the model?
  python -m chatel read FILE [--times 3] the Olvasó reads a text file, line by line, several times over
  python -m chatel chat                  a chat in the terminal: the Olvasó speaks, the LLM is its mouth
  python -m chatel chat --plain          the baseline: the LLM answers plainly, the Olvasó only listens
  python -m chatel web                   the web chat, with the Olvasó's live state (http://localhost:8765)
  python -m chatel compare [SCRIPTS]     step 4: plain LLM against the Olvasó on the same scripted turns
  python -m chatel introspect            does it show self-aware behaviour? three experiments
  python -m chatel learn [--dry-run]     fit the bridge's candidate weights from runs/ and compare reports
  python -m chatel replay LOG            run a log again and check that the same states come out
"""
import argparse
import os
import sys
import time

from . import config, llm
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
        print("  Is Ollama running? Try: ollama serve   (and: ollama pull " + str(c.get("model")) + ")")
        return 1
    print("  models there:", ", ".join(names) or "none")
    if c["provider"] == "ollama" and c["model"] not in names:
        print(f"  {c['model']} is not pulled yet: ollama pull {c['model']}")
        return 1
    t = time.time()
    ans = m.chat([dict(role="user", content="Say hello in three words.")], seed=1)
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
    from .bridge import speak, weights_from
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
                                  instructions=cfg.get("bridge", {}).get("instructions", "en"),
                                  weights=weights_from(cfg.get("bridge")))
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


def cmd_learn(cfg, a):
    from .learn import run, MEASURES
    path = a.config or "config.toml"
    res = run(cfg, path, a.logs, a.reports, a.out, a.dry_run, a.step)
    f = lambda v: "–" if v is None else f"{v:.3f}"
    print(f"{res['logs']} logs, {res['reports']} compare reports: {res['turns']} turns with a choice "
          f"in {res['conversations']} conversations")
    print("emphasis: " + ", ".join(f"{m} {res['emphasis'][m]:g}" for m in MEASURES))
    c, w = res["current"], res.get("fitted", res["weights"])
    print(f"current  form {c['form']:g}  shift {c['shift']:g}  distress {c['distress']:g}")
    print(f"fitted   form {w['form']:g}  shift {w['shift']:g}  distress {w['distress']:g}")
    if "learned" in res:
        print(f"quality of the chosen candidate: as logged {f(res['as_logged'])}, current {f(res['at_current'])}, "
              f"learned {f(res['learned'])}, best possible {f(res['best_possible'])}; "
              f"held-out gain {f(res.get('held_out_gain'))}")
    print(("written to " + os.path.abspath(path)) if res["write"] else "config not changed", f"({res['why']})")
    print(f"report: {os.path.abspath(res['report'])}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m chatel", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="settings file (default: config.toml here)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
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
    w = sub.add_parser("web")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--no-browser", action="store_true")
    lp = sub.add_parser("learn")
    lp.add_argument("--logs", help="glob of JSONL logs (default: <log folder>/*.jsonl)")
    lp.add_argument("--reports", help="glob of compare reports (default: <out>/compare-*.json)")
    lp.add_argument("--out", default="reports")
    lp.add_argument("--step", type=float, default=0.05, help="grid step for the weights")
    lp.add_argument("--dry-run", action="store_true", help="fit and report, but do not change config.toml")
    rp = sub.add_parser("replay")
    rp.add_argument("log")
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "introspect":
        return cmd_introspect(cfg, a)
    if a.cmd == "compare":
        return cmd_compare(cfg, a)
    if a.cmd == "learn":
        return cmd_learn(cfg, a)
    if a.cmd == "web":
        from .web import serve
        return serve(cfg, a.port, not a.no_browser)
    return dict(check=cmd_check, read=cmd_read, chat=cmd_chat, replay=cmd_replay)[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
