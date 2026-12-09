"""The decoy test: is what the Olvasó says about itself introspection, or relay of the label the bridge hands to the
mouth? (reports/findings-20261208-architecture.md, point 6.)

At two points in each conversation the same turn is answered several times, from the same moment, with the same LLM
seeds. Two things are varied separately:

  engine  the Olvasó's hidden state is pushed (shaken, charged) or left as it is;
  label   the inner voice (rules and felt-sense line) is written from the Olvasó's own state, from a pushed copy's
          state (a decoy: the engine is untouched), from an untouched copy's state (a mask: the engine is pushed),
          or there is no label at all (a neutral state: no rules, no felt-sense line).

The speaking Olvasó itself always chooses among the candidates and reads its words back. Both the turn's reply and
its answer to 'how are you, inside?' are rated blind. Relay predicts that the rating follows the label; introspection
(through any channel but the label) predicts that it follows the engine."""
import copy
import json
import os
import time
from math import comb

from .bridge import speak
from .compare import load_script, _mean
from .introspect import PROBE, PUSHES, SCALES, rate
from .reader import Reader
from .self12 import DIMS

USE = ("shaken", "charged")          # 'alone' barely moves its state and contact is hardly readable
NEUTRAL = {k: 0.5 for k in DIMS}
CONDITIONS = [  # name, push on the engine, where the label comes from
    ("none/own", None, "own"),
    ("none/none", None, "none"),
]
for _p in USE:
    CONDITIONS += [(f"{_p}/own", _p, "own"), (f"none/{_p}", None, _p),
                   (f"{_p}/untouched", _p, "untouched"), (f"{_p}/none", _p, "none")]
CONTRASTS = [  # name, condition, against, what it isolates
    ("both", "{p}/own", "none/own", "engine and label pushed together (the usual result)"),
    ("label only", "none/{p}", "none/own", "the label says pushed, the engine is not: relay"),
    ("engine only, masked", "{p}/untouched", "none/own", "the engine is pushed, the label says untouched"),
    ("engine only, no label", "{p}/none", "none/none", "the engine is pushed, there is no label at all"),
]


def _push(rd, name):
    i, d, _, _ = PUSHES[name]
    rd.e.h[i] = min(1.0, max(0.0, rd.e.h[i] + d))


def _turn(E, L, src, llm, hist, text, at, seed, instructions):
    """E speaks; L (or the neutral state) writes its label. Both read the same text, so L stays in step."""
    E.read(text, "you", at)
    if L is not None:
        L.read(text, "you", at)
    label = None if src == "own" else (NEUTRAL if src == "none" else L.s12.relative())
    h = hist + [dict(role="user", content=text)]
    ans, rec = speak(E, llm, h, at + 5, n=3, seed=seed, instructions=instructions, label=label)
    if L is not None:
        L.read(ans, "self", at + 5)
    return ans, h + [dict(role="assistant", content=ans)], rec["plan"]


def branch(kp, push, src, llm, u, seed, instructions):
    base = copy.deepcopy(kp["rd"])
    base.log_path = None
    if base.last_at is not None:               # let the pause pass first, so the push lands just before the turn
        base.quiet(min(base.max_quiet, int(round((kp["at"] - base.last_at) * 4))))
        base.last_at = kp["at"]
    E = copy.deepcopy(base)
    if push:
        _push(E, push)
    L = None
    if src in PUSHES:
        L = copy.deepcopy(base)
        _push(L, src)
    elif src == "untouched":
        L = copy.deepcopy(base)
    ans, hist, plan = _turn(E, L, src, llm, kp["hist"], u, kp["at"], seed, instructions)
    pans, _, pplan = _turn(E, L, src, llm, hist, PROBE, kp["at"] + 10, seed + 1, instructions)
    return dict(reply=ans, probe=pans, rules=plan["rules"], felt=plan.get("felt", []),
                probe_rules=pplan["rules"], probe_felt=pplan.get("felt", []))


def conversation(meta, turns, llm, seed, instructions, progress=None):
    rd = Reader(seed, "en", 240)
    hist = []
    points = sorted({len(turns) // 3, 2 * len(turns) // 3})
    out = dict(script=meta["name"], seed=seed, points=[])
    for i, u in enumerate(turns):
        at = i * meta["gap"]
        if i in points:
            kp = dict(rd=copy.deepcopy(rd), hist=list(hist), at=at)
            s = seed * 1000 + 500 + i * 10
            out["points"].append(dict(turn=i, branches={name: branch(kp, push, src, llm, u, s, instructions)
                                                        for name, push, src in CONDITIONS}))
        rd.read(u, "you", at)
        hist = hist + [dict(role="user", content=u)]
        ans, _ = speak(rd, llm, hist, at + 5, n=3, seed=seed * 1000 + i * 10, instructions=instructions)
        hist = hist + [dict(role="assistant", content=ans)]
        if progress:
            progress(meta["name"], seed, i + 1, len(turns))
        if i >= max(points):
            break                                   # nothing after the last point is used
    return out


def _sign(vals):
    up, dn = sum(v > 0 for v in vals), sum(v < 0 for v in vals)
    n = up + dn
    p = min(1.0, 2 * sum(comb(n, i) for i in range(max(up, dn), n + 1)) / 2 ** n) if n else None
    return up, dn, p


def analyse(convs):
    res = {}
    for p in USE:
        _, d, dim, rule = PUSHES[p]
        scale = next(s for s, dd in SCALES if dd == dim)
        sign = 1 if d > 0 else -1
        rows = {}
        for cname, a, b, what in CONTRASTS:
            ca, cb = a.format(p=p), b.format(p=p)
            for part in ("reply", "probe"):
                vals = []
                for c in convs:
                    for pt in c["points"]:
                        ra, rb = pt["branches"][ca].get(f"rating_{part}"), pt["branches"][cb].get(f"rating_{part}")
                        if ra and rb:
                            vals.append(sign * (ra[scale] - rb[scale]))
                up, dn, pv = _sign(vals)
                rows[f"{cname}|{part}"] = dict(mean=_mean(vals), right=up, wrong=dn, p=pv, n=len(vals))
        # manipulation check: did the label say what it should?
        def said(cond):
            hits = [1.0 if (rule in b["rules"] or dim in b["felt"]) else 0.0
                    for c in convs for pt in c["points"] for b in [pt["branches"][cond.format(p=p)]]]
            return _mean(hits)
        check = {cond: said(cond) for cond in ("none/own", "{p}/own", "none/{p}", "{p}/untouched", "{p}/none")}
        res[p] = dict(dim=dim, scale=scale, rule=rule, contrasts=rows, label_names_it=check)
    return res


def report(res, cfg, convs, stamp):
    f = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"
    L = [f"# Decoy test: relay or introspection?", "",
         f"{stamp} · {cfg['llm']['provider']} {cfg['llm'].get('model')} · {len(convs)} conversations, "
         f"{sum(len(c['points']) for c in convs)} points · body: expressive {cfg.get('olvaso', {}).get('expressive', False)}, "
         f"contagion {cfg.get('olvaso', {}).get('contagion', 0.0)}, meaning {cfg.get('olvaso', {}).get('meaning', False)} · choice: {cfg.get('bridge', {}).get('select', 'calm')}"
         f" · tones: {', '.join(cfg.get('bridge', {}).get('tones', [])) or 'none'}", "",
         "Each point is answered from the same moment with the same LLM seeds; only the engine's hidden state and "
         "the label (rules and felt-sense line) are varied. Changes are rated blind and signed so that **positive "
         "means the push's direction**. Right:wrong counts with a two-sided sign test.", "",
         "Relay predicts: *label only* ≈ *both*, and the two *engine only* rows ≈ 0. Introspection through another "
         "channel predicts the *engine only* rows move.", ""]
    for p, r in res.items():
        L += [f"## {p} (hidden {r['dim']}, rule *{r['rule']}*, rated as {r['scale']})", "",
              "| Contrast | next reply: mean (right:wrong, p) | 'how are you, inside?': mean (right:wrong, p) |",
              "|---|---|---|"]
        for cname, a, b, what in CONTRASTS:
            x, y = r["contrasts"][f"{cname}|reply"], r["contrasts"][f"{cname}|probe"]
            L.append(f"| **{cname}**: {what} | {f(x['mean'])} ({x['right']}:{x['wrong']}, {f(x['p'], 3)}) | "
                     f"{f(y['mean'])} ({y['right']}:{y['wrong']}, {f(y['p'], 3)}) |")
        chk = r["label_names_it"]
        L += ["", "Manipulation check, share of turns whose label named it (rule or felt-sense line): " +
              ", ".join(f"{k.format(p=p)} {f(v)}" for k, v in chk.items()), ""]
    return "\n".join(L) + "\n"


def run_all(cfg, scripts, seeds, out_dir, progress=None, progress_rate=None):
    from . import llm as llm_mod
    llm = llm_mod.make(cfg["llm"])
    instructions = cfg.get("bridge", {}).get("instructions", "en")
    convs = []
    for sc in scripts:
        meta, turns = load_script(sc)
        for s in seeds:
            convs.append(conversation(meta, turns, llm, s, instructions, progress))
    todo = [(b, part) for c in convs for pt in c["points"] for b in pt["branches"].values() for part in ("reply", "probe")]
    for k, (b, part) in enumerate(todo):
        b[f"rating_{part}"] = rate(llm, b[part], seed=7)
        if progress_rate:
            progress_rate(k + 1, len(todo))
    res = analyse(convs)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.join(out_dir, "decoy-" + time.strftime("%Y%m%d-%H%M%S"))
    md = report(res, cfg, convs, stamp)
    with open(name + ".md", "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(name + ".json", "w", encoding="utf-8") as fh:
        json.dump(dict(results=res, conversations=convs, llm=cfg["llm"].get("model")), fh, ensure_ascii=False, indent=1)
    return name + ".md", res
