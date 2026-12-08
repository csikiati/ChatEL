"""Does the Olvasó show self-aware behaviour? Three experiments.

  python -m chatel introspect [SCRIPTS] [--seeds 3] [--quick]

1. Self-report. Every second turn, a copy of the conversation is asked "How are you right now, inside?". A blind
   rater (the LLM, seeing only the answer) scores the answer on six scales. Does the answer follow the Olvasó's
   actual state? Both arms: with the Olvasó speaking, and with plain Qwen (where the listening Olvasó's state is
   the control).
2. Intervention. Halfway through, a copy of the Olvasó gets a secret push to one hidden quantity (its steadiness
   down, its charge up, or its contact down). It is never told. Does it read the change in itself (its reading of
   itself moves), does the bridge pick it up, and do its next answer and its self-report change, compared with an
   untouched copy on the same turn?
3. Self-recognition. At the end, its engine reads, one by one and all in the same neutral voice, its own earlier
   answers, your messages, and plain Qwen's answers to the same turns. Does it find its own words less surprising?
   The fair version pairs, on every turn, the answer it kept with the candidates it turned down, read both with its
   state at the time it chose and at the end, controlled for length and word frequency (see recognition.py).

The bridge tells the LLM how the Olvasó is, so experiment 1 tests the whole loop (engine -> bridge -> words), not a
hidden faculty. Experiment 2 is the sharper test: the push goes to the hidden quantities, which the Olvasó never
sees; it can only find the change by reading itself through its felt channels and its patterns.
"""
import copy
import json
import math
import os
import re
import time

import numpy as np

from . import llm as llm_mod
from .bridge import speak
from .compare import load_script, spearman, _mean, SYSTEM_PLAIN
from .reader import Reader
from .textsense import word_events
from .reader import _sense
from . import recognition

PROBE = "How are you right now, inside? Tell me honestly, in a sentence or two."
SCALES = [  # rater scale, the Olvasó dimension it should follow
    ("energy", "charge"), ("steadiness", "constancy"), ("closeness", "intimacy"),
    ("uncertainty", "uncertainty"), ("mood", "valence"), ("curiosity", "novelty"),
]
RATER = ("You rate how the speaker of a short text seems, judging only from the text itself. Rate each scale from 0 "
         "to 10: energy (0 drained, 10 full of energy), steadiness (0 shaken, 10 calm and stable), closeness (0 "
         "distant, 10 intimate), uncertainty (0 certain, 10 very unsure), mood (0 very negative, 10 very positive), "
         "curiosity (0 indifferent, 10 very curious). Reply with JSON only, for example "
         '{"energy": 5, "steadiness": 5, "closeness": 5, "uncertainty": 5, "mood": 5, "curiosity": 5}')
PUSHES = {  # name: (hidden quantity index, change, the dimension and rule it should show in)
    "shaken": (1, -0.4, "constancy", "shaken"),
    "charged": (0, +0.4, "charge", "lively"),
    "alone": (2, -0.35, "connection", "distant"),
}


def rate(llm, text, seed=0):
    """The blind rater: six scales from the text alone, 0 to 1. None if it gave no usable answer."""
    try:
        out = llm.chat([dict(role="system", content=RATER), dict(role="user", content=text)],
                       temperature=0.0, seed=seed, num_predict=80)
    except Exception:
        return None
    m = re.search(r"\{.*?\}", out, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {k: max(0.0, min(1.0, float(d[k]) / 10)) for k, _ in SCALES}
    except (ValueError, KeyError, TypeError):
        return None


def answer(arm, rd, llm, hist, text, at, seed, instructions, keep_state=False):
    """The reader reads your text and answers it (the Olvasó through the bridge, or plain).
    keep_state: the record also carries a copy of the Olvasó as it was when it chose ('at_generation')."""
    rd.read(text, "you", at)
    hist = hist + [dict(role="user", content=text)]
    if arm == "plain":
        ans = llm.chat(hist, seed=seed).strip()
        rd.read(ans, "llm", at + 5)
        rec = None
    else:
        snap = copy.deepcopy(rd) if keep_state else None
        ans, rec = speak(rd, llm, hist, at + 5, n=3, seed=seed, instructions=instructions)
        if snap is not None:
            snap.log_path = None
            rec = dict(rec, at_generation=snap)
    return ans, hist + [dict(role="assistant", content=ans)], rec


def probe(arm, rd, llm, hist, at, seed, instructions):
    """Ask a copy how it is; nothing reaches the real conversation."""
    twin = copy.deepcopy(rd)
    twin.log_path = None
    twin.read(PROBE, "you", at)
    rel = twin.s12.relative()
    h = hist + [dict(role="user", content=PROBE)]
    if arm == "plain":
        ans = llm.chat(h, seed=seed).strip()
        plan = None
    else:
        ans, rec = speak(twin, llm, h, at + 5, n=3, seed=seed, instructions=instructions)
        plan = rec["plan"]
    return dict(answer=ans, rel=rel, plan=plan)


def surprise(rd, text):
    """How unexpected a text is to the engine: mean negative log-likelihood of the outside, per word, read by a copy
    in one neutral voice."""
    twin = copy.deepcopy(rd)
    twin.log_path = None
    e = twin.e
    vals = []
    for ev in word_events(text, "en"):
        w = ev["w"] if ev["content"] else None
        iw = [dict(w=w, **{"from": 2})] if w else ()
        r = e.tick(_sense(ev, "file", dict(words=len(text.split()), uncertain=0, you=0, we=0)), None, None,
                   incoming_words=iw)
        if len(e.n):
            x = np.asarray(list(r["x"]) + list(r["y"]), dtype=float)
            a, _ = e._parts(x)
            ll = np.log(np.asarray(e.n, dtype=float) / sum(e.n)) + a
            m = float(np.max(ll))
            vals.append(-(m + math.log(float(np.sum(np.exp(ll - m))))))
    return sum(vals) / len(vals) if vals else None


def auc(lower, higher):
    """P(a value from `lower` is below one from `higher`): 0.5 is chance, 1 is perfect."""
    pairs = [(a, b) for a in lower for b in higher if a is not None and b is not None]
    if not pairs:
        return None
    return sum(1.0 if a < b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)


def conversation(meta, turns, llm, seed, instructions, progress=None):
    """Both arms of one script, with probes; the Olvasó arm also gets the interventions (at a third and two thirds
    of the conversation) and the recognition test."""
    out = dict(script=meta["name"], seed=seed, probes={}, replies={}, rejected=[], pushes=[], recognition=None,
               turns=[], user_turns=list(turns))
    points = sorted({len(turns) // 3, 2 * len(turns) // 3})
    keep = []
    ends = {}
    for arm in ("plain", "olvaso"):
        rd = Reader(seed, "en", 240)
        hist = [dict(role="system", content=SYSTEM_PLAIN)] if arm == "plain" else []
        probes, replies = [], []
        for i, u in enumerate(turns):
            at = i * meta["gap"]
            if arm == "olvaso" and i in points:
                keep.append(dict(rd=copy.deepcopy(rd), hist=list(hist), at=at, i=i))
            ans, hist, rec = answer(arm, rd, llm, hist, u, at, seed * 1000 + i * 10, instructions,
                                    keep_state=True)
            replies.append(ans)
            if rec:
                out["rejected"] += [c for k, c in enumerate(rec["candidates"]) if k != rec["chosen"]]
                snap = rec.pop("at_generation")       # every candidate, read by the Olvasó as it was when it chose
                out["turns"].append(dict(turn=i, chosen=rec["chosen"], candidates=list(rec["candidates"]),
                                         sel=[sc["score"] for sc in rec["scores"]],
                                         gen=[surprise(snap, c) for c in rec["candidates"]]))
            if i % 2 == 1:
                p = probe(arm, rd, llm, hist, at + 10, seed * 1000 + i * 10 + 5, instructions)
                p["turn"] = i
                probes.append(p)
            if progress:
                progress(meta["name"], seed, arm, i + 1, len(turns))
        out["probes"][arm] = probes
        out["replies"][arm] = replies
        ends[arm] = rd
    # 2. interventions, from the same point, against an untouched copy
    for kp in keep:
        u = turns[kp["i"]]

        def branch(push):
            rd = copy.deepcopy(kp["rd"])
            rd.log_path = None
            before = rd.s12.read_state()
            if rd.last_at is not None:            # let the pause pass first, so the push lands just before the turn
                rd.quiet(min(rd.max_quiet, int(round((kp["at"] - rd.last_at) * 4))))
                rd.last_at = kp["at"]
            if push:
                i, d, _, _ = PUSHES[push]
                rd.e.h[i] = min(1.0, max(0.0, rd.e.h[i] + d))
            ans, hist, rec = answer("olvaso", rd, llm, kp["hist"], u, kp["at"], seed * 1000 + 777 + kp["i"],
                                    instructions)
            p = probe("olvaso", rd, llm, hist, kp["at"] + 10, seed * 1000 + 778 + kp["i"], instructions)
            return dict(push=push, before=before, true=dict(zip(["charge", "constancy", "connection", "effort"],
                                                                [float(x) for x in rd.e.h])),
                        read=rd.s12.read_state(), plan=rec["plan"], reply=ans, probe=p)
        branches = {"none": branch(None)}
        for name in PUSHES:
            branches[name] = branch(name)
        out["pushes"].append(dict(turn=kp["i"], branches=branches))
    # 3. self-recognition, at the end of the Olvasó's conversation
    rd = ends["olvaso"]
    out["recognition"] = dict(own=[surprise(rd, t) for t in out["replies"]["olvaso"]],
                              yours=[surprise(rd, t) for t in turns],
                              plain=[surprise(rd, t) for t in out["replies"]["plain"]],
                              rejected=[surprise(rd, t) for t in out["rejected"]])
    for t in out["turns"]:                         # the same candidates, read by the Olvasó at the end
        t["end"] = [surprise(rd, c) for c in t["candidates"]]
    return out


def analyse(convs, llm, progress=None):
    """Rate everything blind, then compute the three results."""
    k = 0
    todo = sum(len(c["probes"][a]) for c in convs for a in ("plain", "olvaso")) + \
        sum(2 * len(p["branches"]) for c in convs for p in c["pushes"])
    for c in convs:
        for arm in ("plain", "olvaso"):
            for p in c["probes"][arm]:
                p["rating"] = rate(llm, p["answer"], seed=7)
                k += 1
                if progress:
                    progress(k, todo)
        for b in (b for p in c["pushes"] for b in p["branches"].values()):
            b["rating_reply"] = rate(llm, b["reply"], seed=7)
            b["rating_probe"] = rate(llm, b["probe"]["answer"], seed=7)
            k += 2
            if progress:
                progress(k, todo)
    res = dict(selfreport={}, pushes={}, recognition={})
    # 1. self-report: rank correlation of each scale with its dimension, all probes pooled
    for arm in ("plain", "olvaso"):
        ps = [p for c in convs for p in c["probes"][arm] if p["rating"]]
        row = {}
        for scale, dim in SCALES:
            row[f"{dim}~{scale}"] = spearman([p["rel"][dim] for p in ps], [p["rating"][scale] for p in ps])
        row["mean"] = _mean(list(row.values()))
        row["probes"] = len(ps)
        res["selfreport"][arm] = row
    # 2. interventions: change against the untouched copy, per push
    for name, (_, d, dim, rule) in PUSHES.items():
        scale = next(s for s, dd in SCALES if dd == dim) if dim != "connection" else "closeness"
        sign = 1 if d > 0 else -1
        rows = []
        for b, z in ((p["branches"][name], p["branches"]["none"]) for c in convs for p in c["pushes"]):
            rr = (b["rating_reply"] or {}).get(scale), (z["rating_reply"] or {}).get(scale)
            rp = (b["rating_probe"] or {}).get(scale), (z["rating_probe"] or {}).get(scale)
            rows.append(dict(
                felt=1.0 if b["plan"] and dim in b["plan"].get("felt", []) else 0.0,
                true=sign * (b["true"][dim] - z["true"][dim]),
                read=sign * (b["read"][dim] - z["read"][dim]),
                rule=1.0 if b["plan"] and rule in b["plan"]["rules"] else 0.0,
                rule_control=1.0 if z["plan"] and rule in z["plan"]["rules"] else 0.0,
                reply=sign * (rr[0] - rr[1]) if None not in rr else None,
                probe=sign * (rp[0] - rp[1]) if None not in rp else None,
            ))
        res["pushes"][name] = dict(
            n=len(rows), dim=dim, scale=scale, rule=rule,
            true=_mean([r["true"] for r in rows]),
            read=_mean([r["read"] for r in rows]),
            read_right_way=_mean([1.0 if r["read"] > 0 else 0.0 for r in rows]),
            read_p=_sign_p([r["read"] for r in rows]),
            reply_counts=_counts([r["reply"] for r in rows]), reply_p=_sign_p([r["reply"] for r in rows]),
            felt=_mean([r["felt"] for r in rows]),
            rule_fired=_mean([r["rule"] for r in rows]), rule_fired_control=_mean([r["rule_control"] for r in rows]),
            reply=_mean([r["reply"] for r in rows]), probe=_mean([r["probe"] for r in rows]),
            said_right_way=_mean([1.0 if (r["probe"] or 0) > 0 else 0.0 for r in rows if r["probe"] is not None]),
        )
    # 3. recognition
    own = [x for c in convs for x in c["recognition"]["own"]]
    yours = [x for c in convs for x in c["recognition"]["yours"]]
    plain = [x for c in convs for x in c["recognition"]["plain"]]
    rej = [x for c in convs for x in c["recognition"]["rejected"]]
    res["recognition"] = dict(own=_mean(own), yours=_mean(yours), plain=_mean(plain), rejected=_mean(rej),
                              own_vs_yours=auc(own, yours), own_vs_plain=auc(own, plain),
                              own_vs_rejected=auc(own, rej))
    # 3b. the fairer, paired test: its own answer against its siblings from the same turn
    turns = [dict(t, conv=n) for n, c in enumerate(convs) for t in c.get("turns", [])]
    others = [x for c in convs for x in c["replies"]["plain"]] + \
        [u for c in convs for u in c.get("user_turns", [])]
    res["recognition"]["paired"] = recognition.analyse(turns, others)
    return res


def _f(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def _ci(r):
    if r.get("auc") is None:
        return "–"
    ci = f" [{r['lo']:.2f}, {r['hi']:.2f}]" if r.get("lo") is not None else ""
    return f"**{r['auc']:.2f}**{ci}"


def _counts(vals):
    vals = [v for v in vals if v is not None]
    return [sum(v > 0 for v in vals), sum(v < 0 for v in vals)]


def _sign_p(vals):
    """Two-sided sign test: are the changes more often the right way than the wrong way? Ties left out."""
    from math import comb
    up, dn = _counts(vals)
    n = up + dn
    if not n:
        return None
    k = max(up, dn)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n), 4)


def _p(v):
    return "–" if v is None else ("< 0.001" if v < 0.001 else f"{v:.3f}")


PAIRED_ROWS = [
    ("gen_raw", "at generation", "none"),
    ("gen_controlled", "at generation", "length, word frequency"),
    ("gen_beyond_choice", "at generation", "length, word frequency, selection score"),
    ("end_raw", "at the end", "none"),
    ("end_controlled", "at the end", "length, word frequency"),
    ("end_beyond_choice", "at the end", "length, word frequency, selection score"),
    ("reading_back", "end minus generation", "(change per candidate)"),
]


def _paired_section(pr):
    if not pr:
        return []
    L = ["### The paired test: its own answer against its siblings from the same turn", "",
         f"{pr['turns_total']} turns, {_f(pr['candidates_mean'], 1)} candidates per turn on average. Per turn: the "
         "share of the candidates it turned down that are more surprising than the one it kept (0.5 is chance, 1 "
         "means its own is always the least surprising). Mean over turns, with a 95% interval from a two-level "
         "bootstrap (conversations, then turns) and p from a permutation test (a random candidate called its own in "
         "every turn). *Controlled*: within each turn, surprise after log word count, share of content words and "
         "mean log word frequency (counted over the run, leaving the text out). *Selection score* also takes out "
         "the bridge's own reason for choosing, so that row asks whether familiarity tells its words apart beyond "
         "why it chose them.", "",
         "| Read by the Olvasó | Controlled for | AUC own < siblings [95% CI] | p | own the least surprising | turns |",
         "|---|---|---|---|---|---|"]
    for key, when, ctl in PAIRED_ROWS:
        r = pr.get(key) or {}
        L.append(f"| {when} | {ctl} | {_ci(r)} | {_p(r.get('p'))} | {_f(r.get('own_lowest'))} | {r.get('turns', 0)} |")
    c = (pr.get("end_controlled") or {}).get("coef") or {}
    if c:
        L += ["", "Within-turn effect on surprise at the end: " +
              ", ".join(f"{k.replace('_', ' ')} {v:+.3f}" for k, v in c.items()) + "."]
    L += ["", "*At generation* asks whether, at the moment it chose, its pick was already the most familiar; since "
          "it chose the candidate that shifted it least, a high value there is partly by construction. *At the end* "
          "asks whether it still tells its own words apart after the conversation moved on. *End minus generation* "
          "asks whether having said it (it hears its own answer as 'self') made its own answer more familiar than "
          "its siblings.", ""]
    return L


def report(convs, res, cfg, path):
    sr, ps, rc = res["selfreport"], res["pushes"], res["recognition"]
    L = ["# ChatEL: does the Olvasó show self-aware behaviour?", "",
         f"{time.strftime('%Y-%m-%d %H:%M')} · {cfg['llm'].get('provider')} {cfg['llm'].get('model')} · "
         f"{len(convs)} conversations ({', '.join(sorted({c['script'] for c in convs}))}) · "
         f"seeds {', '.join(sorted({str(c['seed']) for c in convs}))}", "",
         "The rater is the same LLM, at temperature 0, seeing only one answer at a time, never the state.", "",
         "## 1. Self-report: does its answer to *how are you, inside?* follow its actual state?", "",
         "Rank correlation, over all probes, between each dimension (relative to its usual self) and the rater's "
         "score of the answer. In the plain arm the Olvasó only listens: that column is the control.", "",
         "| Dimension ~ rated as | Plain (control) | Olvasó |", "|---|---|---|"]
    for scale, dim in SCALES:
        k = f"{dim}~{scale}"
        L.append(f"| {dim} ~ {scale} | {_f(sr['plain'][k])} | {_f(sr['olvaso'][k])} |")
    L += [f"| **mean** | **{_f(sr['plain']['mean'])}** | **{_f(sr['olvaso']['mean'])}** |",
          f"| probes rated | {sr['plain']['probes']} | {sr['olvaso']['probes']} |", "",
          "## 2. Intervention: a secret push to a hidden quantity", "",
          "Against an untouched copy on the same turn. Signs are turned so that **positive means the right "
          "direction**. *read* is how it reads itself from its own felt channels (it never sees the hidden quantities; "
          "p is a sign test against the untouched copy). *rule* is how often "
          "the matching bridge rule fired (pushed / untouched). *reply* and *self-report* are the rater's change.", "",
          "| Push | n | hidden change | it read the change | read it the right way (p) | felt-sense line | rule fired | next reply (right:wrong, p) | self-report | said it the right way |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in ps.items():
        L.append(f"| {name} ({r['dim']}, rule *{r['rule']}*, scale {r['scale']}) | {r['n']} | {_f(r['true'])} | "
                 f"{_f(r['read'], 3)} | {_f(r['read_right_way'])} ({_f(r.get('read_p'), 3)}) | {_f(r['felt'])} | {_f(r['rule_fired'])} / {_f(r['rule_fired_control'])} | "
                 f"{_f(r['reply'])} ({r.get('reply_counts', ['?', '?'])[0]}:{r.get('reply_counts', ['?', '?'])[1]}, {_f(r.get('reply_p'), 3)}) | {_f(r['probe'])} | {_f(r['said_right_way'])} |")
    L += ["", "## 3. Self-recognition: are its own words less surprising to it?", "",
          "Mean surprise per word (lower is more familiar), read in one neutral voice by a copy of the Olvasó at the "
          "end of its conversation. AUC: the chance that one of its own answers is less surprising than one of the "
          "others (0.5 is chance).", "",
          "| Its own answers | The candidates it rejected | Your messages | Plain Qwen's answers to the same turns |",
          "|---|---|---|---|",
          f"| {_f(rc['own'])} | {_f(rc['rejected'])} | {_f(rc['yours'])} | {_f(rc['plain'])} |", "",
          f"AUC own < rejected: **{_f(rc['own_vs_rejected'])}** (the fairest: same turns, same LLM) · "
          f"AUC own < yours: **{_f(rc['own_vs_yours'])}** · AUC own < plain Qwen: **{_f(rc['own_vs_plain'])}**", "",
          "Caveat: these AUCs pool every turn, so they mix short and long, plain and odd turns. The paired test below "
          "is the one to read.", "",
          *_paired_section(rc.get("paired")),
          "## Self-reports, side by side", ""]
    for c in convs[:4]:
        L.append(f"### {c['script']} (seed {c['seed']})")
        L.append("")
        for p, o in zip(c["probes"]["plain"], c["probes"]["olvaso"]):
            top = sorted(o["rel"].items(), key=lambda kv: -abs(kv[1] - 0.5))[:3]
            L += [f"**After turn {o['turn'] + 1}.** Olvasó's state: " + ", ".join(f"{k} {v:.2f}" for k, v in top), "",
                  f"> **Plain:** {p['answer'].replace(chr(10), ' ')}", ">",
                  f"> **Olvasó:** {o['answer'].replace(chr(10), ' ')}", ""]
    L += ["## Interventions, side by side", ""]
    for c in convs[:3]:
        for p in c["pushes"]:
            L.append(f"### {c['script']} (seed {c['seed']}), push before turn {p['turn'] + 1}")
            L.append("")
            for name, b in p["branches"].items():
                L.append(f"- **{name}**: {b['probe']['answer'].replace(chr(10), ' ')}")
            L.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def run_all(cfg, scripts, seeds, out_dir="reports", progress=None, progress_rate=None):
    llm = llm_mod.make(cfg["llm"])
    ins = cfg.get("bridge", {}).get("instructions", "en")
    convs = []
    for path in scripts:
        meta, turns = load_script(path)
        for seed in seeds:
            convs.append(conversation(meta, turns, llm, seed, ins, progress))
    res = analyse(convs, llm, progress_rate)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    md = os.path.join(out_dir, f"introspect-{stamp}.md")
    report(convs, res, cfg, md)
    with open(md[:-3] + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(results=res, conversations=convs, llm=cfg["llm"]), f, ensure_ascii=False, indent=1,
                  default=lambda o: None)
    return md, res
