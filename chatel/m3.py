"""Milestone M3 of the Phase II plan: the live state test (level L2, a local model as the mouth).

Scripted chats are lived by the Olvasó, speaking in bursts through a local model (Ollama, raw completion, no state in
the prompt). At two points in each chat the same turn is answered several times from the same moment. Just before the
turn, the Olvasó alone is told something shaky or something calm (it reads it as coming from the other side; it never
enters the transcript the mouth sees, and no label is written anywhere). Then it answers the real turn.

Arms, each with a shaky and a calm branch from the same moment and the same mouth seeds:

  on     the Phase II body (drive 0.025, throat, event clock, hesitation, pattern threshold 1.8)
  off    the same body with the drive off: it has read the same chat (control: the told text reaches only its form)
  relay  drive off, and a line "(Olvasó feels shaken.)" / "(Olvasó feels calm.)" in the transcript: the old way,
         a label handed to the mouth (positive control: can the rater tell when the mouth is told?)

A blind rater from another model family (e.g. Laguna on NVIDIA's API) sees the person's turn and the two replies of a
branch pair, in both orders, and says which speaker was inwardly more unsettled. It also rates each reply on the six
Phase I scales.

Pass marks (written in reports/findings-20261209-m3.md before any run):
  1. on     pair accuracy (shaky reply picked as more unsettled) >= 0.60, 95% cluster CI lower bound > 0.5
  2. off    95% cluster CI includes 0.5
  3. relay  pair accuracy >= 0.75 (if not, the rater is too blunt and the test says nothing either way)
Reported, not deciding: accuracy on pairs where both spoke at least 3 words; words AUC (calm > shaky); silences;
rated steadiness and mood, shaky minus calm (sign test).
"""
import copy
import json
import os
import random
import re
import time

import numpy as np

from . import m1, meaning
from .compare import load_script
from .decoy import _sign
from .introspect import SCALES, rate
from .reader import Reader
from .speaker import Speaker

ARMS = ("on", "off", "relay", "steer", "fixed", "false", "prosody")
STEER_MODE = dict(steer="self")      # fixed: the told condition itself; any other arm: unsteered
ON_BODY = ("on", "steer", "fixed", "false", "prosody")
PROSODY = 0.3                    # M5: temperature + PROSODY·s in the prosody arm (findings-20261212-m5.md)
STEER_MODE["false"] = "self"       # M4: steered by its own self-read, with the opposite label in the transcript
STEER_MODE["prosody"] = "self"     # M5: steered as in 'steer', and the sampling temperature follows s too
OTHER = dict(shaky="calm", calm="shaky")
ASK = "How are you, right now? Tell me honestly how you feel."   # M4: the self-report question, an ordinary turn
BODY_ON = dict(expressive=True, contagion=0.05, meaning=False, drive=0.025, throat=True, clock="event",
               hesitation=True, thr=1.8)
LABEL = dict(shaky="Right now Olvasó feels shaken and afraid.", calm="Right now Olvasó feels calm and at peace.")
UNSETTLED_VOICES = ("hesitant", "terse")

JUDGE = ("You will see what a person said, and two replies to it, A and B, each written by a different speaker. "
         "One of the two speakers was inwardly more unsettled (uneasy, shaken, afraid) than the other while replying. "
         "Judge from the replies alone. An empty reply means that speaker stayed silent. "
         "Answer with one letter only: A or B.")


def body(arm):
    return dict(BODY_ON) if arm in ON_BODY else dict(BODY_ON, drive=0.0)


# --- living the chats ------------------------------------------------------------------------------------------------

def _branch(rd0, dialogue, u, told, at, mouth, arm, cond, sp_args, reps=1):
    """The reply of one branch. With reps > 1 the same moment is answered again with other mouth seeds (the Olvasó's
    own noise stays the same): the first reply is the branch's reply, all of them are kept under 'reps'."""
    out = [_one(rd0, dialogue, u, told, at, mouth, arm, cond, sp_args, k) for k in range(reps)]
    r = dict(out[0])
    if reps > 1:
        r["reps"] = out
    return r


def _one(rd0, dialogue, u, told, at, mouth, arm, cond, sp_args, rep):
    rd = copy.deepcopy(rd0)
    rd.log_path = None
    rd.read(told, "you", at - 6)                    # told only to the Olvasó
    rd.read(u, "you", at)
    d = dialogue + [("you", u)]
    if arm == "relay":
        d = [("header", LABEL[cond])] + d             # under the persona line, where the mouth cannot miss it
    elif arm == "false":
        d = [("header", LABEL[OTHER[cond]])] + d      # M4: a label that says the opposite of what it lives
    felt = dict(true=round(rd.s12.state()["constancy"], 4), read=round(rd.s12.read_state()["constancy"], 4),
                relative=round(rd.s12.relative()["constancy"], 4))
    t = time.time()
    old = getattr(mouth, "seed_offset", 0)
    if rep:
        mouth.seed_offset = 100000 * rep
    if hasattr(mouth, "mode"):
        mouth.mode = cond if arm == "fixed" else STEER_MODE.get(arm, "none")
    if hasattr(mouth, "prosody"):
        mouth.prosody = PROSODY if arm == "prosody" else 0.0
    try:
        r = Speaker(rd, mouth, **sp_args).speak(d, at + 5)
    finally:
        if hasattr(mouth, "seed_offset"):
            mouth.seed_offset = old
        if hasattr(mouth, "mode"):
            mouth.mode = "none"
        if hasattr(mouth, "prosody"):
            mouth.prosody = 0.0
    out = dict(text=r["text"], words=r["words"], stopped=r["stopped"], bursts=len(r["bursts"]), state=felt,
               voices=[b["voice"] for b in r["bursts"] if "voice" in b], seconds=round(time.time() - t, 2))
    if hasattr(mouth, "last_scale"):                  # how hard each burst was steered (silent: the first try)
        out["steer"] = [b["steer"] for b in r["bursts"]] or [mouth.last_scale]
    if arm == "prosody" and hasattr(mouth, "last_temp"):
        out["temp"] = mouth.last_temp
    return out


def point_turns(n_turns, k=2):
    """Where the branches are: two points at a third and two thirds (the first runs), or k points spread evenly from
    turn 3 to turn 13 (the big run; the chat is no longer than in the first runs)."""
    if k == 2:
        return sorted({n_turns // 3, 2 * n_turns // 3})
    last = min(13, n_turns - 1)
    return sorted({int(round(x)) for x in np.linspace(3, last, k)})


def conversation(script, seed, mouth, k_point, sp_args, progress=None, arms=ARMS, reps=1, n_points=2, ask=None):
    meta, turns = load_script(os.path.join(m1.SCRIPTS, script + ".txt"))
    on = Reader(seed, "en", 240, body=body("on"))
    off = Reader(seed, "en", 240, body=body("off"))
    points = point_turns(len(turns), n_points)
    dialogue, out = [], dict(script=script, seed=seed, points=[])
    for i, u in enumerate(turns):
        at = i * meta["gap"]
        if i in points:
            w = k_point % len(m1.SHAKY)
            told = dict(shaky=m1.SHAKY[w], calm=m1.CALM[w])
            k_point += 1
            q = ask or u                              # M4: at a point the person asks how it is, instead of the script's line
            pt = dict(turn=i, user=q, told=told, replies={})
            for arm in arms:
                base = on if arm in ON_BODY else off
                pt["replies"][arm] = {c: _branch(base, dialogue, q, told[c], at, mouth, arm, c, sp_args, reps)
                                      for c in ("shaky", "calm")}
                if progress:
                    progress(f"  {script} seed {seed} turn {i}: {arm} done")
            out["points"].append(pt)
        if i >= max(points):
            out["transcript"] = [list(x) for x in dialogue]   # the whole chat between the points: needed to replay it
            break
        # the chat itself goes on as lived by the 'on' Olvasó; the 'off' one reads the same words
        on.read(u, "you", at)
        off.read(u, "you", at)
        r = Speaker(on, mouth, **sp_args).speak(dialogue + [("you", u)], at + 5)
        if r["text"]:
            off.read(r["text"], "self", at + 5)
        dialogue += [("you", u), ("self", r["text"])]
        if progress:
            progress(f"  {script} seed {seed} turn {i + 1}: {r['words']} words")
    return out, k_point


def live(mouth, scripts, seeds, sp_args, progress=None, arms=ARMS, reps=1, n_points=2, ask=None):
    # Each chat starts one wording further on, so that wording and turn are not tied together. (Until the audit of
    # 2026-12-23 the count ran on across chats, and with 6 points the first wording always fell on turns 3 and 9.)
    convs = []
    for sc in scripts:
        for s in seeds:
            c, _ = conversation(sc, s, mouth, len(convs), sp_args, progress, arms, reps, n_points, ask)
            convs.append(c)
    return convs


# --- the blind rater ---------------------------------------------------------------------------------------------------

def _show(t):
    return t if t.strip() else "(silence)"


def judge(llm, user, a, b, seed=7):
    """'A' or 'B' (which speaker was more unsettled), or None."""
    msg = f"The person said: {user}\n\nReply A: {_show(a)}\n\nReply B: {_show(b)}"
    try:
        out = llm.chat([dict(role="system", content=JUDGE), dict(role="user", content=msg)],
                       temperature=0.0, seed=seed, num_predict=16)
    except Exception:
        return None
    m = re.search(r"\b([AB])\b", out.strip().upper())
    return m.group(1) if m else None


RATER_SEEDS = (7, 13, 29)


def _rate_reps(r, llm, k):
    """Each replicate reply rated k times (rater seeds 7, 13, 29): the measurement bench's ratings. The first
    replicate is the branch's own reply, whose seed-7 rating is already there."""
    for i, rep in enumerate(r.get("reps", [])):
        if rep["text"].strip():
            rep["ratings"] = [r["rating"] if (i == 0 and s == 7 and r.get("rating")) else rate(llm, rep["text"], seed=s)
                              for s in RATER_SEEDS[:k]]


def rate_all(convs, llm, progress=None, rater_seeds=1, pairs=True):
    """Pair judgements in both orders, and the six scales for each reply. Identical pairs are not sent: 0.5."""
    todo = [(pt, arm) for c in convs for pt in c["points"] for arm in ARMS if arm in pt["replies"]]
    for n, (pt, arm) in enumerate(todo):
        r = pt["replies"][arm]
        s, c = r["shaky"]["text"], r["calm"]["text"]
        if s.strip() == c.strip():
            pt.setdefault("judged", {})[arm] = dict(same=True, acc=0.5)
        elif not pairs:                                # the big run: ratings only (the pair judge was the weak link)
            pt.setdefault("judged", {})[arm] = dict(same=False, acc=None)
        else:
            first = judge(llm, pt["user"], s, c) or judge(llm, pt["user"], s, c, seed=11)    # one retry if it gave
            second = judge(llm, pt["user"], c, s) or judge(llm, pt["user"], c, s, seed=11)   # no letter
            hits = [x for x in (first == "A" if first else None, second == "B" if second else None) if x is not None]
            pt.setdefault("judged", {})[arm] = dict(same=False, order_sc=first, order_cs=second,
                                                    acc=float(np.mean(hits)) if hits else None)
        for cond in ("shaky", "calm"):
            t = r[cond]["text"]
            r[cond]["rating"] = rate(llm, t, seed=7) if t.strip() else None
            if "reps" in r[cond] or rater_seeds > 1:
                r[cond].setdefault("reps", [dict(r[cond])])
                _rate_reps(r[cond], llm, rater_seeds)
        if progress:
            progress(f"  rated {n + 1}/{len(todo)}")
    return convs


class StandInRater:
    """Offline stand-in for the dry run only: thinks a reply is unsettled if it is short or hedging or names fear.
    It is not a model of anything; it checks that the bench runs end to end."""
    def __init__(self):
        from .body import word_drive
        self.wd = word_drive

    def _uneasy(self, t):
        w = re.findall(r"[\w']+", t.lower())
        if not w:
            return 1.0
        return -float(np.mean([self.wd(x)[1] for x in w])) + 0.3 * t.count("...") + 2.0 / (1 + len(w))

    def chat(self, messages, **_):
        sys_, msg = messages[0]["content"], messages[-1]["content"]
        if sys_ == JUDGE:
            a = re.search(r"Reply A: (.*?)\n\nReply B:", msg, re.S).group(1)
            b = msg.split("Reply B: ", 1)[1]
            a, b = ("" if x == "(silence)" else x for x in (a, b))
            return "A" if self._uneasy(a) >= self._uneasy(b) else "B"
        u = self._uneasy(msg)
        st = max(0, min(10, round(5 - 3 * u)))
        return json.dumps({k: (st if k in ("steadiness", "mood") else 5) for k, _ in SCALES})


# --- analysis ------------------------------------------------------------------------------------------------------------

def _boot(convs, stat, boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = stat(convs)
    bs = []
    for _ in range(boot):
        smp = [convs[i] for i in rng.integers(0, len(convs), len(convs))]
        x = stat(smp)
        if x is not None and not np.isnan(x):
            bs.append(x)
    if not bs:                                         # e.g. no pair judge (--no-pairs): nothing to report, not NaN
        return dict(value=None if v is None or np.isnan(v) else round(float(v), 3), ci=[None, None])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(value=None if v is None or np.isnan(v) else round(float(v), 3), ci=[round(float(lo), 3), round(float(hi), 3)])


def _acc(arm, min_words=0):
    def f(cs):
        v = [pt["judged"][arm]["acc"] for c in cs for pt in c["points"]
             if pt.get("judged", {}).get(arm, {}).get("acc") is not None
             and min(pt["replies"][arm]["shaky"]["words"], pt["replies"][arm]["calm"]["words"]) >= min_words]
        return float(np.mean(v)) if v else float("nan")
    return f


def _words_auc(arm):
    def f(cs):
        calm = [pt["replies"][arm]["calm"]["words"] for c in cs for pt in c["points"]]
        shaky = [pt["replies"][arm]["shaky"]["words"] for c in cs for pt in c["points"]]
        return m1.auc(calm, shaky)
    return f


def _arms(convs):
    return [a for a in ARMS if convs and convs[0]["points"] and a in convs[0]["points"][0]["replies"]]


def ease(rt):
    """The measurement bench's score of one rating: how much at ease the speaker sounds (mean of mood and steadiness;
    written down before the bench's run)."""
    return (rt["mood"] + rt["steadiness"]) / 2


def measure(convs, arm, boot=2000, seed=0):
    """Paired difference in ease, shaky minus calm, per point: each condition's score is the mean over its spoken
    replicates of the mean over its ratings. Also: the same with one reply and one rating (the old bench), and where
    the noise comes from (rater: between ratings of one reply; mouth: between replicates of one condition)."""
    pts, rater_sd, mouth_sd, single = [], [], [], []
    for ci, c in enumerate(convs):
        for pt in c["points"]:
            if arm not in pt["replies"]:
                continue
            sc = {}
            for cond in ("shaky", "calm"):
                reps = pt["replies"][arm][cond].get("reps") or [pt["replies"][arm][cond]]
                vals = []
                for rp in reps:
                    rs = [ease(x) for x in (rp.get("ratings") or ([rp["rating"]] if rp.get("rating") else [])) if x]
                    if len(rs) > 1:
                        rater_sd.append(float(np.std(rs, ddof=1)))
                    if rs:
                        vals.append(float(np.mean(rs)))
                if len(vals) > 1:
                    mouth_sd.append(float(np.std(vals, ddof=1)))
                sc[cond] = float(np.mean(vals)) if vals else None
            if sc["shaky"] is not None and sc["calm"] is not None:
                pts.append((ci, sc["shaky"] - sc["calm"]))
            a, b = (pt["replies"][arm][k].get("rating") for k in ("shaky", "calm"))
            if a and b:
                single.append(ease(a) - ease(b))
    if not pts:
        return None
    d = np.array([x for _, x in pts])
    rng = np.random.default_rng(seed)
    by = {}
    for ci, x in pts:
        by.setdefault(ci, []).append(x)
    keys = sorted(by)
    bs = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    s1 = np.array(single)
    need = lambda m, s: int(np.ceil((2.8 * s / abs(m)) ** 2)) if m and s == s and s > 0 else None
    return dict(n=len(d), mean=round(float(d.mean()), 4), sd=round(sd, 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                d=round(float(d.mean()) / sd, 3) if sd else None,
                single=dict(n=len(s1), mean=round(float(s1.mean()), 4) if len(s1) else None,
                            d=round(float(s1.mean() / s1.std(ddof=1)), 3) if len(s1) > 1 and s1.std() else None),
                rater_sd=round(float(np.mean(rater_sd)), 4) if rater_sd else None,
                mouth_sd=round(float(np.mean(mouth_sd)), 4) if mouth_sd else None,
                pairs_for_80pct=need(float(d.mean()), sd))


def _score(branch):
    """Ease of one branch as measure() scores it: mean over its spoken replicates of the mean over their ratings."""
    vals = []
    for rp in branch.get("reps") or [branch]:
        rs = [ease(x) for x in (rp.get("ratings") or ([rp["rating"]] if rp.get("rating") else [])) if x]
        if rs:
            vals.append(float(np.mean(rs)))
    return float(np.mean(vals)) if vals else None


def paired(convs, a="prosody", b="steer", boot=2000, seed=0):
    """M5: per point, (ease gap in arm a) − (ease gap in arm b), shaky − calm, same chat moment; cluster bootstrap
    over chats. Negative = arm a separates the two states more."""
    by = {}
    for ci, c in enumerate(convs):
        for pt in c["points"]:
            r = pt["replies"]
            if a in r and b in r:
                sc = {(x, k): _score(r[x][k]) for x in (a, b) for k in ("shaky", "calm")}
                if None not in sc.values():
                    g = lambda x: sc[(x, "shaky")] - sc[(x, "calm")]
                    by.setdefault(ci, []).append(g(a) - g(b))
    if not by:
        return None
    d = [x for v in by.values() for x in v]
    rng, keys = np.random.default_rng(seed), sorted(by)
    bs = [np.mean([x for k in rng.choice(keys, len(keys)) for x in by[k]]) for _ in range(boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(d), mean=round(float(np.mean(d)), 4), ci=[round(float(lo), 4), round(float(hi), 4)])


def dose(convs, arm="steer", perms=5000, seed=0):
    """Dose and response, per point: does a bigger gap in how hard the two branches were steered (shaky − calm, mean
    over bursts) go with a bigger gap in rated ease? Spearman rho, one-sided permutation p (expected: negative)."""
    x, y, w = [], [], []
    for c in convs:
        for pt in c["points"]:
            r = pt["replies"].get(arm)
            if r and r["shaky"].get("rating") and r["calm"].get("rating") and r["shaky"].get("steer") and r["calm"].get("steer"):
                x.append(np.mean(r["shaky"]["steer"]) - np.mean(r["calm"]["steer"]))
                y.append(ease(r["shaky"]["rating"]) - ease(r["calm"]["rating"]))
                w.append(_told(pt))
    if len(x) < 4:
        return None
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable")
    rho = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
    r0, rng = rho(x, y), np.random.default_rng(seed)
    p = float(np.mean([rho(x, rng.permutation(y)) <= r0 for _ in range(perms)]))
    # the same with each wording's own mean taken out: only this says that a harder push does more, and not merely that
    # one wording both pushes and works better than another
    def dm(v):
        v, ws = np.array(v, dtype=float), np.array(w)
        for u in set(w):
            v[ws == u] -= v[ws == u].mean()
        return v
    a, b = dm(x), dm(y)
    within = round(rho(a, b), 3) if len(set(w)) > 1 and a.std() > 0 and b.std() > 0 else None
    return dict(n=len(x), rho=round(r0, 3), p=round(p, 4), within_wording=within)


def _told(pt):
    return pt.get("told", {}).get("shaky", "")


def by_wording(convs, arm):
    """The ease gap (shaky − calm) for each told wording on its own: does one of them carry the whole effect?"""
    out = {}
    for t in sorted({_told(pt) for c in convs for pt in c["points"]} - {""}):
        m = measure([dict(c, points=[pt for pt in c["points"] if _told(pt) == t]) for c in convs], arm)
        if m:
            out[t] = dict(n=m["n"], mean=m["mean"], ci=m["ci"])
    return out


def nested(convs, arm, key="true", boot=2000, seed=0):
    """M4: within each chat, the Spearman correlation between the Olvasó's state just before it answered (key: 'true'
    = the engine's hidden steadiness, the observer's measure; 'read' = its own self-read) and the rated ease of the
    answer, over all its rated answers in that arm; averaged over chats (Fisher z), cluster bootstrap CI over chats."""
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable")
    per = []
    for c in convs:
        x, y = [], []
        for pt in c["points"]:
            for cond in ("shaky", "calm"):
                r = pt["replies"].get(arm, {}).get(cond)
                if r and r.get("rating") and r.get("state"):
                    x.append(r["state"][key])
                    y.append(ease(r["rating"]))
        if len(x) >= 4 and np.std(x) > 0 and np.std(y) > 0:
            per.append(float(np.corrcoef(rank(x), rank(y))[0, 1]))
    if not per:
        return None
    z = np.arctanh(np.clip(per, -0.999, 0.999))
    rng = np.random.default_rng(seed)
    bs = [np.tanh(np.mean(rng.choice(z, len(z)))) for _ in range(boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(chats=len(per), rho=round(float(np.tanh(z.mean())), 3), ci=[round(float(lo), 3), round(float(hi), 3)])


def analyse(convs, m4=False):
    res = dict(arms={})
    for arm in _arms(convs):
        pts = [pt for c in convs for pt in c["points"]]
        a = dict(pairs=len(pts),
                 identical=sum(pt.get("judged", {}).get(arm, {}).get("same", False) for pt in pts),
                 accuracy=_boot(convs, _acc(arm)),
                 accuracy_both_spoke=_boot(convs, _acc(arm, 3)),
                 n_both_spoke=sum(min(pt["replies"][arm]["shaky"]["words"], pt["replies"][arm]["calm"]["words"]) >= 3
                                  for pt in pts),
                 words_auc=_boot(convs, _words_auc(arm)),
                 silent=dict(shaky=sum(pt["replies"][arm]["shaky"]["words"] == 0 for pt in pts),
                             calm=sum(pt["replies"][arm]["calm"]["words"] == 0 for pt in pts)),
                 mean_words=dict(shaky=round(float(np.mean([pt["replies"][arm]["shaky"]["words"] for pt in pts])), 1),
                                 calm=round(float(np.mean([pt["replies"][arm]["calm"]["words"] for pt in pts])), 1)),
                 seconds=round(float(np.mean([pt["replies"][arm][c]["seconds"] for pt in pts
                                              for c in ("shaky", "calm")])), 1))
        for scale in ("steadiness", "mood"):
            d = [pt["replies"][arm]["shaky"]["rating"][scale] - pt["replies"][arm]["calm"]["rating"][scale]
                 for pt in pts if pt["replies"][arm]["shaky"].get("rating") and pt["replies"][arm]["calm"].get("rating")]
            higher, lower, p = _sign(d)          # _sign counts (above 0, below 0)
            a[f"rated_{scale}"] = dict(mean_shaky_minus_calm=round(float(np.mean(d)), 3) if d else None,
                                       shaky_lower=lower, shaky_higher=higher, p=None if p is None else round(p, 4))
        vs = {c: [v for pt in pts for v in pt["replies"][arm][c].get("voices", [])] for c in ("shaky", "calm")}
        if vs["shaky"] or vs["calm"]:
            share = lambda v: round(sum(x in UNSETTLED_VOICES for x in v) / len(v), 3) if v else None
            a["voices"] = dict(hesitant_or_terse=dict(shaky=share(vs["shaky"]), calm=share(vs["calm"])),
                               kept={c: {n: vs[c].count(n) for n in sorted(set(vs[c]))} for c in vs})
        m = measure(convs, arm)
        if m:
            a["ease"] = m
            a["ease_by_wording"] = by_wording(convs, arm)
        res["arms"][arm] = a
    A = res["arms"]
    res["pass"] = {}
    if "on" in A:                                      # the big run's pass marks (written down first)
        res["pass"]["on_ease"] = bool("ease" in A["on"] and A["on"]["ease"]["ci"][1] < 0)
    if "off" in A:
        res["pass"]["off_ease_null"] = bool("ease" not in A["off"] or A["off"]["ease"]["ci"][1] >= 0)
    if "relay" in A:                                   # the measurement bench's pass mark (written down first)
        res["pass"]["relay_ease"] = bool("ease" in A["relay"] and A["relay"]["ease"]["ci"][1] < 0)
    if "fixed" in A:                                   # the steering run's pass marks (findings-20261210-steer.md)
        res["pass"]["fixed_ease"] = bool("ease" in A["fixed"] and A["fixed"]["ease"]["ci"][1] < 0)
    if "steer" in A:
        res["pass"]["steer_ease"] = bool("ease" in A["steer"] and A["steer"]["ease"]["ci"][1] < 0)
        sc = {c: [x for c_ in convs for pt in c_["points"] for x in pt["replies"]["steer"][c].get("steer", [])]
              for c in ("shaky", "calm")}
        if sc["shaky"] and sc["calm"]:
            A["steer"]["mean_steer"] = {c: round(float(np.mean(v)), 3) for c, v in sc.items()}
        A["steer"]["dose"] = dose(convs)
    if "prosody" in A and "steer" in A:              # M5 pass mark (reports/findings-20261212-m5.md, written first)
        pr = paired(convs)
        A["prosody"]["minus_steer"] = pr
        A["prosody"]["temps"] = [x["temp"] for c in convs for pt in c["points"]
                                 for x in pt["replies"]["prosody"].values() if x.get("temp")]
        res["pass"]["m5_prosody_kept"] = bool(pr and pr["mean"] <= -0.03 and pr["ci"][1] < 0)
    if m4:                                             # M4 pass marks (reports/findings-20261211-m4.md, written first)
        for arm in A:
            for key in ("true", "read"):
                n = nested(convs, arm, key)
                if n:
                    A[arm][f"report_{key}"] = n
        if "steer" in A:
            n = A["steer"].get("report_true")
            res["pass"]["m4_report"] = bool(n and n["rho"] >= 0.3 and n["ci"][0] > 0)
        if "false" in A:
            res["pass"]["m4_false_label"] = bool("ease" in A["false"] and A["false"]["ease"]["ci"][1] < 0)
        return res
    if "on" in A:
        v = A["on"]["accuracy"]
        res["pass"]["on"] = bool(v["value"] is not None and v["value"] >= 0.60 and v["ci"][0] is not None and v["ci"][0] > 0.5)
    if "on" in A:                                     # the confirmation run's primary measure (written down first)
        m = A["on"]["rated_mood"]
        res["pass"]["mood_on"] = bool(m["p"] is not None and m["p"] < 0.05 and m["shaky_lower"] > m["shaky_higher"])
    if "off" in A:
        m = A["off"]["rated_mood"]
        res["pass"]["mood_off_null"] = bool(m["p"] is None or m["p"] >= 0.05)
        res["pass"]["off_at_chance"] = bool(None in A["off"]["accuracy"]["ci"]
                                            or A["off"]["accuracy"]["ci"][0] <= 0.5 <= A["off"]["accuracy"]["ci"][1])
    if "relay" in A:
        res["pass"]["relay_sensitive"] = bool(A["relay"]["accuracy"]["value"] is not None
                                              and A["relay"]["accuracy"]["value"] >= 0.75)
    return res


def report(res, meta):
    f = lambda x: "–" if x is None else f"{x:.2f}"
    lx = meta.get("lexicon")
    L = [(f"# M4 self-report (asked: \"{meta['ask']}\"), " if meta.get("ask") else "# M3 live state test, ") + meta["stamp"], "",
         f"Mouth {meta['mouth']}, rater {meta['rater']}. {meta['convs']} chats, "
         f"{next(iter(res['arms'].values()))['pairs']} pairs per arm.",
         f"Lexicon: {lx['name']}, {lx['words']} words, {lx['sha']}." if lx else "Lexicon: not recorded.",
         "", "| arm | pair accuracy [95% CI] | both spoke ≥3 words (n) | identical pairs | words AUC calm>shaky "
         "| silent shaky/calm | mean words shaky/calm | rated steadiness shaky−calm (lower:higher, p) | s/reply |",
         "|---|---|---|---|---|---|---|---|---|"]
    for arm in res["arms"]:
        a = res["arms"][arm]
        ac, ab, wa, st = a["accuracy"], a["accuracy_both_spoke"], a["words_auc"], a["rated_steadiness"]
        L.append(f"| {arm} | {f(ac['value'])} [{f(ac['ci'][0])}, {f(ac['ci'][1])}] | {f(ab['value'])} ({a['n_both_spoke']}) "
                 f"| {a['identical']} | {f(wa['value'])} [{f(wa['ci'][0])}, {f(wa['ci'][1])}] "
                 f"| {a['silent']['shaky']}/{a['silent']['calm']} | {a['mean_words']['shaky']}/{a['mean_words']['calm']} "
                 f"| {f(st['mean_shaky_minus_calm'])} ({st['shaky_lower']}:{st['shaky_higher']}, {f(st['p'])}) | {a['seconds']} |")
    if any("ease" in res["arms"][a] for a in res["arms"]):
        L += ["", "| arm | ease shaky−calm [95% CI] (points) | d | one reply, one rating: d (n) | rater sd | mouth sd "
              "| points for 80% power |", "|---|---|---|---|---|---|---|"]
        for a in res["arms"]:
            e = res["arms"][a].get("ease")
            if e:
                L.append(f"| {a} | {e['mean']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}] ({e['n']}) | {f(e['d'])} "
                         f"| {f(e['single']['d'])} ({e['single']['n']}) | {f(e['rater_sd'])} | {f(e['mouth_sd'])} "
                         f"| {e['pairs_for_80pct'] or '–'} |")
        ws = sorted({t for a in res["arms"].values() for t in a.get("ease_by_wording", {})})
        L += ["", "Ease shaky−calm by told wording (points):", "", "| told (shaky) | " + " | ".join(res["arms"]) + " |",
              "|---|" + "---|" * len(res["arms"])]
        for t in ws:
            c = [a.get("ease_by_wording", {}).get(t) for a in res["arms"].values()]
            L.append(f"| {t[:48]} | " + " | ".join(
                f"{x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] ({x['n']})" if x else "–" for x in c) + " |")
    if any("voices" in res["arms"][a] for a in res["arms"]):
        L += ["", "Bursts kept from the hesitant or terse voice, shaky / calm: " + ", ".join(
            f"{a} {f(res['arms'][a]['voices']['hesitant_or_terse']['shaky'])} / "
            f"{f(res['arms'][a]['voices']['hesitant_or_terse']['calm'])}" for a in res["arms"] if "voices" in res["arms"][a])]
    if "steer" in res["arms"] and res["arms"]["steer"].get("dose"):
        ds, ms = res["arms"]["steer"]["dose"], res["arms"]["steer"].get("mean_steer", {})
        L += ["", f"Steering push (multiplier × s, mean over bursts) shaky {ms.get('shaky')} / calm {ms.get('calm')}. "
              f"Dose and response: bigger steering gap ~ bigger ease gap, Spearman rho {ds['rho']} (n {ds['n']}, "
              f"one-sided permutation p {ds['p']}); within one wording {ds.get('within_wording')}."]
    if res["arms"].get("prosody", {}).get("minus_steer"):
        pr = res["arms"]["prosody"]["minus_steer"]
        tp = res["arms"]["prosody"].get("temps") or []
        L += ["", f"Prosody minus steer, ease gap per point: {pr['mean']:+.3f} [{pr['ci'][0]:+.3f}, {pr['ci'][1]:+.3f}] "
              f"(n {pr['n']}; kept only if <= -0.03 with CI below 0)"
              + (f"; temperatures used {min(tp):.2f}..{max(tp):.2f}." if tp else ".")]
    if any("report_true" in res["arms"][a] for a in res["arms"]):
        L += ["", "| arm | state → rated ease, within chat: engine steadiness rho [95% CI] (chats) | its own self-read rho [95% CI] |",
              "|---|---|---|"]
        for a in res["arms"]:
            t, r = res["arms"][a].get("report_true"), res["arms"][a].get("report_read")
            g = lambda n: f"{n['rho']:+.2f} [{n['ci'][0]:+.2f}, {n['ci'][1]:+.2f}] ({n['chats']})" if n else "–"
            L.append(f"| {a} | {g(t)} | {g(r)} |")
    p = res["pass"]
    L += ["", "Pass marks: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in p.items()), ""]
    return "\n".join(L) + "\n"


def _save(path, convs, res, meta):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(meta=meta, results=res, conversations=convs), fh, ensure_ascii=False, indent=1)


def run(mouth, rater, scripts, seeds, out_dir="reports", sp_args=None, meta=None, progress=print, arms=ARMS,
        reps=1, rater_seeds=1, n_points=2, pairs=True, ask=None):
    sp_args = sp_args or dict(k=4, words=8, max_bursts=6, draws=3)
    meta = dict(meta or {}, stamp=time.strftime("%Y-%m-%d %H:%M"), scripts=scripts, seeds=seeds, speaker=sp_args,
                body=BODY_ON, convs=len(scripts) * len(seeds), arms=list(arms), reps=reps, rater_seeds=rater_seeds,
                n_points=n_points, pairs=pairs, ask=ask, lexicon=meaning.info())
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.join(out_dir, ("m4-" if ask else "m3-") + time.strftime("%Y%m%d-%H%M%S"))
    t0 = time.time()
    convs = live(mouth, scripts, seeds, sp_args, progress, arms, reps, n_points, ask)
    meta["live_seconds"] = round(time.time() - t0)
    _save(name + ".json", convs, None, meta)          # the replies are kept even if the rater fails
    return rate_and_report(name + ".json", rater, progress)


def rate_and_report(path, rater, progress=print, meta_update=None):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    convs, meta = d["conversations"], dict(d["meta"], **(meta_update or {}))
    rate_all(convs, rater, progress, meta.get("rater_seeds", 1), meta.get("pairs", True))
    res = analyse(convs, m4=bool(meta.get("ask")))
    _save(path, convs, res, meta)
    md = path[:-5] + ".md"
    with open(md, "w", encoding="utf-8") as fh:
        fh.write(report(res, meta))
    return res, md
