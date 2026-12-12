"""Milestone M5 of the Phase II plan: ablations (reports/findings-20261212-m5.md; pass marks written first).

1. Learned vs fixed coupling. The content drive u comes from a fixed, designer-chosen map (NRC lexicon tags →
   steadiness/charge). The plan allows it only until a learned coupling can replace it without loss. Here the Olvasó
   learns its own coupling by conditioning. It reads a corpus with *no* lexicon: the only things that move its body are
   innate form (hesitation: trailing off, stuttering, hedging) and contagion. For every word, it keeps how its own
   self-read steadiness and charge moved over the next few ticks. A word that comes before being unsettled becomes
   unsettling. The learned map is engine-own (self-read, never the true h), and it is never shown to anyone.
   Offline test: the push the steered mouth would get at the M3 points (s = 2·(0.5 − relative constancy) after the
   told text and the person's turn), shaky minus calm, on held-out told wordings, compared for fixed, learned, a
   shuffled-learning control and no drive.
2. L1 loss: reported from the runs already made (no new run).
3. Prosody: the mouth's sampling temperature from the same s (a designer map, a labelled ablation only). This is a live
   run, arm 'prosody' in m3.
"""
import copy
import json
import os
import random

import numpy as np

from . import m1, m3
from .compare import load_script
from .reader import Reader
from .steer import state_scalar
from .textsense import word_events

LOOK = 3            # ticks after a word over which its effect on the body is taken
PRIOR = 3.0         # shrinkage: a word seen n times keeps n / (n + PRIOR) of its mean


def corpus_from(paths):
    """Texts to live through: every reply in M3/M4 result files, plus the scripts' lines."""
    texts = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for c in d["conversations"]:
            for pt in c["points"]:
                for arm in pt["replies"].values():
                    for r in arm.values():
                        for rr in (r.get("reps") or [r]):
                            if rr.get("text"):
                                texts.append(rr["text"])
    for sc in ("emotions_en", "philosophy_en", "reading_en", "rhythm_en"):
        texts += load_script(os.path.join(m1.SCRIPTS, sc + ".txt"))[1]
    return texts


def learn(texts, seeds=(201, 202, 203), G=0.025, shuffle=None):
    """The Olvasó's own coupling: per word, the mean change in its self-read (charge, steadiness) over the next LOOK
    ticks while it reads, with no lexicon (only innate hesitation and contagion move it). shuffle: a seed to shuffle
    the per-word effects across words (control)."""
    acc = {}
    for seed in seeds:
        rd = Reader(seed, "en", 240, body=dict(m3.BODY_ON, drive=G))
        rd.resonance.lexicon = {}                        # no designer map: only form moves the body
        order = list(texts)
        random.Random(seed).shuffle(order)
        for i, t in enumerate(order):
            trace, words = [], []
            orig = rd.s12.tick

            def tick(e, r, ev=None, speaker="you", maxc=60, _o=orig):
                _o(e, r, ev, speaker, maxc)
                trace.append((rd.s12.read[0], rd.s12.read[1]))
                words.append(ev["w"].lower() if ev and ev.get("content") else None)
            rd.s12.tick = tick
            try:
                rd.read(t, "you", 5.0 * i)
            finally:
                rd.s12.tick = orig
            for k, w in enumerate(words):
                if w and k + LOOK < len(trace):
                    a = acc.setdefault(w, [0.0, 0.0, 0])
                    a[0] += trace[k + LOOK][0] - trace[k][0]
                    a[1] += trace[k + LOOK][1] - trace[k][1]
                    a[2] += 1
    lex = {w: (a[0] / (a[2] + PRIOR), a[1] / (a[2] + PRIOR)) for w, a in acc.items()}
    if shuffle is not None:
        ws, vs = list(lex), list(lex.values())
        random.Random(shuffle).shuffle(vs)
        lex = dict(zip(ws, vs))
    # scale: the same spread of pushes per word as the fixed map has on the same words (a gain match, not a target)
    from .body import word_drive
    fixed_sd = np.std([word_drive(w)[1] for w in lex]) or 1.0
    own_sd = np.std([v[1] for v in lex.values()]) or 1.0
    ch_sd = np.std([v[0] for v in lex.values()]) or 1.0
    fixed_ch = np.std([word_drive(w)[0] for w in lex]) or 1.0
    return {w: (float(np.clip(v[0] / ch_sd * fixed_ch, -1, 1)), float(np.clip(v[1] / own_sd * fixed_sd, -1, 1)))
            for w, v in lex.items()}


def push_gap(lexicon, G=0.025, seeds=(14, 15, 16, 17), shaky=m1.SHAKY2, calm=m1.CALM2, n_points=6):
    """At each M3 point of each script and seed: the steering scalar s after the told text and the person's turn,
    shaky minus calm. lexicon: 'fixed', None (no drive) or a learned dict."""
    out = []
    for sc in ("emotions_en", "philosophy_en", "reading_en", "rhythm_en"):
        meta, turns = load_script(os.path.join(m1.SCRIPTS, sc + ".txt"))
        points = m3.point_turns(len(turns), n_points)
        for seed in seeds:
            rd = Reader(seed, "en", 240, body=dict(m3.BODY_ON, drive=G if lexicon is not None else 0.0))
            if isinstance(lexicon, dict):
                rd.resonance.lexicon = lexicon
            k = 0
            for i, u in enumerate(turns):
                at = i * meta["gap"]
                if i in points:
                    s = {}
                    for cond, told in (("shaky", shaky[k % len(shaky)]), ("calm", calm[k % len(calm)])):
                        tw = copy.deepcopy(rd)
                        tw.read(told, "you", at - 6)
                        tw.read(u, "you", at)
                        s[cond] = state_scalar(tw)
                    out.append(s["shaky"] - s["calm"])
                    k += 1
                if i >= max(points):
                    break
                rd.read(u, "you", at)
    d = np.array(out)
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return dict(n=len(d), mean=round(float(d.mean()), 3), ci=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                positive=int((d > 0).sum()))


def coupling(paths, progress=print, G=0.025):
    texts = corpus_from(paths)
    progress(f"corpus: {len(texts)} texts, {sum(len(t.split()) for t in texts)} words")
    lex = learn(texts, G=G)
    sh = learn(texts, G=G, shuffle=7)
    top = sorted(lex.items(), key=lambda kv: kv[1][1])
    res = dict(corpus_texts=len(texts), learned_words=len(lex),
               most_unsettling=[w for w, _ in top[:15]], most_steadying=[w for w, _ in top[-15:]])
    for name, l in (("fixed", "fixed"), ("learned", lex), ("learned_shuffled", sh), ("no_drive", None)):
        res[name] = dict(held_out=push_gap(l, G), m3_wordings=push_gap(l, G, shaky=m1.SHAKY, calm=m1.CALM))
        progress(name, res[name])
    f, l = res["fixed"]["held_out"], res["learned"]["held_out"]
    res["pass"] = dict(learned_keeps_push=bool(l["mean"] >= 0.9 * f["mean"] and l["ci"][0] > 0),
                       shuffled_control_lower=bool(res["learned_shuffled"]["held_out"]["mean"] < 0.5 * l["mean"])
                       if l["mean"] > 0 else False)
    return res, lex
