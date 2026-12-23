"""Is it the Olvasó, or a word counter? (reports/findings-20261223-rival.md: plan and pass marks, written first.)

Offline: compares the number that steers the mouth (steer.state_scalar) with the same number from a Counter, which has
the word drive, a leak and the Olvasó's own way of learning what is usual, but no engine. No LLM, no rater.
"""
import copy
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from endolexis.rng import ORng

from . import m1, m3, meaning
from .body import Resonance, TICK_S, hesitation_marks
from .compare import load_script
from .reader import Reader
from .self12 import MSG_HORIZON, SD_FLOOR
from .steer import state_scalar
from .textsense import word_events

SCRIPTS = ("emotions_en", "philosophy_en", "reading_en", "rhythm_en")
REST = 0.7
WARM = 6
SOOTHE = ["I am here. It is quiet and safe, and I feel calm.", "All is well. I am at peace, settled here with you."]
SHAKEN = ["I... I don't know. I am afraid, I tremble.", "Something is wrong... I am lost, I panic."]
TRAIN, TEST, DRAWS = (21, 22, 23, 24), (31, 32, 33, 34, 35, 36), 3
VISIBLE = 0.2


@lru_cache(maxsize=4096)
def _pushes(text, lexicon):
    """The steadiness push of each word of a text, fading as in the body (lexicon: only the key of the cache)."""
    evs, res = word_events(text, "en"), Resonance()
    return tuple(res.word(ev["w"], mark)[1] for ev, mark in zip(evs, hesitation_marks(evs)))


class Counter:
    """A leaky count of emotional words that knows what is usual for it. gain: push per word; leak: how much of the
    distance from rest is kept per word (or quiet tick); smooth: how fast its reading follows its level."""

    def __init__(self, gain=0.025, leak=0.98, smooth=0.1):
        self.gain, self.leak, self.smooth = gain, leak, smooth
        self.level = self.reading = self.mean = REST
        self.var, self.n, self.last_at = SD_FLOOR ** 2, 0, None

    def read(self, text, speaker="you", at=None):
        if at is not None and self.last_at is not None and at > self.last_at:
            self.level = REST + (self.level - REST) * self.leak ** round((at - self.last_at) / TICK_S)
        for u in _pushes(text, meaning.info()["name"]):
            self.level = min(1.0, max(0.0, REST + (self.level - REST) * self.leak + self.gain * u))
            self.reading += self.smooth * (self.level - self.reading)
        self.n += 1                                      # Self12._stats, for this one number
        a = max(1.0 / self.n, 1.0 / MSG_HORIZON)
        d = self.reading - self.mean
        self.mean += a * d
        self.var = (1 - a) * (self.var + a * d * d)
        if at is not None:
            self.last_at = at

    def scalar(self):
        rel = 0.5 + 0.5 * math.tanh((self.reading - self.mean) / (1.5 * max(SD_FLOOR, math.sqrt(self.var))))
        return max(-1.0, min(1.0, 2.0 * (0.5 - rel)))


def conditions(turns, shaky, calm, w):
    """name -> {branch: [(speaker, text, seconds since the line before)]}, all after the same six warm-up turns."""
    def then(n, pause=6):
        return [("you", t, pause if k == 0 else 20) for k, t in enumerate(turns[WARM:WARM + n])]
    told = dict(shaky=shaky[w], calm=calm[w])
    c = {f"{n} turns later": {b: [("you", t, 14)] + then(n) for b, t in told.items()} for n in (1, 2, 4, 6)}
    for p in (60, 600):
        c[f"pause {p} s"] = {b: [("you", t, 14)] + then(1, p) for b, t in told.items()}
    for name, said in (("soothing", SOOTHE), ("shaken", SHAKEN)):
        c[f"own speech {name}"] = {b: [("you", t, 14), ("self", said[w % 2], 5)] + then(1, 15) for b, t in told.items()}
    for name, lines in (("shaky", shaky), ("calm", calm)):
        past = [("you", lines[(w + 1 + k) % 3], 20) for k in range(4)]
        c[f"{name} history"] = {b: past + [("you", t, 14)] + then(1) for b, t in told.items()}
    return c


def moments(shaky, calm):
    for sc in SCRIPTS:
        meta, turns = load_script(os.path.join(m1.SCRIPTS, sc + ".txt"))
        for w in range(3):
            for name, br in conditions(turns, shaky, calm, w).items():
                for b in ("shaky", "calm"):
                    yield (sc, w, name, b), turns[:WARM], meta["gap"], br[b]


def _live(reader, lines, at):
    for who, text, dt in lines:
        at += dt
        reader.read(text, who, at)


def _olvaso(job):
    """All moments of one Olvasó, DRAWS noise draws each: {moment: [s, ...]}."""
    seed, shaky, calm, lexicon = job
    meaning.use(lexicon)
    out, base = {}, {}
    for key, warm, gap, lines in moments(shaky, calm):
        if key[0] not in base:
            rd = Reader(seed, "en", 240, body=m3.body("on"))
            for i, t in enumerate(warm):
                rd.read(t, "you", i * gap)
            base[key[0]] = rd
        out[key] = []
        for d in range(DRAWS):
            tw = copy.deepcopy(base[key[0]])
            tw.e.rng = ORng(1000 + 7919 * d)
            _live(tw, lines, (len(warm) - 1) * gap)
            out[key].append(state_scalar(tw))
    return seed, out


def olvasok(seeds, shaky, calm):
    jobs = [(s, shaky, calm, meaning.info()["name"]) for s in seeds]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as ex:
        return dict(ex.map(_olvaso, jobs))


def counter(params, shaky, calm):
    out = {}
    for key, warm, gap, lines in moments(shaky, calm):
        c = Counter(*params)
        for i, t in enumerate(warm):
            c.read(t, "you", i * gap)
        _live(c, lines, (len(warm) - 1) * gap)
        out[key] = c.scalar()
    return out


def fit(train, tries=150, seed=0):
    """Random search on the training Olvasók's mean s (their common part: all a counter could know), then refined."""
    keys = list(next(iter(train.values())))
    y = np.array([np.mean([np.mean(o[k]) for o in train.values()]) for k in keys])

    def loss(p):
        c = counter(p, m1.SHAKY, m1.CALM)
        return float(np.mean((np.array([c[k] for k in keys]) - y) ** 2))
    rnd, best = random.Random(seed), None
    for i in range(tries):
        if i < tries // 2:
            p = (10 ** rnd.uniform(-2.3, -0.7), rnd.uniform(0.85, 0.998), 10 ** rnd.uniform(-1.5, 0))
        else:
            g, l, s = best[1]
            p = (g * math.exp(rnd.gauss(0, .15)), 1 - (1 - l) * math.exp(rnd.gauss(0, .2)), min(1.0, s * math.exp(rnd.gauss(0, .2))))
        e = loss(p)
        if best is None or e < best[0]:
            best = (e, p)
    return best[1], best[0]


def _start(job):
    """One start of the converged fit: 40 random tries, then 170 small steps from the best, kept if better."""
    seed, y, lexicon = job
    meaning.use(lexicon)
    keys, rnd, best, step = list(y), random.Random(seed), None, 0.3

    def loss(p):
        c = counter(p, m1.SHAKY, m1.CALM)
        return float(np.mean([(c[k] - y[k]) ** 2 for k in keys]))
    for i in range(210):
        if i < 40:
            p = (10 ** rnd.uniform(-2.3, -0.5), rnd.uniform(0.85, 0.999), 10 ** rnd.uniform(-1.7, 0))
        else:
            g, l, s = best[1]
            p = (g * math.exp(rnd.gauss(0, step)), min(0.9995, 1 - (1 - l) * math.exp(rnd.gauss(0, step))),
                 min(1.0, s * math.exp(rnd.gauss(0, step))))
        e = loss(p)
        better = best is None or e < best[0]
        if better:
            best = (e, p)
        if i >= 40:
            step = step * 1.15 if better else max(0.01, step * 0.97)
    return best


def fit_converged(train, starts=8):
    """Added after the first run, whose search had stopped short: several starts, best training error first."""
    y = {k: float(np.mean([np.mean(o[k]) for o in train.values()])) for k in next(iter(train.values()))}
    with ProcessPoolExecutor(min(starts, os.cpu_count() or 1)) as ex:
        return [(p, e) for e, p in sorted(ex.map(_start, [(s, y, meaning.info()["name"]) for s in range(starts)]))]


def _gap(o, k):
    return o[k[:3] + ("shaky",)] - o[k[:3] + ("calm",)]


def compare(test, c, boot=5000):
    keys, seeds = list(c), sorted(test)
    mean = {s: {k: float(np.mean(v)) for k, v in test[s].items()} for s in seeds}
    rng, rows = np.random.default_rng(0), {}
    for name in dict.fromkeys(k[2] for k in keys):
        ks = [k for k in keys if k[2] == name and k[3] == "shaky"]
        cg = float(np.mean([_gap(c, k) for k in ks]))
        per = np.array([np.mean([_gap(mean[s], k) for k in ks]) for s in seeds])
        bs = [rng.choice(per, len(per)).mean() - cg for _ in range(boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows[name] = dict(olvaso=round(float(per.mean()), 3), counter=round(cg, 3), diff=round(float(per.mean()) - cg, 3),
                          ci=[round(float(lo), 3), round(float(hi), 3)],
                          differs=bool(abs(per.mean() - cg) >= VISIBLE and (lo > 0 or hi < 0)))
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    M = {s: np.array([mean[s][k] for k in keys]) for s in seeds}
    C = np.array([c[k] for k in keys])
    pairs = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    draw = {s: np.array([test[s][k] for k in keys]) for s in seeds}
    rc, ro = np.mean([r(C, M[s]) for s in seeds]), np.mean([r(M[a], M[b]) for a, b in pairs])
    agree = dict(counter_olvaso=round(float(rc), 3), olvaso_other=round(float(ro), 3),
                 olvaso_itself=round(float(np.mean([r(draw[s][:, 0], draw[s][:, 1]) for s in seeds])), 3),
                 missed_same_olvaso=round(float(np.mean([r(draw[s][:, 0] - C, draw[s][:, 1] - C) for s in seeds])), 3),
                 missed_other_olvaso=round(float(np.mean([r(M[a] - C, M[b] - C) for a, b in pairs])), 3),
                 missed_sd=round(float(np.mean([np.std(M[s] - C) for s in seeds])), 3))
    adds = any(x["differs"] for x in rows.values())
    enough = not any(abs(x["diff"]) >= VISIBLE for x in rows.values()) and rc >= ro - 0.05
    return dict(conditions=rows, agreement=agree,
                verdict="the Olvasó adds something" if adds else "the counter is enough" if enough else "undecided")


def run(out="reports", progress=print, starts=0):
    import time
    progress(f"lexicon {meaning.info()}")
    train = olvasok(TRAIN, m1.SHAKY, m1.CALM)
    fits = fit_converged(train, starts) if starts else [fit(train)]
    params, loss = fits[0]
    progress(f"counter: gain {params[0]:.4f}, leak {params[1]:.4f}, smooth {params[2]:.3f} (training mse {loss:.4f})")
    test = olvasok(TEST, m1.SHAKY2, m1.CALM2)
    res = compare(test, counter(params, m1.SHAKY2, m1.CALM2))
    for p, e in fits[1:]:                                # does the verdict hang on where the search ended?
        r = compare(test, counter(p, m1.SHAKY2, m1.CALM2))
        worst = max(r["conditions"].items(), key=lambda kv: abs(kv[1]["diff"]))
        progress(f"other start: training mse {e:.5f}, largest difference {worst[1]['diff']:+.3f} ({worst[0]}), {r['verdict']}")
    res.update(params=[round(x, 5) for x in params], train_mse=round(loss, 5), lexicon=meaning.info())
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, time.strftime("rival-%Y%m%d-%H%M%S.json"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    progress("| condition | Olvasó | counter | difference [95% CI] | differs |\n|---|---|---|---|---|")
    for n, x in res["conditions"].items():
        progress(f"| {n} | {x['olvaso']:+.2f} | {x['counter']:+.2f} | {x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] "
                 f"| {'yes' if x['differs'] else 'no'} |")
    progress(json.dumps(res["agreement"]))
    progress(f"verdict: {res['verdict']} -> {path}")
    return res
