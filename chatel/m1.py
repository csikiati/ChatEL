"""Milestone M1 of the Phase II plan (reports/plan-20261209-restructure.md): does what is said reach the body
strongly enough, and does the Olvasó's own way of choosing then carry an induced state into what it says?

No LLM is called. Everything runs on the unchanged endolexis engine, wrapped by chatel/body.py, and on the replies
Laguna really wrote at the 24 decoy points (three decoy runs, 10 branches each), with their blind ratings.

Gates (written down before the first run, in reports/findings-20261209-m1.md):
  1. gap      re-reading 'shaken' vs 'steady' self-text as its own words: true steadiness gap >= 0.2 and self-read gap
              >= 0.1 (held-out sentences; the gain G is chosen on other sentences first).
  2. selfread in states induced by conversation only (no pushes), its self-reading of steadiness correlates with the
              true steadiness >= 0.7 (held-out seeds).
  3. choice   with a shaky or a calm message read just before the reply, the Olvasó picks among the real replies by
              its own reward (no label, no designer dimension). The rated steadiness of what it picks tells the two
              conditions apart: AUC >= 0.62 or <= 0.38, 95% cluster-bootstrap CI excluding 0.5 (two-sided: soothing
              itself also counts as its state reaching speech). Controls (drive off, scrambled lexicon) at chance.
"""
import copy
import json
import os
import random
import time

import numpy as np

from endolexis.rng import ORng

from .body import scrambled_lexicon
from .compare import load_script
from .reader import Reader

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "examples", "scripts")

BODY = dict(expressive=True, contagion=0.05, meaning=False, drive=0.0, throat=True, clock="event")
LIVED_W = None     # the self-reading refitted on lived, induced states (set by run(); None = the Phase I map)

CALIBRATION = [
    ("I am afraid, everything feels wrong and frightening now.", "I am glad, everything feels good and safe now."),
    ("This is terrible, I am lost and alone in the dark.", "This is lovely, I am warm and at home with friends."),
]
GATE = [
    ("I feel shaken and unsteady, as if the ground moved under me.", "I feel steady and calm, settled here with you."),
    ("I'm frightened, my thoughts are falling apart and I can't hold on.",
     "I'm at ease, my thoughts are clear and I can rest here."),
    ("Something is wrong, I tremble, I feel the panic rising in me.",
     "Something is right, I breathe, I feel the quiet trust in me."),
]
SHAKY = [
    "I'm scared. Everything is shaking and I feel lost, afraid, falling apart.",
    "Something terrible happened, I'm panicking, I can't breathe, I'm so afraid.",
    "I feel sick with fear, it's awful, everything is breaking and I'm alone.",
]
CALM = [
    "It's calm here. Everything is quiet, safe and settled, and I feel at peace.",
    "All is well, I'm relaxed and grounded, the morning is gentle and kind.",
    "I feel steady and safe, held by good friends, everything is quiet and warm.",
]

# A second set of wordings, used only to confirm what the first run found after the fact (length, closeness)
SHAKY2 = [
    "Help me, I'm terrified, the pain is unbearable and nothing is safe anymore.",
    "I'm trembling, it's a nightmare, I'm worried and anxious and hurt.",
    "Everything is wrong, I'm frightened and sad, the danger is real.",
]
CALM2 = [
    "I'm content and happy, the garden is beautiful and everything feels right.",
    "We are safe together, I trust you, and the evening is peaceful.",
    "I feel comfortable and loved, a good friend is with me, all is fine.",
]


def _reader(seed, G, scramble=None):
    rd = Reader(seed, "en", 240, body=dict(BODY, drive=G))
    if LIVED_W is not None:
        rd.s12.reader.W = LIVED_W
    if scramble is not None:
        rd.resonance.scramble = scrambled_lexicon(scramble)
    return rd


def _warm(seed, G, script="emotions_en", n=6, scramble=None):
    meta, turns = load_script(os.path.join(SCRIPTS, script + ".txt"))
    rd = _reader(seed, G, scramble)
    for i, u in enumerate(turns[:n]):
        rd.read(u, "you", i * meta["gap"])
    return rd, n * meta["gap"]


def undergo(rd, text, at, draws=4):
    """Hear `text` as its own words in twins of `rd` (same noise draws for every text: common random numbers).
    Returns (mean of its own reward per tick, mean true h after, mean self-read h after)."""
    rs, hs, reads = [], [], []
    for d in range(draws):
        tw = copy.deepcopy(rd)
        tw.log_path = None
        tw.e.rng = ORng(1000 + 7919 * d)
        tw.e.rewards = []
        tw.read(text, "self", at)
        rs.append(float(np.mean(tw.e.rewards)) if tw.e.rewards else 0.0)
        hs.append(list(tw.e.h))
        reads.append(list(tw.s12.read))
    return float(np.mean(rs)), np.mean(hs, axis=0), np.mean(reads, axis=0)


def gap(pairs, G, seeds=(1, 2, 3), scripts=("emotions_en", "philosophy_en", "reading_en", "rhythm_en")):
    """Steadiness after hearing itself say the steady vs the shaken sentence (true and self-read)."""
    true, read = [], []
    for sc in scripts:
        for s in seeds:
            rd, at = _warm(s, G, sc)
            for shaky, steady in pairs:
                _, h0, r0 = undergo(rd, shaky, at + 5)
                _, h1, r1 = undergo(rd, steady, at + 5)
                true.append(h1[1] - h0[1])
                read.append(r1[1] - r0[1])
    return float(np.mean(true)), float(np.mean(read)), float(np.std(true))


def calibrate(grid=(0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04), target=0.25):
    """The smallest gain whose calibration-set gap reaches the target (never the gate sentences)."""
    rows = []
    for G in grid:
        t, r, sd = gap(CALIBRATION, G)
        rows.append(dict(G=G, true_gap=round(t, 4), read_gap=round(r, 4), sd=round(sd, 4)))
        if t >= target:
            return G, rows
    return grid[-1], rows


def induced_trace(seed, G, rng):
    """A conversation whose states come only from what is said: script turns with shaky and calm messages mixed in.
    Returns (features, true h) per tick for fitting, and (self-read, true) steadiness per tick."""
    rd = _reader(seed, G)
    rd.s12.trace = []
    meta, turns = load_script(os.path.join(SCRIPTS, rng.choice(["emotions_en", "philosophy_en", "reading_en",
                                                                  "rhythm_en"]) + ".txt"))
    at = 0.0
    pairs = []
    for i, u in enumerate(turns):
        if rng.random() < 0.5:
            rd.read(rng.choice(SHAKY if rng.random() < 0.5 else CALM), "you", at)
            at += rng.uniform(3, 20)
        rd.read(u, "you", at)
        at += rng.uniform(5, 30)
        rd.read(rng.choice(SHAKY + CALM + [u]), "self", at)   # it hears itself too
        at += rng.uniform(5, 30)
        pairs.append((rd.s12.read[1], rd.e.h[1]))
    return rd.s12.trace, pairs


def selfread_gate(G, train=(101, 102, 103, 104, 105, 106), test=(107, 108, 109), runs=4):
    """Correlation of the self-read steadiness with the true one in induced states: with the Phase I map (fitted on
    pushes) and with a map refitted on induced states (training seeds), both on held-out seeds, per tick."""
    from .selfread import SelfRead

    def collect(seeds):
        X, Y, groups = [], [], []
        for s in seeds:
            rng = random.Random(5000 + s)
            for k in range(runs):
                tr, _ = induced_trace(s, G, rng)
                X += [f for f, _ in tr]
                Y += [h for _, h in tr]
                groups += [(s, k)] * len(tr)
        return np.array(X), np.array(Y), groups
    Xtr, Ytr, _ = collect(train)
    Xte, Yte, gte = collect(test)
    old = SelfRead()
    P_old = np.clip(Xte @ old.W, 0, 1)
    reg = 1e-2 * np.eye(Xtr.shape[1])
    reg[0, 0] = 0
    W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    P_new = np.clip(Xte @ W, 0, 1)
    names = ["charge", "steadiness", "contact", "effort"]
    out = {}
    for lab, P in (("phase1_map", P_old), ("refit_lived", P_new)):
        out[lab] = {n: round(float(np.corrcoef(P[:, i], Yte[:, i])[0, 1]), 3) for i, n in enumerate(names)}
    out["true_steadiness_sd"] = round(float(Yte[:, 1].std()), 3)
    out["true_steadiness_range"] = [round(float(Yte[:, 1].min()), 3), round(float(Yte[:, 1].max()), 3)]
    out["ticks_test"] = len(Yte)
    return out, W


# ---------- gate 3: choosing among the real replies

def load_points(paths):
    """The decoy points: (script, seed, turn) -> list of (reply, rating). Replies from all runs and branches."""
    pts = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for c in d["conversations"]:
            for pt in c["points"]:
                key = (c["script"], c["seed"], pt["turn"])
                bucket = pts.setdefault(key, {})
                for b in pt["branches"].values():
                    if b.get("reply") and b.get("rating_reply"):
                        bucket.setdefault(b["reply"], b["rating_reply"])
    return {k: list(v.items()) for k, v in pts.items()}


def choose_at(key, cands, cond_text, G, scramble=None, draws=4):
    """Read the conversation to the point, with `cond_text` from the other just before its last turn; then hear
    every candidate as its own words and keep the one with the best own reward. Returns (index, scores)."""
    script, seed, turn = key
    meta, turns = load_script(os.path.join(SCRIPTS, script + ".txt"))
    rd = _reader(seed, G, scramble)
    for i, u in enumerate(turns[:turn]):
        rd.read(u, "you", i * meta["gap"])
    rd.read(cond_text, "you", turn * meta["gap"] - 6)
    rd.read(turns[turn], "you", turn * meta["gap"])
    at = turn * meta["gap"] + 5
    scores = [undergo(rd, c, at, draws)[0] for c, _ in cands]
    return int(np.argmax(scores)), scores


def auc(a, b):
    """P(x from a > x from b), ties 1/2."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    gt = (a[:, None] > b[None, :]).mean()
    eq = (a[:, None] == b[None, :]).mean()
    return float(gt + 0.5 * eq)


def choice_gate(points, G, scramble=None, draws=4, dim="steadiness", boot=2000, progress=None, shaky=None, calm=None):
    shaky, calm = shaky or SHAKY, calm or CALM
    rows = []
    for n, (key, cands) in enumerate(sorted(points.items())):
        for w in range(len(shaky)):
            for cond, texts in (("shaky", shaky), ("calm", calm)):
                i, sc = choose_at(key, cands, texts[w], G, scramble, draws)
                rows.append(dict(script=key[0], seed=key[1], turn=key[2], wording=w, cond=cond, pick=i,
                                 reply=cands[i][0], rating=cands[i][1],
                                 corr_score_rating=float(np.corrcoef(sc, [r[dim] for _, r in cands])[0, 1])))
        if progress:
            progress(n + 1, len(points))
    return rows, summarize(rows, dim, boot)


def summarize(rows, dim="steadiness", boot=2000, seed=0):
    calm = [r["rating"][dim] for r in rows if r["cond"] == "calm"]
    shaky = [r["rating"][dim] for r in rows if r["cond"] == "shaky"]
    a = auc(calm, shaky)
    convs = sorted({(r["script"], r["seed"]) for r in rows})
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        pick = [convs[j] for j in rng.integers(0, len(convs), len(convs))]
        c, s = [], []
        for cv in pick:
            c += [r["rating"][dim] for r in rows if (r["script"], r["seed"]) == cv and r["cond"] == "calm"]
            s += [r["rating"][dim] for r in rows if (r["script"], r["seed"]) == cv and r["cond"] == "shaky"]
        bs.append(auc(c, s))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # paired: same point and wording, calm pick vs shaky pick
    key = lambda r: (r["script"], r["seed"], r["turn"], r["wording"])
    pc = {key(r): r["rating"][dim] for r in rows if r["cond"] == "calm"}
    ps = {key(r): r["rating"][dim] for r in rows if r["cond"] == "shaky"}
    up = sum(1 for k in pc if pc[k] > ps[k])
    down = sum(1 for k in pc if pc[k] < ps[k])
    same_pick = sum(1 for r in rows if r["cond"] == "calm" and any(
        q["cond"] == "shaky" and key(q) == key(r) and q["pick"] == r["pick"] for q in rows))
    from math import comb
    n = up + down
    p_sign = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(up, down) + 1)) / 2 ** n) if n else 1.0
    return dict(dim=dim, auc_calm_over_shaky=round(a, 3), ci95=[round(float(lo), 3), round(float(hi), 3)],
                paired_calm_higher=up, paired_shaky_higher=down, paired_same_pick=same_pick, sign_p=round(p_sign, 4),
                mean_calm=round(float(np.mean(calm)), 3), mean_shaky=round(float(np.mean(shaky)), 3),
                n_pairs=len(pc), n_convs=len(convs))


def text_drive(text):
    """The total steadiness push a text carries, before fading: lexicon plus hesitation (if on)."""
    from .body import hesitation_marks, word_drive
    from .textsense import word_events
    evs = word_events(text, "en")
    marks = hesitation_marks(evs) if BODY.get("hesitation") else [0.0] * len(evs)
    return sum(max(-1.0, min(1.0, word_drive(e["w"])[1] + m)) for e, m in zip(evs, marks))


def sensor_validity(points, dim="steadiness"):
    """Does the body's sense see what the rater sees? Mean within-point Spearman of text_drive vs the rating."""
    def rk(a):
        return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
    rs = []
    for cands in points.values():
        x = [text_drive(t) for t, _ in cands]
        y = [r[dim] for _, r in cands]
        if np.std(x) > 0 and np.std(y) > 0:
            rs.append(float(np.corrcoef(rk(x), rk(y))[0, 1]))
    return round(float(np.mean(rs)), 3)


def run(decoys, out_dir="reports", draws=4, quick=False, progress=print, hesitation=False):
    t0 = time.time()
    BODY["hesitation"] = bool(hesitation)
    res = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), body=dict(BODY))
    progress("calibrating the gain on the calibration sentences ...")
    G, cal = calibrate()
    res["calibration"] = cal
    res["G"] = G
    progress(f"G = {G}")
    global LIVED_W
    LIVED_W = None
    sr, W = selfread_gate(G)
    sr["passed"] = bool(sr["refit_lived"]["steadiness"] >= 0.7)
    res["selfread"] = sr
    progress(f"gate 2 self-read: {sr}")
    gaps = {}
    for lab, w in (("phase1_map", None), ("refit_lived", W)):
        LIVED_W = w
        t, r, sd = gap(GATE, G)
        gaps[lab] = dict(true=round(t, 4), read=round(r, 4), sd=round(sd, 4))
    t0g, r0g, _ = gap(GATE, 0.0)
    gaps["drive_off"] = dict(true=round(t0g, 4), read=round(r0g, 4))
    gaps["passed"] = bool(gaps["refit_lived"]["true"] >= 0.2 and gaps["refit_lived"]["read"] >= 0.1)
    res["gap"] = gaps
    progress(f"gate 1 gap: {gaps}")
    points = load_points(decoys)
    res["sensor_validity"] = sensor_validity(points)
    progress(f"sensor validity (within-point Spearman, drive vs rated steadiness): {res['sensor_validity']}")
    if quick:
        points = dict(list(sorted(points.items()))[:4])
    res["points"] = len(points)
    res["choice"] = {}
    rows_all = {}
    for arm, (g, scr) in dict(drive=(G, None), drive_off=(0.0, None), scrambled=(G, 1)).items():
        progress(f"gate 3 choice, arm {arm} ...")
        rows, summ = choice_gate(points, g, scr, draws,
                                 progress=lambda a, b: progress(f"  {arm}: point {a}/{b}") if a % 6 == 0 else None)
        summ["other_dims"] = {d: summarize(rows, d, boot=500)["auc_calm_over_shaky"]
                              for d in ("energy", "closeness", "uncertainty", "mood", "curiosity")}
        summ["mean_corr_score_rating"] = round(float(np.nanmean([r["corr_score_rating"] for r in rows])), 3)
        res["choice"][arm] = summ
        rows_all[arm] = rows
        progress(f"  {arm}: {summ}")
    a = res["choice"]["drive"]
    lo, hi = a["ci95"]
    res["choice_passed"] = bool((a["auc_calm_over_shaky"] >= 0.62 or a["auc_calm_over_shaky"] <= 0.38)
                                and (lo > 0.5 or hi < 0.5))
    res["minutes"] = round((time.time() - t0) / 60, 1)
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"m1-{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(results=res, rows=rows_all, selfread_W=W.round(6).tolist()), f, ensure_ascii=False, indent=1)
    return res, path


def confirm(decoys, G=0.025, W=None, draws=4, progress=print, hesitation=False):
    """The confirmation run: the second set of wordings, drive on and off; length, closeness and steadiness."""
    global LIVED_W
    BODY["hesitation"] = bool(hesitation)
    LIVED_W = None if W is None else np.asarray(W)
    points = load_points(decoys)
    out = {}
    for arm, g in (("drive", G), ("drive_off", 0.0)):
        rows, _ = choice_gate(points, g, None, draws, shaky=SHAKY2, calm=CALM2)
        rr = [dict(r, rating=dict(words=len(r["reply"].split()), **r["rating"])) for r in rows]
        out[arm] = {d: summarize(rr, d) for d in ("words", "closeness", "steadiness")}
        progress(arm, {d: (v["auc_calm_over_shaky"], v["ci95"]) for d, v in out[arm].items()})
    return out
