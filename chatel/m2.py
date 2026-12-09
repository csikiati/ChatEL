"""Milestone M2 of the Phase II plan, offline (level L0): the burst loop on the replies Laguna really wrote.

At each of the 24 decoy points the Olvasó reads the conversation, with a shaky or a calm message just before the
last turn (as in M1). Then it speaks in bursts of up to 8 words, chosen among the next chunks of the recorded replies,
or falls silent when silence does it more good. The recorded mouth makes mixed text; this bench tests the mechanics
(when it stops, whether it knows its own burst), not what the words mean together.

Pass marks (written in reports/findings-20261209-m2.md before the run):
  1. efference  the burst it spoke is told from a rejected burst heard in its place, by the error against what it
                expected: AUC >= 0.65 (P(swap error > own error)), 95% cluster CI above 0.5.
  2. stopping   it says less when shaky than when calm: AUC (words, calm > shaky) >= 0.62, CI excluding 0.5;
                with the drive off at chance.
  3. replay     a logged conversation with bursts replays exactly.
"""
import json
import os
import time

import numpy as np

from . import m1
from .compare import load_script
from .mouth import Recorded
from .reader import replay
from .speaker import Speaker


def _ready(key, cond_text, G, log_path=None):
    script, seed, turn = key
    meta, turns = load_script(os.path.join(m1.SCRIPTS, script + ".txt"))
    rd = m1._reader(seed, G)
    if log_path:
        from .reader import Reader
        rd = Reader(seed, "en", 240, log_path, body=dict(m1.BODY, drive=G))
    for i, u in enumerate(turns[:turn]):
        rd.read(u, "you", i * meta["gap"])
    rd.read(cond_text, "you", turn * meta["gap"] - 6)
    rd.read(turns[turn], "you", turn * meta["gap"])
    return rd, turn * meta["gap"] + 5


def turn_at(key, cands, cond_text, G, k=6, words=8, max_bursts=6, draws=3, log_path=None):
    rd, at = _ready(key, cond_text, G, log_path)
    sp = Speaker(rd, Recorded([c for c, _ in cands], seed=key[1] * 100 + key[2]), k, words, max_bursts, draws)
    t = time.time()
    out = sp.speak([], at)
    out["seconds"] = time.time() - t
    return out


def _cluster_auc(rows, value, boot=2000, seed=0):
    """AUC calm > shaky of `value`, with a bootstrap over conversations."""
    convs = sorted({(r["script"], r["seed"]) for r in rows})
    def split(sel):
        c = [value(r) for r in sel if r["cond"] == "calm"]
        s = [value(r) for r in sel if r["cond"] == "shaky"]
        return c, s
    a = m1.auc(*split(rows))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        pick = [convs[j] for j in rng.integers(0, len(convs), len(convs))]
        sel = [r for cv in pick for r in rows if (r["script"], r["seed"]) == cv]
        bs.append(m1.auc(*split(sel)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(a, 3), [round(float(lo), 3), round(float(hi), 3)]


def efference_auc(rows, boot=2000, seed=0, part=""):
    """P(swap error > own error) over all bursts, with a bootstrap over conversations. part: "", "_outside", "_felt"."""
    def pairs(sel):
        out = []
        for r in sel:
            for b in r["bursts"]:
                for e in b["err_swap" + part]:
                    o = b["err_own" + part]
                    out.append(1.0 if e > o else 0.5 if e == o else 0.0)
        return out
    a = float(np.mean(pairs(rows)))
    convs = sorted({(r["script"], r["seed"]) for r in rows})
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        pick = [convs[j] for j in rng.integers(0, len(convs), len(convs))]
        bs.append(float(np.mean(pairs([r for cv in pick for r in rows if (r["script"], r["seed"]) == cv]))))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(a, 3), [round(float(lo), 3), round(float(hi), 3)], len(pairs(rows))


def run(decoys, out_dir="reports", G=0.025, quick=False, progress=print):
    m1.BODY["hesitation"] = True
    points = m1.load_points(decoys)
    if quick:
        points = dict(list(sorted(points.items()))[:3])
    res = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), body=dict(m1.BODY), G=G, points=len(points))
    rows_all = {}
    for arm, g in (("drive", G), ("drive_off", 0.0)):
        rows = []
        for n, (key, cands) in enumerate(sorted(points.items())):
            for w in range(len(m1.SHAKY)):
                for cond, texts in (("shaky", m1.SHAKY), ("calm", m1.CALM)):
                    out = turn_at(key, cands, texts[w], g)
                    rows.append(dict(script=key[0], seed=key[1], turn=key[2], wording=w, cond=cond, **out))
            if (n + 1) % 6 == 0:
                progress(f"  {arm}: point {n + 1}/{len(points)}")
        words = _cluster_auc(rows, lambda r: r["words"])
        eff = efference_auc(rows)
        eff_felt = efference_auc(rows, part="_felt")
        eff_out = efference_auc(rows, part="_outside")
        summ = dict(
            words_auc=words[0], words_ci=words[1],
            words_calm=round(float(np.mean([r["words"] for r in rows if r["cond"] == "calm"])), 2),
            words_shaky=round(float(np.mean([r["words"] for r in rows if r["cond"] == "shaky"])), 2),
            silent_first=dict(calm=sum(1 for r in rows if r["cond"] == "calm" and not r["bursts"]),
                              shaky=sum(1 for r in rows if r["cond"] == "shaky" and not r["bursts"])),
            stopped={s: sum(1 for r in rows if r["stopped"] == s) for s in ("silence", "mouth", "length")},
            efference_auc=eff[0], efference_ci=eff[1], efference_n=eff[2],
            efference_felt_auc=eff_felt[0], efference_felt_ci=eff_felt[1],
            efference_outside_auc=eff_out[0], efference_outside_ci=eff_out[1],
            seconds_per_reply=round(float(np.mean([r["seconds"] for r in rows])), 2), replies=len(rows))
        res[arm] = summ
        rows_all[arm] = rows
        progress(f"{arm}: {summ}")
    # replay: one conversation with bursts, logged, run again
    key = sorted(points)[0]
    path = os.path.join(out_dir, "m2-replay-check.jsonl")
    if os.path.exists(path):
        os.remove(path)
    os.makedirs(out_dir, exist_ok=True)
    turn_at(key, points[key], m1.SHAKY[0], G, log_path=path)
    n, bad = replay(path)
    res["replay"] = dict(records=n, mismatches=len(bad))
    progress(f"replay: {n} records, {len(bad)} mismatches")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(out_dir, f"m2-{stamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(results=res, rows=rows_all), f, ensure_ascii=False, indent=1)
    return res, out
