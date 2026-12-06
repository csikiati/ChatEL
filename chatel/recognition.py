"""A fairer self-recognition test: does the Olvasó find its own words less surprising than the ones it turned down?

The first version pooled every answer and every rejected candidate of a run and compared them with one AUC. That
mixes turns: a short, plain turn and a long, odd one differ in surprise for reasons that have nothing to do with
who said what. This version compares like with like.

- Pairs within a turn. On every turn the LLM offered n candidates and the Olvasó kept one. Its own answer is only
  compared with its siblings: same moment, same question, same LLM. Per turn: the share of siblings that are more
  surprising than its own (ties count half); 0.5 is chance. The result is the mean over turns.
- Two moments. *At generation* reads every candidate with a copy of the Olvasó as it was when it chose (after your
  message, before it spoke). *At the end* reads them with a copy at the end of the conversation, after everything
  since, including having heard itself say the one it chose.
- Controls. Surprise depends on length and on how common the words are. Inside each turn (fixed effects), surprise
  is regressed on log word count, the share of content words and the mean log frequency of its words (frequency
  counted over every text in the run, leaving the text itself out); the test uses what is left. A third row also
  takes out the bridge's own selection score: it picked the candidate that shifted it least, which may be the one
  that surprised it least, so that row asks whether familiarity tells its own words apart beyond why it chose them.
- Uncertainty. 95% intervals from a two-level bootstrap (conversations, then turns within them); p from a
  permutation test that relabels, in every turn, a random candidate as its own.
"""
import math
from collections import Counter

import numpy as np

from .textsense import word_events

N_BOOT = 2000
N_PERM = 5000


# ---------- covariates

def covariates(text, freq=None, total=None, lang="en"):
    """Length and word frequency of a text: (log word count, content share, mean log frequency of its words).
    freq/total: word counts over the whole run; the text's own words are left out of them."""
    ev = word_events(text, lang)
    n = len(ev)
    content = sum(1 for e in ev if e["content"]) / n if n else 0.0
    if not n or freq is None:
        return [math.log1p(n), content, 0.0]
    own = Counter(e["w"] for e in ev)
    rest = max(1, total - n)
    vocab = len(freq) + 1
    lf = [math.log((freq.get(e["w"], 0) - own[e["w"]] + 1) / (rest + vocab)) for e in ev]
    return [math.log1p(n), content, sum(lf) / n]


def word_counts(texts, lang="en"):
    c = Counter(e["w"] for t in texts for e in word_events(t, lang))
    return c, sum(c.values())


# ---------- the paired measure

def within_auc(values, own):
    """Share of the siblings that are more surprising than its own answer (ties half). None if it cannot be told."""
    if values[own] is None:
        return None
    sib = [v for k, v in enumerate(values) if k != own and v is not None]
    if not sib:
        return None
    a = values[own]
    return sum(1.0 if a < b else 0.5 if a == b else 0.0 for b in sib) / len(sib)


def residualize(turns, key, extra=None):
    """Within-turn (fixed effects) residuals of turn[key] after length and frequency, and, if `extra` is given, the
    per-candidate values turn[extra] too. Returns (list of residual lists, coefficients) or (None, None)."""
    rows, ys, groups = [], [], []
    for g, t in enumerate(turns):
        idx = [k for k, v in enumerate(t[key]) if v is not None]
        if len(idx) < 2:
            continue
        X = np.array([t["cov"][k] + ([t[extra][k]] if extra else []) for k in idx], dtype=float)
        y = np.array([t[key][k] for k in idx], dtype=float)
        rows.append(X - X.mean(axis=0))
        ys.append(y - y.mean())
        groups.append((g, idx))
    if not rows:
        return None, None
    X, y = np.vstack(rows), np.concatenate(ys)
    keep = X.std(axis=0) > 1e-12                      # a covariate that never varies within a turn says nothing
    beta = np.zeros(X.shape[1])
    if keep.any():
        beta[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
    res = [[None] * len(t[key]) for t in turns]
    off = 0
    for (g, idx), Xg in zip(groups, rows):
        yg = y[off:off + len(idx)]
        fit = Xg @ beta
        for j, k in enumerate(idx):
            res[g][k] = round(float(yg[j] - fit[j]), 9)     # rounding: float noise is not a difference
        off += len(idx)
    return res, [float(b) for b in beta]


def _bootstrap(per_conv, rng, n=N_BOOT):
    """Two-level bootstrap of the mean: resample conversations, then turns within each."""
    convs = [np.asarray(v, dtype=float) for v in per_conv if len(v)]
    if not convs:
        return None, None
    means = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(convs), len(convs))
        xs = np.concatenate([convs[c][rng.integers(0, len(convs[c]), len(convs[c]))] for c in pick])
        means[b] = xs.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _permutation(turn_vals, observed, rng, n=N_PERM):
    """Two-sided p: in every turn, a random candidate is called its own."""
    if not turn_vals:
        return None
    sizes = np.array([len(v) for v in turn_vals])
    tables = [np.array([within_auc(v, k) for k in range(len(v))], dtype=float) for v in turn_vals]
    null = np.empty(n)
    for b in range(n):
        pick = (rng.random(len(sizes)) * sizes).astype(int)
        null[b] = np.mean([tab[p] for tab, p in zip(tables, pick)])
    return float((np.sum(np.abs(null - 0.5) >= abs(observed - 0.5) - 1e-12) + 1) / (n + 1))


def paired(turns, values, seed=0):
    """The paired test over turns, with its bootstrap interval and permutation p.
    values[i]: the per-candidate values of turns[i] (lower = more familiar); turns[i]['chosen'], ['conv']."""
    rng = np.random.default_rng(seed)
    per_conv, used = {}, []
    for t, v in zip(turns, values):
        if v is None:
            continue
        vv = [x for x in v if x is not None]
        if len(vv) < 2 or v[t["chosen"]] is None:
            continue
        a = within_auc(v, t["chosen"])
        per_conv.setdefault(t["conv"], []).append(a)
        # for the permutation, keep only the candidates that have a value, with its own answer's position
        used.append([x for x in v if x is not None])
    flat = [a for v in per_conv.values() for a in v]
    if not flat:
        return dict(auc=None, lo=None, hi=None, p=None, turns=0, own_lowest=None)
    m = float(np.mean(flat))
    lo, hi = _bootstrap(list(per_conv.values()), rng)
    return dict(auc=m, lo=lo, hi=hi, p=_permutation(used, m, rng), turns=len(flat),
                own_lowest=float(np.mean([1.0 if a == 1.0 else 0.0 for a in flat])))


def analyse(turns, extra_texts=(), lang="en", seed=0):
    """All rows of the fairer test. turns: dicts with conv, chosen, candidates, gen, end, sel (selection score per
    candidate). extra_texts: the other texts of the run (your messages, plain answers), for word frequency."""
    freq, total = word_counts([c for t in turns for c in t["candidates"]] + list(extra_texts), lang)
    for t in turns:
        t["cov"] = [covariates(c, freq, total, lang) for c in t["candidates"]]
        t["delta"] = [None if g is None or e is None else e - g for g, e in zip(t["gen"], t["end"])]
    out = {}
    for moment in ("gen", "end"):
        out[f"{moment}_raw"] = paired(turns, [t[moment] for t in turns], seed)
        res, beta = residualize(turns, moment)
        out[f"{moment}_controlled"] = dict(paired(turns, res or [None] * len(turns), seed),
                                           coef=dict(zip(["log_words", "content_share", "log_freq"], beta or [])))
        res, beta = residualize(turns, moment, extra="sel")
        out[f"{moment}_beyond_choice"] = dict(paired(turns, res or [None] * len(turns), seed),
                                              coef=dict(zip(["log_words", "content_share", "log_freq",
                                                             "selection_score"], beta or [])))
    out["reading_back"] = paired(turns, [t["delta"] for t in turns], seed)
    out["turns_total"] = len(turns)
    out["candidates_mean"] = float(np.mean([len(t["candidates"]) for t in turns])) if turns else None
    return out
