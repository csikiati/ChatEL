"""Learn the bridge's candidate weights from the logs.

  python -m chatel learn                  read runs/*.jsonl and reports/compare-*.json, fit, write config.toml
  python -m chatel learn --dry-run        fit and report, write nothing

Every time the Olvasó speaks, the log keeps all its candidates and the parts of their scores (form, shift, distress,
repeat, leak). So the choice can be made again offline with other weights, without asking the LLM anything.

What counts as a good choice is taken from the comparison measures (compare.py), made per candidate:
  state      its words follow its state: for each link of STATE_LINKS (charge ~ length, uncertainty ~ hedges,
             valence ~ good/bad words, intimacy ~ you/we), the candidate's feature, standardized among that turn's
             candidates, times how far the state is from usual (rel - 0.5, doubled). Higher is better.
  length     its length meets yours: closeness of its word count to your last message's, on a log scale.
  asks       it asks back when you asked (1 if you asked and it asks, else 0).
  repetition share of word pairs from its last 3 answers (logged). Lower is better.
  stock      stock-assistant phrases or formatting. Lower is better.
  leaks      its instructions spoken aloud. Lower is better.
Each measure weighs 1; a measure on which the Olvasó arm did worse than the plain LLM in the compare reports weighs
2, since that is where the bridge most needs to choose better.

The weights (form, shift, distress) are searched on a grid that sums to 1 (step 0.05). The search maximizes the
mean quality of the chosen candidate over all logged turns. Where several weights do equally well, the one closest to
the current weights wins, so nothing moves without evidence. With logs from two or more conversations the gain is
also checked on held-out conversations (leave one conversation out), and the weights are only written when they
do better there than the current ones.
"""
import glob
import json
import math
import os
import re
import time

from .bridge import ASSISTANT, MARKUP, LEAK_LIMIT, WEIGHTS, combine, leak
from .compare import STATE_LINKS, _form

PARTS = ("form", "shift", "distress")
MEASURES = ("state", "length", "asks", "repetition", "stock", "leaks")
LOWER_IS_BETTER = {"repetition", "stock", "leaks"}
# compare measure (pooled, per arm) -> our per-candidate measure
FROM_COMPARE = dict(state_follows="state", length_follows="length", question_mirror="asks", repetition="repetition",
                    stock="stock", leaks="leaks")
MIN_TURNS = 5        # fewer turns with a real choice than this: nothing is learned


# ---------- reading the logs

def load_turns(paths):
    """Every logged choice among two or more candidates: dict(conv, rel, lang, user, candidates, scores, chosen)."""
    turns = []
    for path in paths:
        user, lang = "", "en"
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("type") == "read" and rec.get("speaker") == "you":
                    user, lang = rec.get("text", ""), rec.get("lang", lang)
                elif rec.get("type") == "note" and rec.get("kind") == "speak":
                    cands, scores = rec.get("candidates") or [], rec.get("scores") or []
                    if len(cands) < 2 or len(cands) != len(scores) or "rel" not in rec:
                        continue
                    if not all(all(k in s for k in PARTS) for s in scores):
                        continue
                    turns.append(dict(conv=os.path.basename(path), rel=rec["rel"],
                                      lang=(rec.get("plan") or {}).get("lang", lang), user=user,
                                      candidates=cands, scores=scores, chosen=rec.get("chosen", 0)))
    return turns


def emphasis(report_paths):
    """Measure weights from compare reports: 2 where the Olvasó arm did worse than plain (pooled over reports)."""
    diffs = {m: [] for m in MEASURES}
    for path in report_paths:
        try:
            with open(path, encoding="utf-8") as f:
                pooled = json.load(f).get("pooled", {})
        except (OSError, json.JSONDecodeError):
            continue
        for key, m in FROM_COMPARE.items():
            p, o = pooled.get("plain", {}).get(key), pooled.get("olvaso", {}).get(key)
            if p is None or o is None:
                continue
            diffs[m].append((p - o) if m in LOWER_IS_BETTER else (o - p))   # > 0: Olvasó better
    out = {}
    for m in MEASURES:
        d = diffs[m]
        out[m] = 2.0 if d and sum(d) / len(d) < 0 else 1.0
    return out


# ---------- per-candidate quality

def _z(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
    return [(x - m) / sd if sd > 1e-9 else 0.0 for x in xs]


def qualities(turn):
    """The per-candidate measures of one turn: a list of dicts over MEASURES."""
    lang = turn["lang"] if turn["lang"] in ("hu", "en") else "en"
    feats = [_form(c, lang) for c in turn["candidates"]]
    uf = _form(turn["user"], lang) if turn["user"] else None
    state = [0.0] * len(feats)
    for d, k in STATE_LINKS:
        push = 2 * (turn["rel"].get(d, 0.5) - 0.5)
        for i, z in enumerate(_z([f[k] for f in feats])):
            state[i] += push * z / len(STATE_LINKS)
    out = []
    for i, (c, f, sc) in enumerate(zip(turn["candidates"], feats, turn["scores"])):
        length = math.exp(-abs(math.log((f["words"] + 1) / (uf["words"] + 1)))) if uf else 0.0
        out.append(dict(state=state[i], length=length,
                        asks=1.0 if uf and uf["asks"] and f["asks"] else 0.0,
                        repetition=float(sc.get("repeat", 0.0)),
                        stock=1.0 if (ASSISTANT.search(c) or MARKUP.search(c)) else 0.0,
                        leaks=1.0 if float(sc.get("leak", leak(c))) > LEAK_LIMIT else 0.0))
    return out


def value(q, emph):
    return sum(emph[m] * (-q[m] if m in LOWER_IS_BETTER else q[m]) for m in MEASURES)


# ---------- re-choosing with other weights

def pick(turn, w):
    sc = turn["scores"]
    return max(range(len(sc)), key=lambda i: (combine(sc[i]["form"], sc[i]["shift"], sc[i]["distress"],
                                                      sc[i].get("repeat", 0.0), sc[i].get("leak", 0.0), w), -i))


def objective(turns, vals, w):
    """Mean quality of what these weights would have chosen."""
    if not turns:
        return 0.0
    return sum(v[pick(t, w)] for t, v in zip(turns, vals)) / len(turns)


def grid(step=0.05):
    n = int(round(1 / step))
    for a in range(n + 1):
        for b in range(n + 1 - a):
            yield dict(form=round(a * step, 4), shift=round(b * step, 4), distress=round((n - a - b) * step, 4))


def _dist(a, b):
    return sum((a[k] - b[k]) ** 2 for k in PARTS)


def fit(turns, vals, current, step=0.05):
    best, best_key = None, None
    for w in grid(step):
        key = (round(objective(turns, vals, w), 9), -_dist(w, current))
        if best_key is None or key > best_key:
            best, best_key = w, key
    return best, best_key[0]


def learn(turns, emph, current=None, step=0.05):
    """Fit the weights. Returns a dict with the weights, in-sample and held-out results, and whether to write."""
    current = current or dict(WEIGHTS)
    useful = [t for t in turns if len(set(t["candidates"])) > 1]
    vals = [[value(q, emph) for q in qualities(t)] for t in useful]
    res = dict(turns=len(useful), conversations=len(set(t["conv"] for t in useful)), current=current, emphasis=emph)
    if len(useful) < MIN_TURNS:
        res.update(weights=current, write=False,
                   why=f"only {len(useful)} logged turns with a real choice (need {MIN_TURNS})")
        return res
    w, obj = fit(useful, vals, current, step)
    res.update(weights=w, fitted=w, learned=obj, at_current=objective(useful, vals, current),
               as_logged=sum(v[t["chosen"]] for t, v in zip(useful, vals)) / len(useful),
               best_possible=sum(max(v) for v in vals) / len(vals),
               changed=sum(1 for t in useful if pick(t, w) != pick(t, current)))
    convs = sorted(set(t["conv"] for t in useful))
    if len(convs) >= 2:
        gains = []
        for c in convs:
            tr = [(t, v) for t, v in zip(useful, vals) if t["conv"] != c]
            te = [(t, v) for t, v in zip(useful, vals) if t["conv"] == c]
            wf, _ = fit([t for t, _ in tr], [v for _, v in tr], current, step)
            tt, tv = [t for t, _ in te], [v for _, v in te]
            gains.append((objective(tt, tv, wf) - objective(tt, tv, current)) * len(te))
        res["held_out_gain"] = sum(gains) / len(useful)
        better = res["held_out_gain"] > 1e-9
        why = "better than the current weights on held-out conversations" if better else \
            "no better than the current weights on held-out conversations"
    else:
        better = res["learned"] > res["at_current"] + 1e-9
        why = "better in sample (only one conversation, so no held-out check)" if better else "no gain in sample"
    res["write"] = better and _dist(w, current) > 1e-12
    res["why"] = why
    if not better:
        res["weights"] = current
    return res


# ---------- writing config.toml

def write_weights(path, w):
    """Set weight_form/shift/distress under [bridge] in a TOML file, keeping everything else as it is."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else []
    keys = {f"weight_{k}": w[k] for k in PARTS}
    start = next((i for i, l in enumerate(lines) if l.strip() == "[bridge]"), None)
    if start is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append("[bridge]")
        start = len(lines) - 1
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"\s*\[", lines[i])), len(lines))
    stamp = time.strftime("%Y-%m-%d")
    for k, v in keys.items():
        idx = next((i for i in range(start + 1, end) if re.match(rf"\s*{k}\s*=", lines[i])), None)
        new = f"{k} = {v:g}".ljust(40) + f"# learned {stamp} (python -m chatel learn)"
        if idx is None:
            ins = end
            while ins > start + 1 and not lines[ins - 1].strip():
                ins -= 1
            lines.insert(ins, new)
            end += 1
        else:
            lines[idx] = new
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def report_md(res, logs, reports, path):
    f = lambda v: "–" if v is None else f"{v:.3f}"
    w, c = res["weights"], res["current"]
    lines = ["# Learned bridge weights", "", f"{time.strftime('%Y-%m-%d %H:%M')} · {len(logs)} logs · "
             f"{len(reports)} compare reports · {res['turns']} turns with a choice in {res['conversations']} conversations",
             "", "| | form | shift | distress |", "|---|---|---|---|",
             f"| current | {c['form']:g} | {c['shift']:g} | {c['distress']:g} |",
             f"| learned | {w['form']:g} | {w['shift']:g} | {w['distress']:g} |", "",
             "Measure emphasis (2 = the Olvasó did worse than plain there): " +
             ", ".join(f"{m} {res['emphasis'][m]:g}" for m in MEASURES), ""]
    if "learned" in res:
        lines += ["| Quality of the chosen candidate (mean) | |", "|---|---|",
                  f"| as logged | {f(res['as_logged'])} |", f"| current weights | {f(res['at_current'])} |",
                  f"| learned weights | {f(res['learned'])} |", f"| best possible | {f(res['best_possible'])} |",
                  f"| held-out gain over current | {f(res.get('held_out_gain'))} |", "",
                  f"Learned weights choose differently in {res['changed']} of {res['turns']} turns.", ""]
    lines += [f"Written to config: {'yes' if res['write'] else 'no'} ({res['why']}).", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def run(cfg, config_path, logs_glob=None, reports_glob=None, out_dir="reports", dry_run=False, step=0.05):
    from .bridge import weights_from
    logs = sorted(glob.glob(logs_glob or os.path.join(cfg["log"]["folder"], "*.jsonl")))
    reports = sorted(glob.glob(reports_glob or os.path.join(out_dir, "compare-*.json")))
    res = learn(load_turns(logs), emphasis(reports), weights_from(cfg.get("bridge")), step)
    md = os.path.join(out_dir, f"learn-{time.strftime('%Y%m%d-%H%M%S')}.md")
    if dry_run:
        res["write"] = False
        res["why"] += "; dry run"
    report_md(res, logs, reports, md)
    if res["write"]:
        write_weights(config_path, res["weights"])
    res["report"] = md
    res["logs"], res["reports"] = len(logs), len(reports)
    return res
