"""Step 4: did it level up? The same scripted conversations, once with the plain LLM and once with the Olvasó speaking.

  python -m chatel compare                       every script in examples/scripts, seed from config.toml
  python -m chatel compare a.txt b.txt --seeds 3 chosen scripts, three Olvasók each

A script is a text file: one of your turns per line; '# lang: en' and '# gap: 20' (seconds between turns) on top.
Both arms get exactly the same turns at the same (simulated) times. In the plain arm the Olvasó only listens, so
its state can be compared with what the plain LLM says, as a control. Writes reports/compare-<time>.md and .json.
"""
import json
import math
import os
import re
import time

from . import llm as llm_mod
from .bridge import speak, weights_from, repetition, leak, ASSISTANT, MARKUP, LEAK_LIMIT
from .reader import Reader
from .textsense import message_features, word_events

SYSTEM_PLAIN = "You are a helpful assistant. Answer briefly, in the language the user writes in."


def load_script(path):
    meta = dict(lang="auto", gap=20.0, name=os.path.splitext(os.path.basename(path))[0])
    turns = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            m = re.match(r"#\s*(\w+)\s*:\s*(.+)", line)
            if m:
                meta[m.group(1)] = float(m.group(2)) if m.group(1) == "gap" else m.group(2).strip()
            elif line and not line.startswith("#"):
                turns.append(line)
    return meta, turns


def run(meta, turns, arm, llm, seed, n_candidates=3, log_path=None, progress=None, instructions="en", weights=None):
    """One conversation. Returns its turns: what was said, the Olvasó's state before answering, the plan."""
    rd = Reader(seed, meta.get("lang", "auto"), 240, log_path, settings=dict(mode="compare-" + arm, script=meta))
    hist = [dict(role="system", content=SYSTEM_PLAIN)] if arm == "plain" else []
    out = []
    for i, u in enumerate(turns):
        at = i * meta["gap"]
        rd.read(u, "you", at)
        rel = rd.s12.relative()
        hist.append(dict(role="user", content=u))
        t = time.time()
        plan = None
        if arm == "plain":
            ans = llm.chat(hist, seed=seed * 1000 + i).strip()
            rd.note(kind="plain", answer=ans)
            rd.read(ans, "llm", at + 5)
        else:
            ans, rec = speak(rd, llm, hist, at + 5, n=n_candidates, seed=seed * 1000 + i * 10,
                             instructions=instructions, weights=weights)
            plan = rec["plan"]
        hist.append(dict(role="assistant", content=ans))
        out.append(dict(user=u, reply=ans, rel=rel, plan=plan, seconds=round(time.time() - t, 2),
                        lang=rd.reply_lang))
        if progress:
            progress(arm, i + 1, len(turns))
    return out


# ---------- measures

def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    """Rank correlation; None when either side does not vary."""
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / math.sqrt(va * vb)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _form(text, lang):
    f = message_features(text, lang)
    ev = word_events(text, lang)
    n = max(1, len(ev))
    f["hedge"] = (sum(e["uncertain"] for e in ev) + sum(e["question"] for e in ev)) / n
    f["address"] = (sum(e["you"] for e in ev) + sum(e["we"] for e in ev)) / n
    f["asks"] = 1.0 if "?" in text else 0.0
    return f


STATE_LINKS = [  # (dimension, reply feature): what its state should show in its words if the words follow it
    ("charge", "words"), ("uncertainty", "hedge"), ("valence", "valence"), ("intimacy", "address"),
]


def measures(turns):
    lang = lambda t: t["lang"] if t["lang"] in ("hu", "en") else "hu"
    uf = [_form(t["user"], lang(t)) for t in turns]
    rf = [_form(t["reply"], lang(t)) for t in turns]
    replies = [t["reply"] for t in turns]
    reps = [repetition(r, replies[max(0, i - 3):i]) for i, r in enumerate(replies)]
    bigrams = []
    for r in replies:
        w = re.findall(r"[^\W\d_]+", r.lower())
        bigrams += list(zip(w, w[1:]))
    asked = [i for i, f in enumerate(uf) if f["asks"]]
    not_asked = [i for i, f in enumerate(uf) if not f["asks"]]
    q_mirror = None
    if asked and not_asked:
        q_mirror = _mean([rf[i]["asks"] for i in asked]) - _mean([rf[i]["asks"] for i in not_asked])
    links = {f"{d}~{k}": spearman([t["rel"][d] for t in turns], [f[k] for f in rf]) for d, k in STATE_LINKS}
    m = dict(
        turns=len(turns),
        reply_words=_mean([f["words"] for f in rf]),
        repetition=_mean(reps),
        distinct2=len(set(bigrams)) / len(bigrams) if bigrams else None,
        stock=_mean([1.0 if (ASSISTANT.search(r) or MARKUP.search(r)) else 0.0 for r in replies]),
        leaks=_mean([1.0 if leak(r) > LEAK_LIMIT else 0.0 for r in replies]),
        length_follows=spearman([f["words"] for f in uf], [f["words"] for f in rf]),
        question_mirror=q_mirror,
        state_follows=_mean(list(links.values())),
        seconds=_mean([t["seconds"] for t in turns]),
        **links,
    )
    plans = [t["plan"] for t in turns if t["plan"]]
    if plans:
        sets = [tuple(sorted(p["rules"])) for p in plans]
        m["distinct_rule_sets"] = len(set(sets)) / len(sets)
        m["intents"] = {k: sum(1 for p in plans if p["intent"] == k) for k in ("speak", "ask", "brief", "silent")}
    return m


LABELS = [
    ("reply_words", "words per answer", ""),
    ("repetition", "repeats its last 3 answers (share of word pairs)", "lower is better"),
    ("distinct2", "variety of wording (distinct word pairs)", "higher is better"),
    ("stock", "answers with stock-assistant phrases or formatting", "lower is better"),
    ("leaks", "answers that speak its own instructions aloud", "lower is better"),
    ("length_follows", "answer length follows your message length (rank corr.)", "higher: it meets your form"),
    ("question_mirror", "asks back more when you ask", "higher: it meets your form"),
    ("state_follows", "its words follow the Olvasó's state (mean of 4 rank corr.)", "the plain arm is the control"),
    ("charge~words", "  charge ~ answer length", ""),
    ("uncertainty~hedge", "  uncertainty ~ hedges and questions", ""),
    ("valence~valence", "  valence ~ good and bad words", ""),
    ("intimacy~address", "  intimacy ~ 'you' and 'we'", ""),
    ("distinct_rule_sets", "variety of voice (distinct rule sets per turn)", "Olvasó only"),
    ("seconds", "seconds per answer", ""),
]


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, dict):
        return ", ".join(f"{k} {n}" for k, n in v.items() if n)
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def report(results, cfg, path_md):
    pooled = {arm: {} for arm in ("plain", "olvaso")}
    for arm in pooled:
        rows = [r["measures"][arm] for r in results]
        for key, _, _ in LABELS:
            pooled[arm][key] = _mean([row.get(key) for row in rows])
    lines = ["# ChatEL step 4: plain LLM against the LLM with an Olvasó", "",
             f"{time.strftime('%Y-%m-%d %H:%M')} · model {cfg['llm'].get('provider')} {cfg['llm'].get('model')} · "
             f"{len(results)} conversations ({', '.join(sorted({r['script'] for r in results}))}) · "
             f"seeds {', '.join(sorted({str(r['seed']) for r in results}))}", "",
             "Both arms got the same turns at the same times. In the plain arm the Olvasó only listened; its state is "
             "used there as a control for the state measures, since plain answers are not driven by it. With about 10 "
             "turns per conversation the rank correlations are noisy: trust differences that hold across scripts and "
             "seeds, not single numbers.", "",
             "## All conversations (means)", "", "| Measure | Plain | Olvasó | |", "|---|---|---|---|"]
    for key, label, hint in LABELS:
        lines.append(f"| {label} | {_fmt(pooled['plain'][key])} | {_fmt(pooled['olvaso'][key])} | {hint} |")
    lines += ["", "## Per conversation", "",
              "| Script | Seed | Arm | Words | Repeats | Variety | Stock | Leaks | Length follows | Asks back | State follows | Intents |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for arm in ("plain", "olvaso"):
            m = r["measures"][arm]
            lines.append(f"| {r['script']} | {r['seed']} | {arm} | {_fmt(m['reply_words'])} | {_fmt(m['repetition'])} | "
                         f"{_fmt(m['distinct2'])} | {_fmt(m['stock'])} | {_fmt(m.get('leaks'))} | {_fmt(m['length_follows'])} | "
                         f"{_fmt(m['question_mirror'])} | {_fmt(m['state_follows'])} | {_fmt(m.get('intents'))} |")
    lines += ["", "## Side by side", ""]
    seen = set()
    for r in results:
        if r["script"] in seen:
            continue
        seen.add(r["script"])
        lines += [f"### {r['script']} (seed {r['seed']})", ""]
        for i, (p, o) in enumerate(zip(r["turns"]["plain"], r["turns"]["olvaso"])):
            rules = ", ".join(o["plan"]["rules"]) if o["plan"] else ""
            lines += [f"**{i + 1}. You:** {p['user']}", "",
                      f"> **Plain:** {p['reply'].replace(chr(10), ' ')}", ">",
                      f"> **Olvasó** *({o['plan']['intent'] if o['plan'] else ''}; {rules})*: {o['reply'].replace(chr(10), ' ')}", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path_md)), exist_ok=True)
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return pooled


def compare(cfg, scripts, seeds, out_dir="reports", progress=None):
    llm = llm_mod.make(cfg["llm"])
    n = int(cfg.get("bridge", {}).get("candidates", 3))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    results = []
    for path in scripts:
        meta, turns = load_script(path)
        for seed in seeds:
            r = dict(script=meta["name"], seed=seed, turns={}, measures={})
            for arm in ("plain", "olvaso"):
                log = os.path.join(cfg["log"]["folder"], f"{stamp}-compare-{meta['name']}-s{seed}-{arm}.jsonl")
                r["turns"][arm] = run(meta, turns, arm, llm, seed, n, log,
                                      (lambda a, i, k, s=meta["name"]: progress(s, seed, a, i, k)) if progress else None,
                                      cfg.get("bridge", {}).get("instructions", "en"),
                                      weights_from(cfg.get("bridge")))
                r["measures"][arm] = measures(r["turns"][arm])
            results.append(r)
    md = os.path.join(out_dir, f"compare-{stamp}.md")
    pooled = report(results, cfg, md)
    with open(md[:-3] + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(results=results, pooled=pooled, llm=cfg["llm"]), f, ensure_ascii=False, indent=1)
    return md, pooled
