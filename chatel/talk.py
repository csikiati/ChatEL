"""`python -m chatel talk`: a Phase II chat in the terminal. The mouth is a local model through Ollama's raw
completion (no chat template, no state in the prompt); the Olvasó speaks in bursts and may stay silent.

Its body settings come from [olvaso] (drive, throat, clock, hesitation); if the drive is off, the Phase II values are used
(drive 0.025, throat, event clock, hesitation, pattern threshold 1.8).
"""
import os
import time

from .mouth import OllamaRaw
from .reader import Reader, BODY
from .speaker import Speaker


def talk(cfg, a, inp=input, out=print):
    o = cfg.get("olvaso", {})
    body = dict(BODY)
    if not body.get("drive"):
        body.update(drive=0.025, throat=True, clock="event", hesitation=True, thr=1.8)
    log = os.path.join(cfg.get("log", {}).get("folder", "runs"), time.strftime("%Y%m%d-%H%M%S") + "-talk.jsonl")
    rd = Reader(int(o.get("seed", 1)), "en", int(o.get("max_quiet_ticks", 240)), log, settings=dict(mode="talk"),
                body=body)
    mouth = OllamaRaw(**cfg.get("llm", {}))
    sp = Speaker(rd, mouth, a.k, a.words, a.bursts)
    dialogue = []
    t0 = time.time()
    out("Phase II talk. Empty line to quit. Log: " + log)
    while True:
        try:
            u = inp("you> ").strip()
        except EOFError:
            break
        if not u:
            break
        rd.read(u, "you", time.time() - t0)
        dialogue.append(("you", u))
        t = time.time()
        r = sp.speak(dialogue, time.time() - t0)
        reply = r["text"] or "…"
        dialogue.append(("self", r["text"]))
        secs = time.time() - t
        rd.note(kind="reply", seconds=round(secs, 2), bursts=len(r["bursts"]), stopped=r["stopped"])
        out(f"olvasó> {reply}    [{len(r['bursts'])} bursts, stopped by {r['stopped']}, {secs:.1f} s]")
    return 0
