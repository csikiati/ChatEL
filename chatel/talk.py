"""`python -m chatel talk`: a Phase II chat in the terminal. Nothing about the Olvasó's state is ever in the prompt.

With a [steer] section in the config (`--config config.steer.toml`) the mouth is a local model whose activations the
Olvasó's own self-reading steers, few words by few words. Without one it is a model on Ollama, which cannot be steered.

The body settings come from [olvaso] (drive, throat, clock, hesitation); if the drive is off, the Phase II values are used.
"""
import os
import time

from .mouth import OllamaRaw, join
from .reader import Reader, BODY
from .speaker import Flow

HELP = "/steer 0 turns the steering off, /steer 8 on (its strength); /state how steady it reads itself; empty line quits"
LIVED = dict(expressive=True, contagion=0.05, meaning=False, drive=0.025, throat=True, clock="event", hesitation=True, thr=1.8)


def lived_body():
    return dict(BODY) if BODY.get("drive") else dict(LIVED)


def make_mouth(cfg):
    """The steered mouth if the config has [steer], else Ollama's raw completion."""
    if "steer" not in cfg:
        return OllamaRaw(**cfg.get("llm", {}))
    from . import steer
    try:
        m = steer.make(cfg["steer"], temperature=float(cfg["steer"].get("temperature", 0.8)))
    except ImportError as ex:
        raise RuntimeError(f"the steered mouth needs torch and transformers (see the README): {ex}") from ex
    m.mode = "self"
    return m


def describe(rd, mouth):
    rel = rd.s12.relative()["constancy"]
    how = "as usual" if abs(rel - 0.5) < 0.1 else "steadier than usual" if rel > 0.5 else "less steady than usual"
    push = f", last push {mouth.last_scale:+.1f} of {mouth.multiplier:g}" if hasattr(mouth, "last_scale") else ", not steered"
    return f"it reads its steadiness as {rd.s12.read_state()['constancy']:.2f}, {how}{push}"


def talk(cfg, a, inp=input, out=print, mouth=None):
    from . import meaning
    meaning.info()                                    # stops here, before a model loads, if the lexicon is missing
    if mouth is None:
        try:
            mouth = make_mouth(cfg)
        except RuntimeError as ex:
            out(str(ex))
            return 2
    o = cfg.get("olvaso", {})
    log = os.path.join(cfg.get("log", {}).get("folder", "runs"), time.strftime("%Y%m%d-%H%M%S") + "-talk.jsonl")
    steered = hasattr(mouth, "multiplier")
    rd = Reader(int(o.get("seed", 1)), "en", int(o.get("max_quiet_ticks", 240)), log, body=lived_body(),
                settings=dict(mode="talk", mouth=mouth.model, multiplier=mouth.multiplier if steered else None))
    flow = Flow(rd, mouth, a.words)
    dialogue, t0, turn = [], time.time(), 0
    out(f"Olvasó speaks through {mouth.model}, {'steered' if steered else 'not steered'}. {HELP}\nlog: {log}")
    while True:
        try:
            u = inp("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            break
        if u == "/state":
            out("  " + describe(rd, mouth))
            continue
        if u.startswith("/steer"):
            try:
                strength = float(u.split()[1])
            except (IndexError, ValueError):
                strength = -1.0
            if not steered:
                out("  this mouth cannot be steered: start with --config config.steer.toml")
            elif not 0 <= strength <= 16:
                out("  /steer and a number from 0 (off) to 16")
            else:
                mouth.multiplier = strength
                rd.note(kind="steer", multiplier=strength)
                out(f"  steering strength {strength:g}")
            continue
        turn += 1
        rd.read(u, "you", time.time() - t0)
        dialogue.append(("you", u))
        mouth.seed_offset = 100000 * turn             # another turn, other words
        t, first = time.time(), []

        def words(c, push, start):
            first.append(time.time() - t)
            out("olvasó> " + c if start else join("x", c)[1:], end="", flush=True)
        try:
            r = flow.speak(dialogue, time.time() - t0, words)
        except RuntimeError as ex:                    # e.g. Ollama is not running, or the GPU is out of memory
            out(f"  (mouth: {ex})")
            dialogue.pop()
            continue
        dialogue.append(("self", r["text"]))
        secs = time.time() - t
        rd.note(kind="reply", seconds=round(secs, 2), first=round(first[0], 2) if first else None,
                bursts=len(r["bursts"]), stopped=r["stopped"])
        push = f", push {r['bursts'][0]['steer']:+.1f} to {r['bursts'][-1]['steer']:+.1f}" if steered and r["bursts"] else ""
        out(("" if r["text"] else "olvasó> …") + f"    [{secs:.1f} s{push}]")
    return 0
