"""Phase II body: the endolexis Olvasó, wrapped (endolexis itself is unchanged).

Three things are added, each off by default so that Phase I runs replay exactly:

  drive    what is said acts on the hidden dynamics (plan-20261209-restructure.md, principle 10). Each tick a small
           content drive `G·u` is added inside body_step, where `u` is a fixed, low-dimensional bodily susceptibility
           to what words mean (see Resonance). It is never read out, never shown to the mouth, never optimised
           against. It is an innate coupling, like stage 9 contagion already is.
  throat   while it speaks, its felt act channel (the throat, `feel()` channel 6) is on, as for any act of its own.
           So its own speech is felt as its own, not as text from an absent body.
  elapse   a pause is lived as one stretch of time, not as hundreds of quiet ticks: the hidden quantities, its
           habituation to the outside and the fading word and screen relax in closed form. Nothing is learned
           during it and no noise is drawn.
"""
import json
import math
import os

from endolexis import Olvaso, OL
from endolexis.engine import oclip, body_look


TICK_S = 0.25          # one tick is a quarter second in the Olvasó's time


class LivedOlvaso(Olvaso):
    """An Olvasó whose body can be moved by what words mean, that feels its own speaking, and lives pauses whole."""

    def __init__(self, seed):
        super().__init__(seed)
        self.G = 0.0                 # content drive gain per tick (0 = Phase I)
        self.u = (0.0, 0.0, 0.0, 0.0)
        self.throat = False          # True while it is speaking
        self.rewards = None          # set to a list to record the engine's own reward, tick by tick
        self.felt_log = None         # set to a list to record its outside (x) and felt channels (y), tick by tick

    def feel(self, acted):
        return super().feel(1 if (acted or self.throat) else 0)

    def body_step(self, x, acted):
        super().body_step(x, acted)
        if self.G:
            self.h = [oclip(v + self.G * self.u[i], 0, 1) for i, v in enumerate(self.h)]

    def tick(self, *a, **kw):
        r = super().tick(*a, **kw)
        if self.rewards is not None:
            lr = getattr(self, "last_r", None)
            self.rewards.append(lr["r"] if lr is not None and self.belief is not None else 0.0)
        if self.felt_log is not None and "y" in r:
            self.felt_log.append(list(r["x"]) + list(r["y"]))     # what reaches it from outside, then what it feels
        return r

    def elapse(self, seconds, presence=0.05):
        """A pause of `seconds`, lived whole: everything that relaxes on its own relaxes; nothing is learned."""
        n = max(0, int(round(seconds / TICK_S)))
        if n == 0:
            return 0
        h = self.h
        h[0] = 0.42 + (h[0] - 0.42) * 0.98 ** n
        h[1] = 0.7 + (h[1] - 0.7) * 0.98 ** n
        tgt = 0.2 + 0.6 * presence
        h[2] = tgt + (h[2] - tgt) * 0.97 ** n
        h[3] = h[3] * 0.85 ** n
        self.h = [oclip(v, 0, 1) for v in h]
        self.company_t = max(0, self.company_t - n)
        # what a quiet outside looks like (outside() without its noise): habituation relaxes towards it
        s = self.screen["str"] * 0.93 ** n
        a = self.screen["hue"] * math.pi / 180
        ws = self.word["str"] * 0.95 ** n
        wc = self.word["code"]
        xq = [0.5 + 0.5 * math.cos(a) * s, 0.5 + 0.5 * math.sin(a) * s, s, 0.0, 0.4, 0.0, 0.5, 0.5, presence,
              0.5 + (wc[0] - 0.5) * ws, 0.5 + (wc[1] - 0.5) * ws, 0.5 + (wc[2] - 0.5) * ws,
              0.5, 0.5, 0.5, 0.5] + list(body_look(self.h))
        for i in range(3, OL.HEAR):
            xq.append(0.5 + ((wc[i] if i < len(wc) else 0.5) - 0.5) * ws)
        k = 0.95 ** n
        self.xavg = [q + (v - q) * k for v, q in zip(self.xavg, xq)]
        self.screen["str"] = s
        self.screen["vx"] *= 0.93 ** n
        self.screen["vy"] *= 0.93 ** n
        self.word["str"] = ws
        self.age += n
        return n


# ---------- the innate resonance: what a word means, felt as a push on the body
# A fixed, low-dimensional susceptibility (plan §6): threat unsettles, trust and joy steady, arousal charges.
# Word emotions come from the NRC Emotion Lexicon (chatel/meaning.py loads it; research use only, not bundled).
# Weights per lexicon tag; a word's push is the clipped sum of its tags. The lexicon's own positive/negative tags
# count too, so that "good" (tagged anticipation, joy, positive, surprise, trust) steadies rather than startles.
STEADY = dict(fear=-1.0, sadness=-0.6, anger=-0.6, disgust=-0.4, surprise=-0.3, negative=-0.4,
              trust=0.8, joy=0.5, positive=0.4)
CHARGE = dict(anger=0.5, anticipation=0.4, joy=0.3, surprise=0.5, fear=0.5, sadness=-0.4)

_TAGS = None


def tags(word):
    """The lexicon's tags for a word (emotions plus positive/negative); the built-in steadiness words of
    chatel/meaning.py replace the lexicon's tags for those words."""
    global _TAGS
    if _TAGS is None:
        from .meaning import OWN, _load
        _load()
        raw = {}
        path = os.path.join("resources", "emolex.json")
        try:
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    raw = json.load(f)
            else:
                import importlib.resources as ir
                raw = json.loads(ir.files("nrclex.data").joinpath("nrc_en.json").read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        _TAGS = {w: frozenset(t) for w, t in raw.items()}
        for w, es in OWN.items():
            _TAGS[w] = frozenset(es + (("negative",) if set(es) & {"fear", "sadness"} else ("positive",) if es else ()))
    return _TAGS.get(word.lower(), frozenset()) if word else frozenset()


def word_drive(word):
    """(charge, steadiness, contact, effort) push of one word, before fading."""
    ts = tags(word)
    if not ts:
        return (0.0, 0.0, 0.0, 0.0)
    st = max(-1.0, min(1.0, sum(STEADY.get(t, 0.0) for t in ts)))
    ch = max(-1.0, min(1.0, sum(CHARGE.get(t, 0.0) for t in ts)))
    return (ch, st, 0.0, 0.0)


# ---------- hesitation: how wavering speech is felt (weights fixed before any run on rated replies)
# Speech that trails off, stutters or hedges unsettles, whoever speaks it. (Short sentences on their own are not
# counted: "I'm listening." is not wavering.) Like the lexicon,
# this is an innate susceptibility, not a reading: it only pushes steadiness.
HESITATION = dict(trail=-0.8, stutter=-0.8, hedge=-0.5)
_NEG_HEDGE = {("don't", "know"), ("dont", "know"), ("not", "sure"), ("no", "idea"), ("can't", "say")}


def hesitation_marks(evs):
    """Per word event: the steadiness push of its hesitation form (0 for none). evs: textsense.word_events."""
    out = []
    for k, ev in enumerate(evs):
        m = 0.0
        prev = evs[k - 1]["w"] if k else None
        if ev.get("trail"):
            m += HESITATION["trail"]
        if prev is not None and ev["w"] == prev:
            m += HESITATION["stutter"]
        if ev["uncertain"] or (prev, ev["w"]) in _NEG_HEDGE:
            m += HESITATION["hedge"]
        out.append(max(-1.0, m))
    return out


class Resonance:
    """Per reader: turns each word into a drive that fades over the next words (fade per tick)."""

    def __init__(self, fade=0.8, scramble=None, lexicon=None):
        self.fade = fade
        self.u = [0.0, 0.0, 0.0, 0.0]
        self.scramble = scramble     # control: a dict word -> other word, so meaning is shuffled across words
        self.lexicon = lexicon       # M5: None = the fixed NRC coupling; a dict word -> (charge, steadiness) = learned

    def word(self, w, hesitation=0.0):
        if w and self.scramble is not None:
            w = self.scramble.get(w.lower(), w)
        if self.lexicon is None:
            d = list(word_drive(w))
        else:
            c, st = self.lexicon.get(w.lower(), (0.0, 0.0)) if w else (0.0, 0.0)
            d = [c, st, 0.0, 0.0]
        d[1] = max(-1.0, min(1.0, d[1] + hesitation))
        self.u = [max(-1.5, min(1.5, self.fade * a + b)) for a, b in zip(self.u, d)]
        return tuple(self.u)


def scrambled_lexicon(seed=0):
    """A control: every lexicon word is read as the meaning of another, random lexicon word."""
    import random
    tags("a")
    ws = sorted(_TAGS)
    perm = ws[:]
    random.Random(seed).shuffle(perm)
    return dict(zip(ws, perm))
