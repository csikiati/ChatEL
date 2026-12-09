"""The 12-dimensional core of note 3, read from an Olvasó and the text it is reading.

The first four are the Olvasó's own hidden quantities (charge, steadiness, contact, effort). They are given twice:
  - `state`: their true values (the observer's view; the Olvasó never sees them),
  - `read`:  what the Olvasó reads itself as: the inner state that goes with the pattern it reads itself as now.
The other eight are slow inner quantities, each moved by one or two signals: some from the Olvasó's own working
(how unsure its reading is, how new its outside is, whether it acted), some from the form of the text.
Every value is between 0 and 1; 0.5 means neutral for valence. Nothing here is random.
"""
import math

import numpy as np

from .selfread import SelfRead, features as _read_features

DIMS = ["charge", "constancy", "connection", "effort", "novelty", "uncertainty", "coherence", "valence",
        "intimacy", "agency", "rhythm", "complexity"]
HU = {"charge": "töltés", "constancy": "állandóság", "connection": "kapcsolat", "effort": "erőfeszítés",
      "novelty": "újszerűség", "uncertainty": "bizonytalanság", "coherence": "koherencia", "valence": "valencia",
      "intimacy": "meghittség", "agency": "ágencia", "rhythm": "ritmus", "complexity": "komplexitás"}

# how fast each slow quantity follows its signal, per tick (a word is one tick)
RATE = dict(novelty=0.15, uncertainty=0.10, coherence=0.05, valence=0.08, intimacy=0.03, agency=0.04,
            rhythm=0.30, complexity=0.08)
RECENT = 200  # content words remembered for coherence
STAT_HORIZON = 400   # ticks: how far back 'usual' reaches (tick clock)
MSG_HORIZON = 10     # messages: how far back 'usual' reaches when it is learned once per message (event clock)
SD_FLOOR = 0.05


def _clip(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _ema(old, target, rate):
    return old + rate * (target - old)


class Self12:
    def __init__(self, stats="tick"):
        self.stats_per = stats    # "tick": 'usual' learned every tick (Phase I); "message": once per message
        self.v = dict(novelty=0.5, uncertainty=0.5, coherence=0.5, valence=0.5, intimacy=0.3, agency=0.2,
                      rhythm=0.5, complexity=0.3)
        self.h = [0.4, 0.7, 0.45, 0.15]
        self.read = [0.4, 0.7, 0.45, 0.15]
        self.recent = []          # recent content words, oldest first
        self.seen = set()         # every content word ever met
        self.own_words = {}       # words it said itself -> tick when said (for uptake)
        self.felt = None
        self.prev_reading = -1
        self.gaps = []            # seconds between messages from the other side
        r0 = self.read_state()
        self.mean = dict(r0)      # how it usually is: a slow running mean and variance of each dimension
        self.var = {k: SD_FLOOR ** 2 for k in DIMS}
        self.nstat = 0
        self.reader = SelfRead()  # reads the hidden quantities from engine-own quantities only (not the engine's hm)
        self._sm = None
        self.felt_bad = 0.0       # how bad it feels, smoothed: the engine's own felt channel, not its hidden h
        self.trace = None         # set to a list to record (features, true h) for fitting the self-reading

    # ---------- per tick
    def tick(self, e, r, ev=None, speaker="you", maxc=60):
        """e: the Olvaso after its tick; r: what tick() returned; ev: the word event read this tick (or None)."""
        v = self.v
        self.h = [float(x) for x in e.h]
        self._sm, f = _read_features(e, r, self._sm)
        self.felt_bad = float(self._sm[7]) / 3      # y[7] is 3 × distress: the innate "how bad it feels" channel
        if self.trace is not None:
            self.trace.append((f, list(self.h)))
        if self.reader.W is not None:
            self.read = self.reader.read(f)
        # the Olvasó's reading of itself is nearly always one clear pattern, so its unsureness shows as
        # switching between readings and as error in forecasting its own feeling
        switch = 1.0 if r["reading"] != self.prev_reading else 0.0
        self.prev_reading = r["reading"]
        clar = min(1.0, getattr(e, "last_clar", 0.0) / 0.08)
        felt = r["y"][-1] / 3
        x = r["x"]
        nov_out = sum(abs(x[i] - e.xavg[i]) for i in range(12)) / 12

        # novelty: new words and an outside that differs from what it is used to
        new = 0.0
        recur = 0.0
        if ev is not None and ev["content"]:
            w = ev["w"]
            new = 0.0 if w in self.seen else 1.0
            recur = 1.0 if w in self.recent else 0.0
            self.seen.add(w)
            self.recent.append(w)
            if len(self.recent) > RECENT:
                self.recent.pop(0)
        v["novelty"] = _ema(v["novelty"], _clip(0.5 * new + 0.5 * min(1.0, 3 * nov_out)), RATE["novelty"])

        # uncertainty: its reading of itself keeps switching, it forecasts its feeling badly, the text asks and hedges
        marks = 1.0 if ev is not None and (ev["question"] or ev["uncertain"]) else 0.0
        v["uncertainty"] = _ema(v["uncertainty"], _clip(0.35 * clar + 0.3 * switch + 0.35 * marks),
                                RATE["uncertainty"])

        # coherence: the text returns to what it was about, and its reading of itself holds
        if ev is not None and ev["content"]:
            v["coherence"] = _ema(v["coherence"], _clip(0.6 * recur + 0.4 * (1 - switch)), RATE["coherence"])
        else:
            v["coherence"] = _ema(v["coherence"], 1 - switch, RATE["coherence"] / 4)

        # valence: feeling better or worse than a moment ago, and the colour of the words
        tgt = 0.5
        if self.felt is not None:
            tgt = 0.5 + 0.5 * math.tanh(4 * (self.felt - felt))
        if ev is not None and (ev["good"] or ev["bad"]):
            tgt = 0.5 * tgt + 0.5 * (1.0 if ev["good"] and not ev["bad"] else 0.0)
        v["valence"] = _ema(v["valence"], tgt, RATE["valence"])
        self.felt = felt

        # intimacy: being spoken to, of 'I', 'you' and 'we', by the other; and its contact
        if ev is not None and speaker != "self":
            addr = 1.0 if (ev["you"] or ev["we"] or ev["me"]) else 0.0
            v["intimacy"] = _ema(v["intimacy"], _clip(0.6 * addr + 0.4 * e.h[2]), RATE["intimacy"])
        else:
            v["intimacy"] = _ema(v["intimacy"], e.h[2] * 0.6, RATE["intimacy"] / 3)

        # agency: it acted, or the other took up a word it said
        acted = 1.0 if r["act"] > 0 else 0.0
        if r.get("said"):
            self.own_words[r["said"]] = e.age
        uptake = 0.0
        if ev is not None and speaker not in ("self",) and ev["w"] in self.own_words \
                and e.age - self.own_words[ev["w"]] < 2000:
            uptake = 1.0
        v["agency"] = _ema(v["agency"], max(acted, uptake), RATE["agency"] * (4 if uptake else 1))

        # complexity: clauses in the text, and how many patterns its world takes
        if ev is not None:
            c = (1.0 if ev["sub"] else 0.0) + (0.5 if ev["comma"] else 0.0)
            v["complexity"] = _ema(v["complexity"], _clip(0.6 * min(1.0, c) + 0.4 * len(e.n) / maxc),
                                   RATE["complexity"])
        for k in v:
            v[k] = _clip(v[k])
        if self.stats_per == "tick":
            self._stats()

    def end_message(self):
        """After a whole message: with the event clock, this is when 'usual' is learned."""
        if self.stats_per == "message":
            self._stats(MSG_HORIZON)

    def _stats(self, horizon=STAT_HORIZON):
        self.nstat += 1
        a = max(1.0 / self.nstat, 1.0 / horizon)
        for k, x in self.read_state().items():
            d = x - self.mean[k]
            self.mean[k] += a * d
            self.var[k] = (1 - a) * (self.var[k] + a * d * d)

    def relative(self):
        """Each dimension against how it usually is: 0.5 usual, towards 1 clearly more, towards 0 clearly less."""
        r = self.read_state()
        return {k: round(0.5 + 0.5 * math.tanh((r[k] - self.mean[k]) / (1.5 * max(SD_FLOOR, math.sqrt(self.var[k])))), 6)
                for k in DIMS}

    # ---------- per message
    def message(self, feats, gap_s=None, speaker="you"):
        """Rhythm: a steady beat in the sentences of the other side, and in the pauses between its messages."""
        if feats["words"] == 0 or speaker == "self":
            return
        reg = 1.0 - min(1.0, feats["sentence_cv"])
        if gap_s is not None and gap_s > 0:
            self.gaps = (self.gaps + [gap_s])[-8:]
        if len(self.gaps) >= 3:
            m = sum(self.gaps) / len(self.gaps)
            sd = math.sqrt(sum((g - m) ** 2 for g in self.gaps) / len(self.gaps))
            reg = 0.5 * reg + 0.5 * (1.0 - min(1.0, sd / m if m else 1.0))
        self.v["rhythm"] = _clip(_ema(self.v["rhythm"], reg, RATE["rhythm"]))

    def state(self):
        """The 12 numbers, true hidden quantities first."""
        return dict(zip(DIMS, [round(x, 6) for x in self.h + [self.v[k] for k in DIMS[4:]]]))

    def read_state(self):
        """The 12 numbers as it reads itself: its reading of the four hidden quantities, then the other eight."""
        return dict(zip(DIMS, [round(x, 6) for x in self.read + [self.v[k] for k in DIMS[4:]]]))
