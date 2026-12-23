"""The Reader: one Olvasó whose outside world is text.

Each word of a message is one tick of the Olvasó (a quarter second in its time). A word reaches it as a sound in
the speaker's voice, with the form of the text around it (see SENSE below). A pause between messages is felt as
quiet ticks. Everything that happens is written to a JSONL log, and `replay` runs a log again and checks that
the same states come out.
"""
import json
import os
import time

import endolexis
from endolexis import reset, OL

from .body import LivedOlvaso, Resonance, hesitation_marks
from . import meaning
from .meaning import Meaning
from .self12 import Self12, DIMS
from .textsense import word_events, message_features, detect_lang

VOICE = {"you": 0, "self": 1, "file": 2, "llm": 3}
PRESENCE = {"you": 0.8, "file": 0.6, "llm": 0.6, "self": 0.15}

# How a word becomes the Olvasó's outside (its 18 channels; colours and pointer are not used by text):
#   typing   <- word length                  vowels   <- vowel share of the word
#   speed    <- end of sentence (. ! ?)      px, py   <- place in the message, place among its sentences
#   presence <- who speaks (you 0.8, a file or the LLM 0.6, itself 0.15)
#   the other's body (only when someone else speaks):
#     size <- message length, trembling <- questions and hedges, reaching out <- 'you' and 'we',
#     stirring <- exclamations and emotional words
#   the word itself, as a sound in the speaker's voice (content words only; small words are heard as rhythm)


# How its body and its own speech are coupled (set from [olvaso] in the config with configure()):
#   expressive  its own words are also its visible expression: hedges and questions show as trembling, 'you'/'we' as
#               reaching out, exclamations and feeling words as stirring, as they do for the other's words
#   contagion   endolexis stage 9: what it sees trembling more than itself unsettles it (per tick). With expressive on,
#               that includes its own shaky speech, so what it says acts back on how steady it is.
#   meaning     what words mean acts on it too (chatel/meaning.py): emotional colour, trembling, company
#   Phase II (chatel/body.py; all off by default, so Phase I runs replay exactly):
#   drive       gain G of the content drive: what words mean acts on the hidden dynamics (0 = off)
#   throat      its felt act channel is on while it speaks its own words
#   clock       "tick": a pause is quiet ticks (4 a second, up to max_quiet_ticks); "event": a pause is lived whole
#               (LivedOlvaso.elapse) and then felt as one quiet tick, and 'usual' is learned once per message
#   hesitation  with the drive on: trailing off, stuttering, hedging and fragments unsettle too (chatel/body.py)
#   thr         how different a moment must be before it learns a new pattern (endolexis OL.THR, default 2.5). A life of
#               words alone looks alike to it: at 2.5 it forms 5 to 13 patterns in a 20-turn chat with the event clock
BODY = dict(expressive=False, contagion=0.0, meaning=False, drive=0.0, throat=False, clock="tick", hesitation=False,
            thr=2.5)


def configure(o):
    """Take the body settings from the [olvaso] section of the config."""
    BODY["expressive"] = bool(o.get("expressive", False))
    BODY["contagion"] = float(o.get("contagion", 0.0))
    BODY["meaning"] = bool(o.get("meaning", False))
    BODY["drive"] = float(o.get("drive", 0.0))
    BODY["throat"] = bool(o.get("throat", False))
    BODY["clock"] = str(o.get("clock", "tick"))
    BODY["hesitation"] = bool(o.get("hesitation", False))
    BODY["thr"] = float(o.get("thr", 2.5))
    if "lexicon" in o:                    # "nrc" (default) or "builtin"; CHATEL_LEXICON sets it without a config
        meaning.use(str(o["lexicon"]))


def _seen(ev, msg):
    return [
        min(1.0, msg["words"] / 60),
        min(1.0, 0.2 + 0.6 * (ev["question"] or ev["uncertain"]) + 0.5 * msg["uncertain"]),
        min(1.0, 0.2 + 0.6 * (ev["you"] or ev["we"]) + 0.5 * (msg["you"] + msg["we"])),
        min(1.0, 0.2 + 0.5 * (ev["exclaim"] or ev["good"] or ev["bad"])),
    ]


def _sense(ev, speaker, msg, expressive=False):
    s = dict(
        typing=min(1.0, ev["length"] / 10),
        vowels=ev["vowels"],
        speed=0.7 if ev["stop"] else (0.4 if ev["comma"] else 0.1),
        px=ev["pos"], py=ev["sent"],
        presence=PRESENCE.get(speaker, 0.6),
    )
    if speaker == "self" and not expressive:
        s["unseen"] = True
    else:
        s["seen"] = _seen(ev, msg)
    return s


class Reader:
    def __init__(self, seed=1, lang="auto", max_quiet_ticks=240, log_path=None, settings=None, body=None):
        self.body = dict(BODY if body is None else body)
        for k, v in dict(meaning=False, drive=0.0, throat=False, clock="tick", hesitation=False, thr=2.5).items():
            self.body.setdefault(k, v)
        # what words mean acts on it only with one of these on; then the lexicon must be there (LexiconMissing if not)
        self.lexicon = meaning.info() if self.body["drive"] or self.body["meaning"] else None
        self.meaning = Meaning()
        self.resonance = Resonance()
        reset(RECALL=True, VOICES=True, CONTAGION=self.body["contagion"], THR=self.body["thr"])
        self.seed, self.lang, self.max_quiet = seed, lang, max_quiet_ticks
        self.e = LivedOlvaso(seed)
        self.e.G = self.body["drive"]
        self.event_clock = self.body["clock"] == "event"
        self.s12 = Self12(stats="message" if self.event_clock else "tick")
        self.last_at = None
        self.messages = 0
        self.reply_lang = "hu" if lang == "auto" else lang   # the language of the other side, last seen
        self.last_came = []   # words that came to it while reading the last message
        self.log_path = log_path
        self.settings = settings or {}
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            self._write(dict(type="start", chatel=_version(), endolexis=getattr(endolexis, "__version__", "?"),
                             seed=seed, lang=lang, max_quiet_ticks=max_quiet_ticks, settings=self.settings, body=self.body,
                             lexicon=self.lexicon,
                             wall=time.strftime("%Y-%m-%d %H:%M:%S")))

    def _write(self, rec):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def quiet(self, ticks, presence=0.05):
        """Time passing with nothing to read."""
        for _ in range(ticks):
            r = self.e.tick(dict(presence=presence, typing=0.0, speed=0.0))
            self.s12.tick(self.e, r, None, "none", OL.MAXC)

    def read(self, text, speaker="you", at=None, note=None):
        """Read one message. at: seconds since the start of the conversation (for the pause before it).
        Returns the record that is also logged: the 12D state, how it reads itself, and the words that came to it."""
        gap = None
        quiet = 0
        if at is not None and self.last_at is not None:
            gap = max(0.0, at - self.last_at)
            if self.event_clock:
                self.e.elapse(gap)
                quiet = 1 if gap > 0 else 0      # the pause, felt as one moment
            else:
                quiet = min(self.max_quiet, int(round(gap * 4)))
        self.quiet(quiet)
        lang = detect_lang(text, self.reply_lang) if self.lang == "auto" else self.lang
        if speaker != "self":
            self.reply_lang = lang
        msg = message_features(text, lang)
        came = []
        self.e.throat = bool(self.body["throat"]) and speaker == "self"
        evs = word_events(text, lang)
        marks = hesitation_marks(evs) if self.body["hesitation"] else [0.0] * len(evs)
        if self.body["hesitation"] and self.resonance.scramble is not None:   # control: marks shuffled in the message
            import random
            random.Random(len(evs) * 7919 + self.messages).shuffle(marks)
        for ev, mark in zip(evs, marks):
            w = ev["w"] if ev["content"] else None
            iw = [dict(w=w, **{"from": VOICE.get(speaker, 0)})] if w else ()
            sense = _sense(ev, speaker, msg, self.body["expressive"])
            hue = None
            if self.body["meaning"]:
                hue, tr, comp = self.meaning.word(ev["w"] if ev["content"] else None)
                if "seen" in sense:
                    sense["seen"][1] = min(1.0, sense["seen"][1] + tr)
                if comp:
                    self.e.company(comp)
            if self.e.G:
                self.e.u = self.resonance.word(ev["w"], mark)
            r = self.e.tick(sense, hue, None, incoming_words=iw)
            self.s12.tick(self.e, r, ev, speaker, OL.MAXC)
            if r.get("said"):
                came.append(r["said"])
        self.e.throat = False
        if self.e.G:
            self.e.u = (0.0, 0.0, 0.0, 0.0)
            self.resonance.u = [0.0, 0.0, 0.0, 0.0]
        self.s12.message(msg, gap, speaker)
        self.s12.end_message()
        self.last_came = came
        if at is not None:
            self.last_at = at
        self.messages += 1
        rec = dict(type="read", n=self.messages, speaker=speaker, lang=lang, at=at, quiet=quiet, text=text,
                   state=self.s12.state(), read=self.s12.read_state(), came=came,
                   words=self.e.top_words(), patterns=len(self.e.n), age=self.e.age, form=msg)
        if note:
            rec["note"] = note
        if self.log_path:
            self._write(rec)
        return rec

    def note(self, **rec):
        """Write anything else to the log (an LLM call, a setting) without touching the Olvasó."""
        if self.log_path:
            self._write(dict(type="note", **rec))


def _version():
    from . import __version__
    return __version__


def replay(log_path, tol=1e-6):
    """Run a log again from its start record and compare every state. Returns (n_checked, mismatches)."""
    with open(log_path, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    st = recs[0]
    assert st["type"] == "start", "a log starts with its start record"
    # logs written before the lexicon was recorded (Dec 2026) come from machines without NRC: the built-in words
    old = meaning.use((st.get("lexicon") or dict(name="builtin"))["name"])
    try:
        return _replay(st, recs[1:], tol)
    finally:
        meaning.use(old)


def _replay(st, recs, tol):
    rd = Reader(st["seed"], st["lang"], st["max_quiet_ticks"], body=st.get("body", dict(expressive=False, contagion=0.0)))
    if st.get("lexicon") and rd.lexicon != st["lexicon"]:
        raise ValueError(f"the log was written with lexicon {st['lexicon']}, this machine has {rd.lexicon}")
    if st.get("settings", {}).get("scramble") is not None:
        from .body import scrambled_lexicon
        rd.resonance.scramble = scrambled_lexicon(st["settings"]["scramble"])
    bad = []
    n = 0
    for rec in recs:
        if rec["type"] != "read":
            continue
        got = rd.read(rec["text"], rec["speaker"], rec["at"])
        n += 1
        for k in DIMS:
            if abs(got["state"][k] - rec["state"][k]) > tol:
                bad.append((rec["n"], k, rec["state"][k], got["state"][k]))
    return n, bad
