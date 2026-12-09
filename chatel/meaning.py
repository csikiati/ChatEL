"""The meaning sense: what a word means acts on the Olvasó, not only how it looks and sounds.

The architecture review (reports/findings-20261208-architecture.md, point 2) found the loop open: the bridge sends
content, the Olvasó senses only form, so "I feel shaken" and "I feel steady" hardly differ to it. Here the meaning of
a word enters through channels the engine already has, so its own dynamics do the rest:

  colour     an emotional word shows the colour of its emotion, as a visitor's colour would (endolexis `user_colour`).
             A new colour is novelty: it lifts charge, and a strong change unsettles it.
  trembling  words of fear, shock and unsteadiness make what it sees tremble for a few ticks (the seen body, channel
             13). Through stage 9 contagion, seeing that unsettles it, whoever said it.
  company    words of trust, calm and closeness are felt as someone reaching toward it (endolexis `company`), and it
             steadies.

Word emotions come from the NRC Emotion Lexicon (Mohammad and Turney 2013; research use only, not bundled). Install
it with `pip install NRCLex` (only its data file is read), or put the JSON at resources/emolex.json. A short list of
words about steadiness itself is built in, since the lexicon has few of them.
"""
import json
import os

EMOTIONS = ("anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust")
# endolexis OL.HUES = [8, 48, 140, 190, 228, 290]: red, amber, green, cyan, blue, violet
HUE = dict(anger=0, anticipation=1, joy=1, trust=2, surprise=3, fear=3, sadness=4, disgust=5)
SHAKY = {"fear", "surprise"}
STEADY = {"trust"}

OWN = {
    "shaken": ("fear",), "shaky": ("fear",), "unsteady": ("fear",), "trembling": ("fear",), "tremble": ("fear",),
    "shaking": ("fear",), "falling": ("fear",), "apart": ("fear",), "unsettled": ("fear",), "uneasy": ("fear",),
    "lost": ("fear", "sadness"), "overwhelmed": ("fear",), "scattered": ("surprise",), "dizzy": ("fear",),
    "steady": ("trust",), "calm": ("trust",), "grounded": ("trust",), "settled": ("trust",), "safe": ("trust",),
    "still": ("trust",), "held": ("trust",), "together": ("trust",), "here": ("trust",), "with": (),
}

_LEX = None


def _load():
    global _LEX
    if _LEX is not None:
        return _LEX
    lex = {}
    path = os.path.join("resources", "emolex.json")
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                lex = json.load(f)
        else:
            import importlib.resources as ir
            lex = json.loads(ir.files("nrclex.data").joinpath("nrc_en.json").read_text(encoding="utf-8"))
    except Exception:
        lex = {}
    _LEX = {w: tuple(e for e in es if e in EMOTIONS) for w, es in lex.items()}
    for w, es in OWN.items():
        _LEX[w] = tuple(dict.fromkeys(_LEX.get(w, ()) + es))
    return _LEX


def available():
    """True when the full lexicon is there (not only the built-in steadiness words)."""
    return len(_load()) > len(OWN)


def emotions(word):
    return _load().get(word.lower(), ()) if word else ()


class Meaning:
    """Per reader: turns a word's emotions into a colour, a trembling that fades, and company."""

    def __init__(self, trembling=0.5, fade=0.8, company_ticks=4):
        self.trembling, self.fade, self.company_ticks = trembling, fade, company_ticks
        self.t = 0.0

    def word(self, w):
        """Returns (hue index or None, trembling to add to the seen body, company ticks)."""
        es = emotions(w)
        self.t *= self.fade
        hue = None
        comp = 0
        if es:
            hue = HUE[es[0]]
            if SHAKY & set(es):
                self.t = min(1.0, self.t + self.trembling)
            if STEADY & set(es) and not SHAKY & set(es):
                comp = self.company_ticks
        return hue, self.t, comp
