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
words about steadiness itself is built in, since the lexicon has few of them. If the lexicon is missing, that is an
error; the built-in list alone is used only when asked for (use("builtin")).
"""
import hashlib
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

HELP = ("the NRC Emotion Lexicon is not installed, and what words mean acts on this Olvasó through it. Either put it at "
        "resources/emolex.json (or `pip install NRCLex`; free for non-commercial research only), or choose the short "
        'built-in word list on purpose: lexicon = "builtin" in [olvaso] (or CHATEL_LEXICON=builtin). The two give '
        "different results; the live runs of Dec 2026 used the built-in list.")


class LexiconMissing(RuntimeError):
    """Raised instead of falling back silently (which is how the Dec 2026 live runs came to run without NRC)."""


_MODE = os.environ.get("CHATEL_LEXICON", "nrc")     # "nrc" or "builtin"
_RAW, _LEX, _TAGS, _INFO = {}, {}, {}, {}           # each kept per mode


def use(name):
    """Choose the lexicon: "nrc" (the full one; an error if it is not there) or "builtin" (only the words in OWN).
    Returns the one used before."""
    global _MODE
    if name not in ("nrc", "builtin"):
        raise ValueError(f"unknown lexicon {name!r}: nrc or builtin")
    old, _MODE = _MODE, name
    return old


def _read_nrc():
    path = os.path.join("resources", "emolex.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    try:
        import importlib.resources as ir
        return json.loads(ir.files("nrclex.data").joinpath("nrc_en.json").read_text(encoding="utf-8"))
    except (ImportError, OSError):
        raise LexiconMissing(HELP) from None


def _raw():
    if _MODE not in _RAW:
        _RAW[_MODE] = _read_nrc() if _MODE == "nrc" else {}
    return _RAW[_MODE]


def info():
    """Which lexicon is in use, for logs and reports: its name, its size and a fingerprint of its content."""
    raw = _raw()
    if _INFO.get(_MODE, (None,))[0] is raw:
        return dict(_INFO[_MODE][1])
    body = json.dumps([raw, OWN], sort_keys=True, ensure_ascii=False)
    _INFO[_MODE] = (raw, dict(name=_MODE, words=len(set(raw) | set(OWN)),
                              sha=hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]))
    return dict(_INFO[_MODE][1])


def _load():
    if _MODE not in _LEX:
        lex = {w: tuple(e for e in es if e in EMOTIONS) for w, es in _raw().items()}
        for w, es in OWN.items():
            lex[w] = tuple(dict.fromkeys(lex.get(w, ()) + es))
        _LEX[_MODE] = lex
    return _LEX[_MODE]


def tags(word):
    """All of the lexicon's tags for a word (emotions plus positive/negative); the built-in steadiness words replace
    the lexicon's tags for those words."""
    if _MODE not in _TAGS:
        t = {w: frozenset(es) for w, es in _raw().items()}
        for w, es in OWN.items():
            t[w] = frozenset(es + (("negative",) if set(es) & {"fear", "sadness"} else ("positive",) if es else ()))
        _TAGS[_MODE] = t
    return _TAGS[_MODE].get(word.lower(), frozenset()) if word else frozenset()


def words():
    """Every word the lexicon in use has tags for."""
    tags("a")
    return sorted(_TAGS[_MODE])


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
