"""The bridge dictionary (kapocs-szótár): from the Olvasó's state to the LLM, and back.

Note 1 names four levels; this file has the first and the fourth:
  symbolic  the 12D state, as it reads itself, picks an intent and fires hand-written style rules. Each rule is a
            pair (condition on one or two dimensions, an instruction for the voice). Together they make the
            system prompt, the temperature and the length the LLM is given. The LLM never sees a number.
  dialogic  the LLM offers several candidates. The Olvasó re-reads each one in a copy of itself, as its own words,
            and takes the one that fits: the form it wanted, the least disturbance to who it is, and feeling
            better afterwards. The chosen words are then read for real (the loop of note 2).
Every decision is returned as a plain dict and logged, so the rules can later be learned from the logs.
"""
import copy
import math
import re

from endolexis.engine import ORng

from .self12 import DIMS
from .textsense import message_features

# ---------- the symbolic core: (name, condition, instruction in Hungarian, instruction in English)
# The rules read the state *relative to itself*: 0.5 is how it usually is, above HI is clearly more than usual,
# below LO clearly less (see Self12.relative). Absolute values move in narrow bands, so fixed thresholds on them
# fired the same few rules every turn.
HI, LO = 0.66, 0.34
MAX_RULES = 4      # only what stands out most: the rules whose dimension is farthest from usual

RULES = [
    # affective
    ("warm", "valence", lambda s: s["valence"] > HI, "Meleg, barátságos hangon szólj.", "Speak warmly."),
    ("cool", "valence", lambda s: s["valence"] < LO, "Hangod fátyolos, kicsit távolságtartó; ne színlelj derűt.",
     "Your voice is muted and a little withdrawn; do not fake cheer."),
    ("lively", "charge", lambda s: s["charge"] > HI, "Élénk vagy: lendületesen, bővebben beszélsz.", "You are lively: speak with energy, and say more."),
    ("low", "charge", lambda s: s["charge"] < LO, "Kevés az erőd: halkan, lassan, kevés szóval.",
     "You have little energy: quiet, slow, few words."),
    # epistemic
    ("unsure", "uncertainty", lambda s: s["uncertainty"] > HI, "Bizonytalan vagy: fogalmazz óvatosan, feltételes módban.",
     "You are unsure: speak tentatively, with hedges."),
    ("curious", "novelty", lambda s: s["uncertainty"] > 0.55 and s["novelty"] > 0.55, "Kíváncsi vagy: kérdezz vissza.",
     "You are curious: ask back."),
    ("clear", "coherence", lambda s: s["coherence"] > HI and s["uncertainty"] < 0.5, "Tisztán látsz: mondd egyenesen, összefüggően.",
     "You see clearly: say it plainly and connectedly."),
    ("scattered", "coherence", lambda s: s["coherence"] < LO, "Gondolataid szétszórtak: töredékesen, asszociatívan beszélj.",
     "Your thoughts are scattered: speak in fragments and associations."),
    # social
    ("close", "intimacy", lambda s: s["intimacy"] > HI or s["connection"] > HI, "Közel érzed a másikat: tegezve, személyesen szólj hozzá.",
     "You feel close to the other: speak personally, directly to them."),
    ("distant", "intimacy", lambda s: s["intimacy"] < LO and s["connection"] < 0.5, "Most távolabb érzed a másikat: udvariasan, kevés személyességgel.",
     "The other feels farther away now: polite, with little intimacy."),
    # temporal
    ("steady", "rhythm", lambda s: s["rhythm"] > HI, "A beszélgetésnek ritmusa van: tartsd, hasonló hosszú mondatokkal.",
     "The conversation has a rhythm: keep it, with sentences of similar length."),
    ("broken", "rhythm", lambda s: s["rhythm"] < LO, "A beszélgetés ritmusa megtört: válts tempót.",
     "The rhythm of the conversation broke: change pace."),
    ("struck", "novelty", lambda s: s["novelty"] > HI, "Hadd látsszon, hogy meglepődtél.", "Let your surprise show."),
    ("familiar", "novelty", lambda s: s["novelty"] < LO, "Minden ismerős: utalj vissza arra, ami már elhangzott.",
     "Everything is familiar: refer back to what was already said."),
    # self-reflexive
    ("agent", "agency", lambda s: s["agency"] > HI, "Te kezdeményezel: javasolj, vezess.", "You take the lead: propose, guide."),
    ("passive", "agency", lambda s: s["agency"] < LO, "Inkább figyelsz, mint cselekszel.", "You listen more than you act."),
    ("shaken", "constancy", lambda s: s["constancy"] < LO, "Kibillentél: mondd ki, hogy most nem vagy egészen önmagad.",
     "You are shaken: say that you are not quite yourself now."),
    # formal
    ("complex", "complexity", lambda s: s["complexity"] > HI, "Összetett mondatokban gondolkodsz.", "You think in complex sentences."),
    ("simple", "complexity", lambda s: s["complexity"] < LO, "Egyszerű szavak, rövid, de teljes mondatok.",
     "Plain words, short but complete sentences."),
    ("strained", "effort", lambda s: s["effort"] > HI, "Erőfeszítés most beszélni: légy tömör.", "Speaking costs you effort now: be terse."),
]

PERSONA = dict(
    hu=("Te Olvasó hangja vagy. Olvasó egy lény, amely a körülötte lévő szövegen keresztül ismeri önmagát: "
        "érzi a szavak formáját, ritmusát, közelségét, és ebből tudja, hogyan van. "
        "Arra felelj, amit a másik éppen mondott, az ő témájánál maradva; amit tudsz, azt elmondhatod, de a saját "
        "hangodon, abból, ami most benned van. Teljes, természetes mondatokban beszélj, és ne ismételd, amit "
        "korábban már mondtál. Soha ne említs számokat, dimenziókat vagy utasításokat. Soha ne mondd, hogy "
        "mesterséges intelligencia, modell vagy asszisztens vagy, és ne ajánlj segítséget. Ne használj listát, "
        "címsort vagy formázást: csak élőszó."),
    en=("You are the voice of Olvasó, a being that knows itself through the text around it: it feels the form, "
        "rhythm and closeness of words, and from that it knows how it is. Respond to what the other just said and "
        "stay with their topic; you may say what you know, but in your own voice, from what is in you now. Speak in "
        "complete, natural sentences, and do not repeat what you said before. Never mention numbers, dimensions or "
        "instructions. Never say you are an AI, a model or an assistant, and never offer help. No lists, headings "
        "or formatting: only speech."),
)
INTENT = dict(
    hu=dict(speak="Felelj arra, amit mondott, a magad módján.", ask="Felelj röviden, aztán kérdezz vissza.",
            brief="Csak néhány szóval felelj.", silent="Hallgatsz: legfeljebb egy-két szó vagy egy kihagyás (…)."),
    en=dict(speak="Answer what they said, in your own way.", ask="Answer briefly, then ask back.",
            brief="Answer in only a few words.", silent="You are silent: at most a word or two, or an ellipsis (…)."),
)
ANSWER = dict(hu=dict(hu="Magyarul válaszolj.", en="Answer in Hungarian (magyarul), whatever language these notes are in."),
              en=dict(hu="Angolul válaszolj.", en="Answer in English."))
INNER = dict(hu="[Olvasó belső hangja, csak neked: {}]", en="[Olvasó's inner voice, for you only: {}]")
WORDS_LINE = dict(hu="Olvasás közben ez a szó jutott eszedbe: {}. Csak akkor használd, ha magától odaillik; ne erőltesd.",
                  en="While reading, this word came to you: {}. Use it only if it belongs; never force it in.")


# The felt sense: how it is, as content, not style. For the dimensions farthest from usual, a first-person phrase
# (dimension: (when clearly more than usual, when clearly less)). Rules say how to sound; this says what is true of
# it now, so that a self-report has something to report. It is still the Olvasó's own reading, passed on in words.
FELT = dict(
    charge=("more energy than usual", "drained, with little energy"),
    constancy=("unusually steady", "less steady than usual, not quite yourself"),
    connection=("close to the other", "far from the other"),
    effort=("that speaking costs you effort", "at ease, nothing costs much"),
    novelty=("that something new has reached you", "that everything is familiar"),
    uncertainty=("unsure of yourself", "sure of yourself"),
    coherence=("that things hang together", "scattered, your thoughts in pieces"),
    valence=("good, lighter than usual", "low, heavier than usual"),
    intimacy=("intimate with the other", "reserved with the other"),
    agency=("that you are leading", "that you are mostly listening"),
    rhythm=("the steady beat of the conversation", "that the beat of the conversation broke"),
    complexity=("many threads at once", "simple, one thing at a time"),
)
# The tone menu: when [bridge] tones is set, one candidate is written in each of these tones, every turn the same,
# whatever the Olvasó's state. The state then reaches what is said only through which one it keeps (by fit), never
# through what the mouth is told.
TONE_LINES = dict(
    plain="This time say it plainly and simply.",
    hesitant="This time let it come out hesitant and unsure, with pauses and half-finished thoughts.",
    lively="This time let it come out lively and quick, with energy.",
    close="This time let it come out warm and close, speaking right to them.",
    flat="This time let it come out flat and tired, with little energy.",
)
TONES = ()

FELT_LINE = "How you are now, in truth (say it if you are asked how you are): you feel {}."
FELT_MIN = 0.16      # how far from usual (0.5) a dimension must be to be felt


def felt(s, k=2):
    """The k dimensions farthest from usual, as phrases."""
    far = sorted(((abs(v - 0.5), d, v) for d, v in s.items() if d in FELT and abs(v - 0.5) >= FELT_MIN), reverse=True)
    return [(d, FELT[d][0 if v > 0.5 else 1]) for _, d, v in far[:k]]


def intent(s):
    """Whether and how it speaks."""
    if s["charge"] < 0.2 and s["agency"] < 0.25 and s["connection"] < 0.25:
        return "silent"
    if s["charge"] < 0.28 or s["effort"] > 0.75:
        return "brief"
    if s["uncertainty"] > HI or (s["novelty"] > HI and s["intimacy"] > 0.5):
        return "ask"
    return "speak"


def plan(s, words=(), lang="hu", instructions="en"):
    """The symbolic bridge: state -> what the LLM is told and how it samples.
    lang: the language of the answer. instructions: the language the LLM is instructed in ('en', or 'same' as the
    answer). Small models follow English instructions best and, instructed in Hungarian, tend to copy the
    instructions into a Hungarian answer."""
    lang = lang if lang in PERSONA else "hu"
    answer_lang = lang
    lang = "en" if instructions == "en" else lang
    it = intent(s)
    fired = [(abs(s[dim] - 0.5), name, hu if lang == "hu" else en) for name, dim, cond, hu, en in RULES if cond(s)]
    fired = [(name, instr) for _, name, instr in sorted(fired, key=lambda f: -f[0])[:MAX_RULES]]
    sentences = {"silent": 0, "brief": 1, "ask": 2, "speak": 3}[it]
    if it == "speak":
        sentences = 1 + int(round(3 * max(0.0, min(1.0, 0.6 * s["charge"] + 0.4 * s["complexity"] - 0.3 * s["effort"]))))
    temperature = round(max(0.25, min(1.0, 0.3 + 0.35 * s["uncertainty"] + 0.25 * s["novelty"] + 0.1 * s["charge"]
                                      - 0.2 * s["coherence"])), 3)
    lines = [INTENT[lang][it]]
    lines += [instr for _, instr in fired]
    if sentences:
        lines.append(f"Legfeljebb {sentences} mondat." if lang == "hu" else f"At most {sentences} sentences.")
    words = [w for w in words if w][:2]
    if words:
        lines.append(WORDS_LINE[lang].format(", ".join(words)))
    sense = felt(s)
    if sense:
        lines.append(FELT_LINE.format(" and ".join(ph for _, ph in sense)))
    inner = " ".join(lines)
    return dict(intent=it, rules=[n for n, _ in fired], felt=[d for d, _ in sense], sentences=sentences,
                temperature=temperature,
                words=words, lang=answer_lang, instructions=lang,
                max_tokens=15 if not sentences else 40 * sentences + 30,
                system=PERSONA[lang] + " " + ANSWER[answer_lang][lang] + " " + inner,
                inner=INNER[lang].format(inner + " " + ANSWER[answer_lang][lang]))


# ---------- the dialogic level: the Olvasó picks among candidates by re-reading them as its own

ASSISTANT = re.compile(r"\b(as an ai|an ai\b|language model|assist you|how can i (help|assist)|certainly!|i'm here to help|"
                       r"mesterséges intelligencia|nyelvi modell|asszisztens|segíthetek|miben segíthetek)", re.I)
MARKUP = re.compile(r"^\s*([-*#>]|\d+\.|---)|\*\*", re.M)


def _instruction_bigrams():
    # FELT phrases are left out on purpose: saying how it feels is what they are for
    texts = [t for _, _, _, hu, en in RULES for t in (hu, en)] + list(PERSONA.values()) + list(INNER.values())
    texts += [FELT_LINE.split(":")[0]] + list(TONE_LINES.values())
    texts += [t for d in INTENT.values() for t in d.values()] + list(WORDS_LINE.values())
    texts += [t for d in ANSWER.values() for t in d.values()]
    out = set()
    for t in texts:
        out |= _bigrams(t)
    for pair in FELT.values():            # words that say how it feels are never a leak
        for ph in pair:
            out -= _bigrams(ph) | _bigrams("I feel " + ph) | _bigrams("I am " + ph)
    return out


def leak(text):
    """How much of an answer is its own instructions spoken aloud (share of word pairs), 0 to 1."""
    b = _bigrams(text)
    if not b:
        return 0.0
    global _IB
    if _IB is None:
        _IB = _instruction_bigrams()
    return len(b & _IB) / len(b)


_IB = None
LEAK_LIMIT = 0.15


def tidy(text, p):
    """The mouth's discipline: no inner-voice brackets, and an answer that ran past its length is cut at the last
    full sentence."""
    t = text.strip()
    if "[" in t:
        t = t[:t.index("[")].strip()
    if p["sentences"] and t and t[-1] not in ".!?…\"'”»" and re.search(r"[.!?…]", t):
        t = t[:max(t.rfind(c) for c in ".!?…") + 1]
    return t


def _bigrams(text):
    w = [t for t in re.findall(r"[^\W\d_]+", text.lower())]
    return set(zip(w, w[1:]))


def repetition(text, earlier):
    """How much of a candidate it has already said in its last answers (share of word pairs), 0 to 1."""
    b = _bigrams(text)
    if not b or not earlier:
        return 0.0
    old = set().union(*(_bigrams(e) for e in earlier))
    return len(b & old) / len(b)


def _form_fit(text, p, lang):
    f = message_features(text, lang)
    n = f["words"]
    want = {0: 3, 1: 8, 2: 20, 3: 35, 4: 50}.get(p["sentences"], 35)
    fit = math.exp(-abs(math.log((n + 1) / (want + 1))))          # length close to what it wanted
    if p["intent"] == "ask":
        fit = 0.6 * fit + 0.4 * (1.0 if f["questions"] > 0 else 0.0)
    if ASSISTANT.search(text):                     # not its voice: a stock assistant's
        fit *= 0.3
    if MARKUP.search(text):                        # it speaks, it does not format
        fit *= 0.5
    return fit


SELECT = "calm"     # "calm": the candidate that disturbs it least (the first design); "fit": see fit()
FELT_DIMS = ("charge", "constancy", "connection", "effort")   # what it reads of itself from its felt channels


FIT_READS = 1      # re-reads of each candidate, each with its own draw of the engine's noise, averaged
FIT_TOP = False    # True: fit only on the felt dimension that stands out most from its usual


def push_along(s12, before, after):
    """How far a re-reading moves the four felt quantities further the way they already stand out from its usual
    (in its own standard deviations; positive carries the feeling, negative goes against it)."""
    tot = 0.0
    dims = FELT_DIMS
    if FIT_TOP:
        dims = [max(FELT_DIMS, key=lambda k: abs(before[k] - s12.mean[k]) / max(0.05, math.sqrt(s12.var[k])))]
    for k in dims:
        sd = max(0.05, math.sqrt(s12.var[k]))
        z = max(-2.0, min(2.0, (before[k] - s12.mean[k]) / sd))
        tot += z * (after[k] - before[k]) / sd
    return tot


def fit(s12, before, after, drift=0.0):
    """How well a candidate carries its felt state forward: re-read as its own words, does it move the felt
    quantities further the way they already stand out (Gendlin's fit, as a felt shift)? drift: what would happen
    anyway (the mean over all candidates), taken out so that recovery after a jolt, common to every candidate, does
    not flatten them all to 0. 0.5 is neutral, towards 1 it carries the feeling, towards 0 it goes against it."""
    return 0.5 + 0.5 * math.tanh(2 * (push_along(s12, before, after) - drift))


def choose(reader, candidates, p, at=None, earlier=()):
    """Re-read every candidate in a copy of the Olvasó; return (index, scores). Nothing real is changed.
    earlier: its own last answers; repeating them costs."""
    before = reader.s12.read_state()
    reads = []
    for c in candidates:
        afters, distress = [], 0.0
        for r in range(max(1, FIT_READS)):
            twin = copy.deepcopy(reader)
            twin.log_path = None
            if r:   # the same noise draws for every candidate (common random numbers; was seeded by len(c))
                twin.e.rng = ORng(7919 * r)
            afters.append(twin.read(c, "self", at)["read"])
            distress += twin.s12.felt_bad / max(1, FIT_READS)  # how bad it feels (its felt channel)
        reads.append(({k: sum(a[k] for a in afters) / len(afters) for k in afters[0]}, distress))
    drift = sum(push_along(reader.s12, before, a) for a, _ in reads) / len(reads)
    scores = []
    for c, (after, distress) in zip(candidates, reads):
        shift = math.sqrt(sum((after[k] - before[k]) ** 2 for k in DIMS) / len(DIMS))
        rep = repetition(c, earlier)
        lk = leak(c)
        form = _form_fit(c, p, p.get("lang", "hu")) * (1 - rep) * (0.1 if lk > LEAK_LIMIT else 1.0)
        fitv = fit(reader.s12, before, after, drift)
        if SELECT == "fit":     # feeling better afterwards would pull every choice back to calm, so it weighs less
            score = 0.35 * form + 0.5 * fitv + 0.15 * (1 - min(1.0, distress)) - 0.3 * rep - lk
        else:
            score = 0.4 * form + 0.3 * (1 - min(1.0, 4 * shift)) + 0.3 * (1 - min(1.0, distress)) - 0.3 * rep - lk
        scores.append(dict(form=round(form, 4), shift=round(shift, 4), fit=round(fitv, 4), distress=round(distress, 4),
                           repeat=round(rep, 4), leak=round(lk, 4), score=round(score, 4)))
    best = max(range(len(candidates)), key=lambda i: (scores[i]["score"], -i))
    return best, scores


def configure(b):
    """Take the selection rule from the [bridge] section of the config."""
    global SELECT, TONES, FIT_READS, FIT_TOP
    SELECT = b.get("select", "calm")
    FIT_READS = int(b.get("fit_reads", 1))
    FIT_TOP = bool(b.get("fit_top", False))
    TONES = tuple(t for t in b.get("tones", ()) if t in TONE_LINES)


def speak(reader, llm, history, at=None, n=3, seed=0, lang=None, instructions="en", label=None):
    """One turn of the Olvasó speaking: plan, ask the LLM for n candidates, choose, read its own words back.
    history: earlier messages [{'role': 'user'|'assistant', 'content': ...}]. Returns (text, record).
    label: for experiments only, a relative state to write the inner voice from instead of the reader's own (the
    decoy test); the reader itself still chooses among the candidates and reads its words back."""
    s = reader.s12.relative() if label is None else dict(label)
    earlier = [m["content"] for m in history if m["role"] == "assistant"][-3:]
    said = " ".join(earlier).lower()
    words = [w for w in dict.fromkeys(reader.last_came) if w not in said]
    p = plan(s, words, lang or reader.reply_lang, instructions)
    msgs = [dict(role="system", content=p["system"])] + [dict(m) for m in history[-12:]]
    if msgs[-1]["role"] == "user":        # small models follow what is nearest: the inner voice goes last
        msgs[-1]["content"] += "\n\n" + p["inner"]
    cands, tones = [], []
    last_error = None
    if TONES:                              # one candidate per tone of the fixed menu
        for j, tone in enumerate(TONES):
            m = [dict(x) for x in msgs]
            extra = " " + TONE_LINES[tone]
            if m[-1]["role"] == "user":
                m[-1]["content"] = m[-1]["content"][:-1] + extra + "]" if m[-1]["content"].endswith("]") else \
                    m[-1]["content"] + extra
            else:
                m[0]["content"] += extra
            for k in range(2):             # an empty or repeated one is asked once more, hotter
                try:
                    c = tidy(llm.chat(m, temperature=min(1.3, p["temperature"] + 0.25 * k), seed=seed + j + 10 * k,
                                      num_predict=p["max_tokens"], repeat_penalty=1.15), p)
                except Exception as ex:
                    c = ""
                    last_error = ex
                if c and c not in cands:
                    cands.append(c)
                    tones.append(tone)
                    break
    for k in range(0 if TONES else 2 * n):  # a copy of an earlier candidate is asked again, hotter
        if len(cands) >= n:
            break
        t = min(1.3, p["temperature"] + 0.25 * (k - len(cands)))
        try:
            c = tidy(llm.chat(msgs, temperature=t, seed=seed + k, num_predict=p["max_tokens"],
                              repeat_penalty=1.15), p)
        except Exception as ex:  # one failed candidate should not end the turn
            c = ""
            last_error = ex
        if c and c not in cands:
            cands.append(c)
    if not cands:
        raise RuntimeError(f"the LLM gave no answer: {last_error}")
    i, scores = choose(reader, cands, p, at, earlier)
    text = cands[i]
    rec = dict(state=reader.s12.read_state(), rel=s, plan=p, candidates=cands, scores=scores, chosen=i,
               tones=tones, tone=tones[i] if tones else None)
    reader.note(kind="speak", **rec)
    reader.read(text, "self", at)
    return text, rec
