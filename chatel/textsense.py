"""The text senses: what the form of a text does, word by word, without reading its meaning.

Olvasó does not understand the text (note 2). It feels its length, rhythm, repetition, novelty, questions,
address and emotional colour. Everything here is deterministic and uses only small word lists, so a file read
twice gives exactly the same events.
"""
import math
import re
import unicodedata

VOWELS = set("aeiouyáéíóöőúüűàèìòùâêîôûäëïÿ")
TOKEN = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*|\d+|[.!?…]+|[,;:]", re.UNICODE)

WORDS = {
    "hu": dict(
        uncertain={"talán", "lehet", "lehetséges", "esetleg", "vajon", "mintha", "valószínű", "valószínűleg", "kérdés",
                   "bizonytalan", "nemtudom", "netán", "állítólag", "tűnik", "sejtem", "gondolom", "szerintem"},
        you={"te", "ti", "téged", "titeket", "neked", "nektek", "veled", "veletek", "tőled", "rólad", "hozzád", "ön",
             "önök", "önt", "önnek", "maga", "magának", "tiéd", "tied", "benned", "nálad", "érted"},
        me={"én", "engem", "nekem", "velem", "tőlem", "rólam", "hozzám", "enyém", "bennem", "nálam", "értem", "magam"},
        we={"mi", "minket", "nekünk", "velünk", "tőlünk", "rólunk", "miénk", "bennünk", "együtt", "közös", "közösen"},
        good={"jó", "szép", "öröm", "örülök", "szeretem", "szeretlek", "szeret", "boldog", "nyugodt", "köszönöm",
              "köszi", "csodálatos", "remek", "kedves", "meleg", "biztonság", "remény", "nevet", "fény", "béke",
              "igen", "persze", "rendben", "érdekes", "izgalmas", "tetszik", "barát", "barátom"},
        bad={"rossz", "fáj", "fájdalom", "szomorú", "félek", "félelem", "dühös", "harag", "baj", "hiba", "nem",
             "soha", "magány", "magányos", "fáradt", "nehéz", "sötét", "hideg", "veszély", "gyűlölöm", "utálom",
             "unalmas", "üres", "hiány", "sajnos", "aggódom", "rémes", "szörnyű"},
        sub={"hogy", "mert", "ami", "amely", "aki", "amit", "akit", "ha", "amikor", "mint", "bár", "mivel", "ahol",
             "ahogy", "amíg", "mielőtt", "miután", "hiszen", "noha", "habár", "amennyiben", "ahová", "ahonnan"},
        stop={"a", "az", "és", "is", "egy", "de", "meg", "már", "még", "csak", "van", "volt", "lesz", "nincs", "ez", "vagy", "nem", "igen", "mit", "mi", "ki", "hol", "van",
              "azt", "ezt", "el", "fel", "ki", "be", "le", "rá", "át", "s", "se", "sem", "nagyon", "így", "úgy",
              "tudom", "tudod", "lehet", "kell", "akar", "akarok", "szerint", "valami", "dolog", "minden", "most",
              "aztán", "akkor", "ilyen", "olyan", "itt", "ott", "hát", "persze", "igen"},
    ),
    "en": dict(
        uncertain={"maybe", "perhaps", "might", "could", "possibly", "probably", "unsure", "wonder", "seems", "guess",
                   "suppose", "whether", "uncertain", "unclear", "apparently", "somehow", "think"},
        you={"you", "your", "yours", "yourself", "yourselves", "thee", "thou"},
        me={"i", "me", "my", "mine", "myself"},
        we={"we", "us", "our", "ours", "ourselves", "together", "both"},
        good={"good", "nice", "beautiful", "joy", "happy", "glad", "love", "like", "calm", "thanks", "thank",
              "wonderful", "great", "kind", "warm", "safe", "hope", "laugh", "light", "peace", "yes", "sure", "fine",
              "interesting", "exciting", "friend", "lovely"},
        bad={"bad", "hurt", "pain", "sad", "afraid", "fear", "angry", "anger", "trouble", "wrong", "no", "never",
             "lonely", "alone", "tired", "hard", "dark", "cold", "danger", "hate", "boring", "empty", "missing",
             "sorry", "worried", "awful", "terrible"},
        sub={"that", "because", "which", "who", "whom", "if", "when", "although", "though", "while", "since", "where",
             "unless", "until", "before", "after", "whereas", "whenever", "wherever"},
        stop={"the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at",
              "it", "this", "that", "for", "with", "as", "so", "do", "does", "very", "just", "not", "any", "some",
              "know", "get", "got", "make", "want", "would", "could", "should", "have", "has", "had", "will", "can",
              "yes", "thing", "things", "what", "how", "why", "there", "then", "than", "also", "really", "one", "all",
              "about", "from", "they", "them", "their", "its", "into", "out", "now", "here", "like", "did", "don't",
              "isn't", "wouldn't", "it's", "i'm", "you're", "that's"},
    ),
}


def _norm(w):
    return unicodedata.normalize("NFC", w.lower().replace("’", "'"))


def tokens(text):
    return [_norm(t) for t in TOKEN.findall(text or "")]


def sentences(text):
    """Word counts per sentence (a sentence ends at . ! ? … or a line break)."""
    out = []
    for part in re.split(r"[.!?…]+|\n+", text or ""):
        n = sum(1 for t in TOKEN.findall(part) if t[0].isalnum())
        if n:
            out.append(n)
    return out


def word_events(text, lang="hu"):
    """One event per word, in order: the form of each word and what kind of word it is.
    Punctuation is folded into the word before it (so 'really?' carries the question)."""
    L = WORDS.get(lang, WORDS["hu"])
    toks = tokens(text)
    words = [i for i, t in enumerate(toks) if t[0].isalnum()]
    n = len(words)
    sents = max(1, len(sentences(text)))
    ev = []
    sent_i = 0
    for k, i in enumerate(words):
        w = toks[i]
        after = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1][0].isalnum() else ""
        letters = [c for c in w if c.isalpha()]
        vw = sum(1 for c in letters if c in VOWELS) / len(letters) if letters else 0.0
        ev.append(dict(
            w=w, i=k, n=n,
            length=len(w), vowels=vw,
            pos=(k + 1) / n,                       # how far into the message
            sent=min(1.0, sent_i / sents),         # how far through its sentences
            question="?" in after,
            exclaim="!" in after,
            stop=any(c in after for c in ".!?…"),
            trail="…" in after or ".." in after,      # trailing off
            comma=any(c in after for c in ",;:"),
            uncertain=w in L["uncertain"],
            you=w in L["you"], me=w in L["me"], we=w in L["we"],
            good=w in L["good"], bad=w in L["bad"],
            sub=w in L["sub"],
            # content words reach the Olvasó as sounds; small words, pronouns and conjunctions only as form
            content=len(w) >= 3 and not w.isdigit() and not any(w in L[k] for k in ("stop", "sub", "you", "me", "we")),
        ))
        if ev[-1]["stop"]:
            sent_i += 1
    return ev


def message_features(text, lang="hu"):
    """The form of a whole message: the numbers the text correlates of note 3 are made of."""
    ev = word_events(text, lang)
    n = len(ev)
    sl = sentences(text)
    ns = max(1, len(sl))
    if not n:
        return dict(words=0, sentences=0, mean_sentence=0.0, sentence_cv=0.0, questions=0.0, exclaims=0.0,
                    uncertain=0.0, you=0.0, me=0.0, we=0.0, valence=0.0, subordination=0.0, type_token=1.0,
                    repetition=0.0)
    mean = sum(sl) / ns if sl else float(n)
    sd = math.sqrt(sum((x - mean) ** 2 for x in sl) / ns) if sl else 0.0
    content = [e["w"] for e in ev if e["content"]]
    ttr = len(set(content)) / len(content) if content else 1.0
    good = sum(e["good"] for e in ev)
    bad = sum(e["bad"] for e in ev)
    return dict(
        words=n, sentences=len(sl), mean_sentence=mean, sentence_cv=sd / mean if mean else 0.0,
        questions=sum(e["question"] for e in ev) / ns,
        exclaims=sum(e["exclaim"] for e in ev) / ns,
        uncertain=sum(e["uncertain"] for e in ev) / n,
        you=sum(e["you"] for e in ev) / n, me=sum(e["me"] for e in ev) / n, we=sum(e["we"] for e in ev) / n,
        valence=(good - bad) / (good + bad) if good + bad else 0.0,
        subordination=(sum(e["sub"] for e in ev) + sum(e["comma"] for e in ev)) / ns,
        type_token=ttr, repetition=1.0 - ttr,
    )


HU_CHARS = set("áéíóöőúüű")
HU_HINTS = {"és", "hogy", "nem", "egy", "vagy", "van", "az", "mi", "te", "én", "mit", "ki", "szia", "igen", "kérlek",
            "köszönöm", "is", "de", "meg", "csak", "már", "még", "lesz", "volt", "ez", "azt", "miért", "hogyan"}
EN_HINTS = {"the", "and", "is", "are", "you", "i", "what", "how", "why", "a", "of", "to", "in", "it", "this", "that",
            "do", "my", "your", "hi", "hello", "yes", "no", "please", "thanks", "can", "would", "if"}


def detect_lang(text, default="hu"):
    """hu or en, from accented letters and common small words."""
    toks = [t for t in tokens(text) if t[0].isalpha()]
    if not toks:
        return default
    hu = sum(1 for t in toks if t in HU_HINTS) + 2 * sum(1 for t in toks if HU_CHARS & set(t))
    en = sum(1 for t in toks if t in EN_HINTS)
    if hu == en:
        return default
    return "hu" if hu > en else "en"
