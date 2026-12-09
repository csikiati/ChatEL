"""Phase II mouths: what offers the next few words. A mouth never sees the Olvasó's state.

Each mouth answers `propose(dialogue, prefix, k, words, step)` with up to k short continuations of `prefix`, the
reply so far, given the dialogue (a list of (speaker, text), speaker "you" or "self"). `caps` says what it can do.

  Recorded   offline (level L0): the next chunk of words of each of a set of texts written before (e.g. the replies
             Laguna wrote at a decoy point). No network; used for the bench and tests.
  OllamaRaw  a local model through Ollama's /api/generate with raw=true: a plain continuation of the transcript, no
             chat template, no persona about feelings (level L2: prefix continuation, no logits).
"""
import json
import random
import re
import urllib.error
import urllib.request

from .llm import LLMError

PERSONA = ("A conversation between a person and Olvasó. Olvasó is not an assistant and never offers help; "
           "it speaks briefly, in its own voice.")
NAMES = {"you": "User", "self": "Olvasó"}


def transcript(dialogue, prefix=""):
    lines = [PERSONA, ""]
    for who, text in dialogue:
        lines.append(text if who == "narrator" else f"{NAMES.get(who, who)}: {text}")   # narrator: a bare line (M3 relay)
    lines.append(f"Olvasó:{(' ' + prefix.strip()) if prefix.strip() else ''}")
    return "\n".join(lines)


class Recorded:
    caps = dict(prefix=False, logprobs=False, level="L0")

    def __init__(self, texts, seed=0):
        self.texts = [t for t in texts if t and t.strip()]
        self.seed = seed

    def propose(self, dialogue, prefix, k, words=8, step=0):
        """k chunks of `words` words, from any place in any of the texts (so it never runs out before the Olvasó
        stops); chunks it has said already are not offered again."""
        chunks = []
        for t in self.texts:
            w = t.split()
            for i in range(0, max(1, len(w) - words + 1), max(1, words // 2)):
                c = " ".join(w[i:i + words])
                if c and c not in chunks and c not in prefix:
                    chunks.append(c)
        rnd = random.Random(self.seed * 1000 + step)
        rnd.shuffle(chunks)
        return chunks[:k]


class OllamaRaw:
    caps = dict(prefix=True, logprobs=False, level="L2")

    def __init__(self, base_url="http://localhost:11434", model="qwen2.5:3b", temperature=0.9, timeout_s=120, **_):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.timeout = model, temperature, timeout_s

    def _generate(self, prompt, seed, num_predict):
        body = dict(model=self.model, prompt=prompt, raw=True, stream=False,
                    options=dict(temperature=self.temperature, seed=seed, num_predict=num_predict,
                                 stop=["\nUser:", "\nOlvasó:", "\n\n"]))
        req = urllib.request.Request(self.base_url + "/api/generate", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8")).get("response", "")
        except urllib.error.URLError as ex:
            raise LLMError(f"cannot reach Ollama at {self.base_url}: {ex}") from ex

    def propose(self, dialogue, prefix, k, words=8, step=0):
        """Up to k clean continuations: stock-assistant phrasing and markup are not offered (mouth hygiene, as in
        Phase I); at most 2k generations are tried."""
        prompt = transcript(dialogue, prefix)
        out = []
        for j in range(2 * k):
            if len(out) >= k:
                break
            text = self._generate(prompt, seed=1000 * step + j, num_predict=int(words * 2.5))
            c = cut(text, words)
            if c and c not in out and clean(c):
                out.append(c)
        return out


TURN = re.compile(r"\b(User|Olvasó|Olvaso)\s*:", re.I)


def _grams(text, n=3):
    w = re.findall(r"[\w']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


PERSONA_GRAMS = _grams(PERSONA)


def clean(text):
    """Not a stock assistant's phrase, not markup, not the persona line said back."""
    from .bridge import ASSISTANT, MARKUP
    return not ASSISTANT.search(text) and not MARKUP.search(text) and not (_grams(text) & PERSONA_GRAMS)


def cut(text, words):
    """The first `words` words of a continuation, ended early at a sentence end if there is one, and never running
    on into the next speaker's turn (the model sometimes writes the user's next line itself)."""
    text = text.split("\n")[0]
    m = TURN.search(text)
    if m:
        text = text[:m.start()]
    text = text.strip()
    w = text.split()
    if not w:
        return ""
    w = w[:words]
    c = " ".join(w)
    m = re.search(r"^(.{12,}?[.!?…])(\s|$)", c)
    return m.group(1) if m else c
