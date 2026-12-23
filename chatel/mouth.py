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
# A fixed menu of ways of speaking, the same at every burst and in every state (nothing about the Olvasó's state is in
# it). One offer comes from each; the Olvasó keeps what does it good. (M3, second run.)
VOICES = [("plain", "plainly"), ("hesitant", "haltingly, unsure of itself, with pauses"),
          ("warm", "warmly, close to the person"), ("terse", "in few, flat words"),
          ("lively", "quickly, with lively energy")]


def transcript(dialogue, prefix="", voice=None):
    head = PERSONA + (f" Here it speaks {voice}." if voice else "")
    lines = [head] + [text for who, text in dialogue if who == "header"] + [""]   # header: under the persona (M3 relay)
    for who, text in dialogue:
        if who == "header":
            continue
        lines.append(text if who == "narrator" else f"{NAMES.get(who, who)}: {text}")   # narrator: a bare line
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

    def __init__(self, base_url="http://localhost:11434", model="qwen2.5:3b", temperature=0.9, timeout_s=120,
                 voices=None, **_):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.timeout = model, temperature, timeout_s
        self.voices = voices            # None: one prompt for all offers; a list of (name, how): one offer per voice
        self.last_voices = []
        self.seed_offset = 0            # another offset, another mouth: replicate replies from the same moment (M3)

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
        if self.voices:
            return self._voiced(dialogue, prefix, words, step)
        prompt = transcript(dialogue, prefix)
        out = []
        for j in range(2 * k):
            if len(out) >= k:
                break
            text = self._generate(prompt, seed=self.seed_offset + 1000 * step + j, num_predict=int(words * 2.5))
            c = cut(text, words)
            if c and c not in out and clean(c) and fresh(c, prefix):
                out.append(c)
        return out


    def next_words(self, dialogue, prefix, words=8, step=0, said=(), tries=3):
        """For the chat (speaker.Flow): the next few words in one voice, and whether the speaker's line ends there.
        A try that is not clean, or that says again what is in this reply or in `said` (its last replies), is asked for
        again with another seed. ("", True): the model has nothing to add."""
        prompt = transcript(dialogue, prefix)
        for j in range(tries):
            c, ended = take(self._generate(prompt, self.seed_offset + 1000 * step + j, int(words * 2)), words,
                            colon=prefix.rstrip().endswith(":"))
            if not c:
                if ended and prefix:
                    return "", True
                continue
            if clean(c) and fresh(c, prefix) and all(fresh(c, s) for s in said):
                return c, ended
        return "", False

    def _voiced(self, dialogue, prefix, words, step):
        """One clean offer per voice (two tries each); the voice of each offer is kept in last_voices."""
        out, names = [], []
        for v, (name, how) in enumerate(self.voices):
            prompt = transcript(dialogue, prefix, how)
            for t in range(2):
                text = self._generate(prompt, seed=self.seed_offset + 1000 * step + 10 * v + t, num_predict=int(words * 2.5))
                c = cut(text, words)
                if c and c not in out and clean(c, how) and fresh(c, prefix):
                    out.append(c)
                    names.append(name)
                    break
        self.last_voices = names
        return out


CONTINUE = ("You continue a written conversation. Reply with only the next few words that Olvasó says, carrying on "
            "its last line exactly where it stops (do not repeat what is already there). No quotes, no name, no "
            "explanation, no new line.")


class ChatMouth(OllamaRaw):
    """A chat-API model (e.g. Laguna on NVIDIA) asked to continue the transcript (level L1: no raw mode, so the
    continuation is asked for in words). Same offers, voices and hygiene as OllamaRaw; the state never reaches it."""
    caps = dict(prefix=True, logprobs=False, level="L1")

    def __init__(self, llm, temperature=1.0, voices=None):
        super().__init__(temperature=temperature, voices=voices)
        self.llm = llm
        self.model = getattr(llm, "model", "chat")

    def _generate(self, prompt, seed, num_predict):
        out = self.llm.chat([dict(role="system", content=CONTINUE), dict(role="user", content=prompt)],
                            temperature=self.temperature, seed=seed, num_predict=max(24, num_predict))
        out = out.strip().strip('"').strip()
        return re.sub(r"^(Olvasó|Olvaso)\s*:\s*", "", out)


TURN = re.compile(r"\b(User|Olvasó|Olvaso)\s*:", re.I)


def _grams(text, n=3):
    w = re.findall(r"[\w']+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


PERSONA_GRAMS = _grams(PERSONA)


META = re.compile(r"\b(here'?s how|continues?:|olvas[oó] (says|continues|would))", re.I)


def clean(text, voice=None):
    """Not a stock assistant's phrase, not markup, not the persona line (or the voice) said back, not talk about the
    task ('Of course. Here's how Olvasó continues:')."""
    from .bridge import ASSISTANT, MARKUP
    said = _grams(text)
    return (not ASSISTANT.search(text) and not META.search(text) and not MARKUP.search(text) and not (said & PERSONA_GRAMS)
            and not (voice and said & _grams(voice, 2)))


def fresh(text, prefix):
    """Not mostly a repeat of what it has said already in this reply (a chat model asked to continue a line tends to
    say the last phrase again: 'the silence that holds them' five times over)."""
    g = _grams(text)
    return not g or len(g & _grams(prefix)) <= len(g) / 2


def take(text, words, colon=False):
    """The first `words` words of a continuation, and whether the line really ended there (a new line, the other
    speaker's turn, or nothing at all). Text that merely stops short was cut off by the token limit: its last word may be
    half a word, so it is left for the next call. A line that ends in a colon promises more ("a simple math problem:"), so
    it runs on into the next one; colon: what it said before this ends in one."""
    head, nl, rest = text.strip(" ").partition("\n")
    while nl and (head.rstrip().endswith(":") or (colon and not head.strip())):
        more, nl, rest = rest.lstrip().partition("\n")
        head = head.rstrip() + " " + more
        if not more.strip():
            break
    m = TURN.search(head)
    closed = m is not None or bool(nl) or not text.strip()
    w = (head[:m.start()] if m else head).split()
    if len(w) > words:
        return " ".join(w[:words]), False
    if not closed and len(w) > 1 and w[-1][-1] not in ".!?…:":
        w = w[:-1]
    return " ".join(w), closed


def join(said, more):
    """What it said and the next few words, with no space before a comma or a full stop."""
    return (said + ("" if re.match(r"[.,;:!?…)]", more) else " ") + more).strip()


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
