"""The LLM the Olvasó will speak through. Only the standard library: an Ollama client and a stand-in.

provider "ollama": the local Ollama HTTP API (/api/chat), e.g. base_url http://localhost:11434, model qwen2.5:3b.
provider "echo":   a stand-in that needs no model; it answers with a fixed sentence built from your words, so tests
                   and replays run anywhere.
"""
import json
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class Ollama:
    def __init__(self, base_url="http://localhost:11434", model="qwen2.5:3b", temperature=0.7, timeout_s=120, **_):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout_s

    def _call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data,
                                     headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as ex:
            raise LLMError(f"cannot reach Ollama at {self.base_url}: {ex}") from ex

    def models(self):
        return [m["name"] for m in self._call("/api/tags").get("models", [])]

    def chat(self, messages, temperature=None, seed=None, **options):
        opts = dict(temperature=self.temperature if temperature is None else temperature, **options)
        if seed is not None:
            opts["seed"] = seed
        r = self._call("/api/chat", dict(model=self.model, messages=messages, stream=False, options=opts))
        return r["message"]["content"]


class Echo:
    """A stand-in LLM: deterministic, no network."""
    model = "echo"

    def __init__(self, **_):
        pass

    def models(self):
        return ["echo"]

    def chat(self, messages, temperature=None, seed=None, **options):
        if messages and messages[0]["role"] == "system" and messages[0]["content"].startswith("You rate"):
            import zlib, json as _j
            h = zlib.crc32(messages[-1]["content"].encode("utf-8"))
            names = ["energy", "steadiness", "closeness", "uncertainty", "mood", "curiosity"]
            return _j.dumps({k: (h >> (3 * i)) % 11 for i, k in enumerate(names)})
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "").split("\n\n[")[0]
        words = [w.strip(".,!?") for w in last.split() if len(w) > 3][:3]
        k = (seed or 0) % 3
        if not words:
            return ["Itt vagyok.", "Itt vagyok. Hallasz?", "…"][k]
        return [f"Hallom: {', '.join(words)}.",
                f"{words[0].capitalize()}? Mit jelent ez neked?",
                f"{' '.join(words)}. {' '.join(words)}. Ez most bennem marad, és lassan visszhangzik."][k]


def make(cfg):
    p = cfg.get("provider", "ollama")
    if p == "ollama":
        return Ollama(**cfg)
    if p == "echo":
        return Echo(**cfg)
    raise LLMError(f"unknown provider {p!r} (use 'ollama' or 'echo')")
