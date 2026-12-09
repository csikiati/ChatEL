"""The LLM the Olvasó will speak through. Only the standard library: an Ollama client, an OpenAI-compatible client,
and a stand-in.

provider "ollama": the local Ollama HTTP API (/api/chat), e.g. base_url http://localhost:11434, model qwen2.5:3b.
provider "openai": any OpenAI-compatible /chat/completions API, e.g. NVIDIA's (base_url
                   https://integrate.api.nvidia.com/v1, model z-ai/glm-5.3-flash). The API key is read from a file
                   (api_key_file, default apikey.txt, kept out of git) or from the CHATEL_API_KEY environment
                   variable; it never goes into config.toml or the logs.
provider "echo":   a stand-in that needs no model; it answers with a fixed sentence built from your words, so tests
                   and replays run anywhere.
"""
import json
import os
import re
import socket
import time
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


THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def read_key(path="apikey.txt", env="CHATEL_API_KEY"):
    """The API key: the environment variable if set, else the first non-empty line of the file."""
    if os.environ.get(env):
        return os.environ[env].strip()
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
    raise LLMError(f"no API key: put it in {path} (one line), or set {env}")


class OpenAICompat:
    """Any OpenAI-compatible chat API. Answers are streamed by default (as NVIDIA's own sample does), so a slow or
    thinking model keeps the connection alive and timeout_s only limits the silence between two pieces. The thinking
    part (reasoning_content, or <think>…</think> in the text) is dropped. Rate limits (HTTP 429), busy servers and
    timeouts are retried a few times."""

    def __init__(self, base_url="https://integrate.api.nvidia.com/v1", model="z-ai/glm-5.3-flash", temperature=0.7,
                 timeout_s=120, api_key_file="apikey.txt", max_tokens_floor=0, max_tokens=1024, retries=5,
                 stream=True, extra=None, **_):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout_s
        self.key = read_key(api_key_file)
        self.floor = int(max_tokens_floor)   # thinking models spend tokens before they answer: give them room
        self.max_tokens = int(max_tokens)     # used when the caller gives no limit (else thinking can run on)
        self.retries = int(retries)
        self.stream = bool(stream)
        self.extra = dict(extra or {})        # anything else the API takes, e.g. chat_template_kwargs

    def _call(self, path, body=None, stream=False):
        data = None if body is None else json.dumps(body).encode("utf-8")
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.base_url + path, data=data, method="POST" if data else "GET", headers={
                "Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json",
                "Authorization": "Bearer " + self.key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return _read_stream(r) if stream else json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as ex:
                if ex.code in (429, 502, 503, 504) and attempt < self.retries:
                    wait = ex.headers.get("Retry-After")
                    time.sleep(float(wait) if wait and wait.replace(".", "", 1).isdigit() else 2 ** attempt)
                    continue
                detail = ex.read().decode("utf-8", "replace")[:300]
                raise LLMError(f"{self.base_url}{path}: HTTP {ex.code} {detail}") from ex
            except (TimeoutError, socket.timeout) as ex:
                if attempt < min(self.retries, 2):
                    continue
                raise LLMError(f"{self.base_url}{path}: no answer within {self.timeout} s "
                               f"({attempt + 1} tries); the model may be busy or thinking at length") from ex
            except urllib.error.URLError as ex:
                if isinstance(ex.reason, (TimeoutError, socket.timeout)) and attempt < min(self.retries, 2):
                    continue
                raise LLMError(f"cannot reach {self.base_url}: {ex}") from ex

    def models(self):
        return [m["id"] for m in self._call("/models").get("data", [])]

    def chat(self, messages, temperature=None, seed=None, num_predict=None, **options):
        body = dict(model=self.model, messages=messages, stream=self.stream,
                    temperature=self.temperature if temperature is None else temperature, **self.extra)
        if seed is not None:
            body["seed"] = seed
        body["max_tokens"] = max(int(num_predict or self.max_tokens), self.floor)
        # repeat_penalty and other Ollama options have no exact match here and are left out
        if self.stream:
            return THINK.sub("", self._call("/chat/completions", body, stream=True)).strip()
        r = self._call("/chat/completions", body)
        try:
            text = r["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as ex:
            raise LLMError(f"unexpected answer: {str(r)[:300]}") from ex
        return THINK.sub("", text).strip()


def _read_stream(r):
    """Collect the answer text from a server-sent-events stream; thinking (reasoning_content) is skipped."""
    parts = []
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            ev = json.loads(data)
        except ValueError:
            continue
        if "error" in ev:
            raise LLMError(f"error in the stream: {str(ev['error'])[:300]}")
        for ch in ev.get("choices") or []:
            parts.append((ch.get("delta") or {}).get("content") or "")
    return "".join(parts)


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
        full = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        last = full.split("\n\n[")[0]
        words = [w.strip(".,!?") for w in last.split() if len(w) > 3][:3] or ["here"]
        tone = next((t for t in ("hesitant", "lively", "close", "flat", "plainly") if f"come out {t}" in full
                     or f"say it {t}" in full), None)
        if tone:                           # the tone menu: one shape per tone
            w = words[0]
            return {"hesitant": f"I... {w}? I am not sure... maybe, I do not know.",
                    "lively": f"{w.capitalize()}! Yes, {' and '.join(words)}, all of it, right now!",
                    "close": f"I am with you, {w}, you and me, here together.",
                    "flat": f"{w}. Fine. Whatever.",
                    "plainly": f"I hear {', '.join(words)}."}[tone]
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
    if p == "openai":
        return OpenAICompat(**cfg)
    if p == "echo":
        return Echo(**cfg)
    raise LLMError(f"unknown provider {p!r} (use 'ollama', 'openai' or 'echo')")
