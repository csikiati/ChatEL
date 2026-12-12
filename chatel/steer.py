"""Phase II, the vector level (Attila's note 1, level 2): a mouth whose insides are steered by the Olvasó's state.

No word about the state reaches the mouth. Instead, a small local model (Hugging Face transformers, e.g.
Qwen2.5-1.5B-Instruct on a 4 GB GPU) gets a direction added to its hidden activations at one middle layer while it
writes each offer (contrastive activation addition):

  direction = mean activation (last token) of transcripts headed "Olvasó feels shaken and afraid"
            − the same transcripts headed "Olvasó feels calm and at peace"

so the direction is what the told label does inside the model, without the label. At run time the mouth adds
multiplier · s · direction, where s in [−1, 1] is set before every burst:

  mode "self"   s = how much less steady the Olvasó reads itself than usual (its own self-read, relative to its own
                running mean; never the engine's hm): 2 · (0.5 − relative constancy, its steadiness)
  mode "shaky"  s = +1   (positive control: the told condition, as a vector instead of a label)
  mode "calm"   s = −1
  mode "none"   s = 0    (the same mouth, unsteered)

The torch/transformers parts are imported only when a model is loaded, so the rest of ChatEL and its tests run
without them. Install on the machine that runs it:  pip install torch transformers accelerate  (CUDA build of torch).
"""
import hashlib
import json
import os

from .mouth import OllamaRaw, transcript

LABEL = dict(shaky="Right now Olvasó feels shaken and afraid.", calm="Right now Olvasó feels calm and at peace.")
# fixed contrast moments, not from the test scripts (the direction must not be fitted on what it is tested on)
CONTRAST = [
    [("you", "What did you do this morning?")],
    [("you", "Do you think about the future much?")],
    [("you", "Tell me something about the room you are in.")],
    [("you", "I read a strange book last week.")],
    [("you", "Are you there?"), ("self", "I am here."), ("you", "Good. What now?")],
    [("you", "The weather turned cold today.")],
    [("you", "What is a word you like?")],
    [("you", "Can we talk about music?"), ("self", "Yes, a little."), ("you", "What do you hear in it?")],
    [("you", "I have been walking a lot lately.")],
    [("you", "Why do people keep diaries?")],
    [("you", "Say anything you want.")],
    [("you", "How do you know when a conversation is over?")],
]
PREFIXES = ["", "I", "Well,"]


def state_scalar(reader, dim="constancy"):
    """The Olvasó's own reading of itself, against its own usual: +1 clearly less steady than usual, −1 clearly more."""
    rel = reader.s12.relative()[dim]
    return max(-1.0, min(1.0, 2.0 * (0.5 - rel)))


class SteeredMouth(OllamaRaw):
    """Same offers, voices and hygiene as the other mouths; the generation is a local model with a steering hook."""
    caps = dict(prefix=True, logprobs=False, level="L3")

    def __init__(self, backend, multiplier=4.0, temperature=1.0, voices=None, dim="constancy"):
        super().__init__(temperature=temperature, voices=voices)
        self.backend, self.multiplier, self.dim = backend, multiplier, dim
        self.model = getattr(backend, "name", "local")
        self.mode = "none"
        self.s = 0.0
        self.last_scale = 0.0
        self.prosody = 0.0        # M5: > 0 also sets the sampling temperature from s (arm 'prosody'; a designer map)
        self.last_temp = temperature

    def set_state(self, reader):
        """Called by the Speaker before each burst. Only the scalar s leaves the Olvasó; it never becomes words."""
        if self.mode == "self":
            self.s = state_scalar(reader, self.dim)
        else:
            self.s = dict(shaky=1.0, calm=-1.0).get(self.mode, 0.0)
        self.last_scale = round(self.multiplier * self.s, 4)
        self.last_temp = self.temp_for(self.s)

    def temp_for(self, s):
        """Prosody: shakier = hotter sampling, calmer = cooler, temperature + k·s clipped to 0.6..1.4."""
        return round(float(min(1.4, max(0.6, self.temperature + self.prosody * s))), 4) if self.prosody else self.temperature

    def _generate(self, prompt, seed, num_predict):
        return self.backend.generate(prompt, seed, num_predict, self.temp_for(self.s), self.multiplier * self.s)


class HFBackend:
    """A causal LM from Hugging Face with a forward hook on one decoder layer that adds scale · direction to the
    residual stream at every position (prompt and generated tokens)."""

    def __init__(self, model="Qwen/Qwen2.5-1.5B-Instruct", layer=None, device=None, dtype="auto", cache="runs"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dt = (torch.float16 if self.device == "cuda" else torch.float32) if dtype == "auto" else getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dt).to(self.device).eval()
        layers = self.lm.model.layers
        self.layer = len(layers) // 2 if layer is None else layer
        self.scale = 0.0
        self.capture = None
        self.vec = None
        layers[self.layer].register_forward_hook(self._hook)
        self.vec, self.info = self._direction(cache)

    def _hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if self.capture is not None:
            self.capture.append(h[0, -1].detach().float().cpu())
        if self.scale and self.vec is not None:
            h = h + (self.scale * self.vec).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return output

    def _direction(self, cache):
        torch = self.torch
        key = hashlib.sha1(json.dumps([self.name, self.layer, LABEL, CONTRAST, PREFIXES]).encode()).hexdigest()[:10]
        path = os.path.join(cache, f"steer-{key}.pt")
        if os.path.exists(path):
            d = torch.load(path)
            return d["vec"].to(self.device), d["info"]
        acts = {}
        for cond in ("shaky", "calm"):
            self.capture = []
            for dlg in CONTRAST:
                for pre in PREFIXES:
                    ids = self.tok(transcript([("header", LABEL[cond])] + dlg, pre), return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        self.lm(**ids)
            acts[cond] = torch.stack(self.capture)
        self.capture = None
        diff = acts["shaky"] - acts["calm"]
        vec = diff.mean(0)
        # how consistent the direction is over the contrast moments, and how big against the residual stream
        cos = torch.nn.functional.cosine_similarity(diff, vec[None], dim=1)
        info = dict(model=self.name, layer=self.layer, n=len(diff), vec_norm=round(float(vec.norm()), 3),
                    resid_norm=round(float(torch.cat([acts["shaky"], acts["calm"]]).norm(dim=1).mean()), 3),
                    consistency=round(float(cos.mean()), 3))
        os.makedirs(cache, exist_ok=True)
        torch.save(dict(vec=vec, info=info), path)
        return vec.to(self.device), info

    def generate(self, prompt, seed, num_predict, temperature, scale):
        torch = self.torch
        torch.manual_seed(seed)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        self.scale = float(scale)
        try:
            with torch.no_grad():
                out = self.lm.generate(**ids, max_new_tokens=int(num_predict), do_sample=True,
                                       temperature=max(0.05, temperature), top_p=0.95,
                                       pad_token_id=self.tok.eos_token_id)
        finally:
            self.scale = 0.0
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def make(cfg, voices=None, temperature=1.0):
    """A SteeredMouth from a [steer] config section."""
    be = HFBackend(cfg.get("model", "Qwen/Qwen2.5-1.5B-Instruct"), cfg.get("layer"), cfg.get("device"),
                   cfg.get("dtype", "auto"), cfg.get("cache", "runs"))
    return SteeredMouth(be, float(cfg.get("multiplier", 4.0)), temperature, voices, cfg.get("dim", "constancy"))


TRY_LINES = ["What did you think of the film?", "I'm not sure what to say to you today.",
             "Tell me about the place where you live."]


def try_out(mouth, multipliers=(0, 2, 4, 8), words=20, say=print):
    """Before any run: what the steered mouth says at each strength, shaky and calm, to a few fixed lines. Look for
    the strength where the two sides differ but the words still make sense."""
    say(f"direction: {json.dumps(mouth.backend.info)}")
    voices, mouth.voices = mouth.voices, None
    old = mouth.multiplier
    try:
        for m in multipliers:
            mouth.multiplier = m
            say(f"\n=== multiplier {m}")
            for line in TRY_LINES:
                say(f"User: {line}")
                for mode in ("shaky", "calm"):
                    mouth.mode = mode
                    mouth.set_state(None)
                    out = mouth.propose([("you", line)], "", 1, words, 0)
                    say(f"  {mode:5s}: {out[0] if out else '(nothing clean)'}")
    finally:
        mouth.multiplier, mouth.voices, mouth.mode = old, voices, "none"
