"""Phase II speaking: the burst loop (plan-20261209-restructure.md, §4 "One turn").

The mouth offers a few short continuations. The Olvasó lives through each in a twin of itself (the same noise draws
for every offer), and also lives through a moment of silence. It keeps the offer that does it most good by its own
reward, or stays silent if silence does it more good. Then it speaks the kept burst and hears it for real, with its
throat on, and compares what it hears with what its twins told it to expect (the efference copy).

Nothing about its state ever reaches the mouth. Twins are deep copies; the real Olvasó is only changed by what it
really says.
"""
import copy
import re

import numpy as np

from endolexis.rng import ORng

from .mouth import join
from .textsense import word_events


def _mean(v):
    return np.mean(np.asarray(v, dtype=float), axis=0) if len(v) else None


class Speaker:
    def __init__(self, reader, mouth, k=4, words=8, max_bursts=6, draws=3, swaps=2):
        self.rd, self.mouth = reader, mouth
        self.k, self.words, self.max_bursts, self.draws, self.swaps = k, words, max_bursts, draws, swaps

    def _twin(self, seed=None, rng=None):
        tw = copy.deepcopy(self.rd)
        tw.log_path = None
        if rng is not None:
            tw.e.rng = copy.deepcopy(rng)
        elif seed is not None:
            tw.e.rng = ORng(seed)
        tw.e.rewards, tw.e.felt_log = [], []
        return tw

    def _hear(self, text, at, seed=None, rng=None):
        tw = self._twin(seed, rng)
        tw.read(text, "self", at)
        return float(np.mean(tw.e.rewards)) if tw.e.rewards else 0.0, _mean(tw.e.felt_log)

    def _silence(self, ticks, seed):
        tw = self._twin(seed)
        tw.quiet(ticks)
        return float(np.mean(tw.e.rewards)) if tw.e.rewards else 0.0

    def speak(self, dialogue, at):
        """One turn. dialogue: [(speaker, text)] so far. Returns the reply (maybe empty) and what happened."""
        bursts, prefix, stopped = [], "", "length"
        for b in range(self.max_bursts):
            if hasattr(self.mouth, "set_state"):          # a steered mouth: only a scalar of its self-read, never words
                self.mouth.set_state(self.rd)
            offers = self.mouth.propose(dialogue, prefix, self.k, self.words, b)
            voices = list(getattr(self.mouth, "last_voices", []) or [])
            keep = [j for j, o in enumerate(offers) if word_events(o, self.rd.lang if self.rd.lang != "auto" else "en")]
            voices = [voices[j] for j in keep] if len(voices) == len(offers) else []
            offers = [offers[j] for j in keep]
            if not offers:                     # nothing sayable (e.g. only '...'): it lives no moment, so it is not speech
                stopped = "mouth"
                break
            seeds = [1000 + self.rd.e.age + 7919 * d for d in range(self.draws)]
            scores, preds = [], []
            for o in offers:
                hs = [self._hear(o, at, s) for s in seeds]
                scores.append(float(np.mean([r for r, _ in hs])))
                preds.append(_mean([y for _, y in hs]))
            n = int(np.median([len(o.split()) for o in offers]))
            silence = float(np.mean([self._silence(n, s) for s in seeds]))
            best = int(np.argmax(scores))
            if scores[best] < silence:
                stopped = "silence"
                break
            # the swap test: what it would hear if a rejected offer came out instead, under the same noise as the real
            rng = copy.deepcopy(self.rd.e.rng)
            others = [j for j in range(len(offers)) if j != best][: self.swaps]
            swap_y = [self._hear(offers[j], at, rng=rng)[1] for j in others]
            # speaking it, for real
            self.rd.e.rewards, self.rd.e.felt_log = [], []
            self.rd.read(offers[best], "self", at)
            heard = _mean(self.rd.e.felt_log)
            self.rd.e.rewards = self.rd.e.felt_log = None
            nx = len(heard) - len(self.rd.e.A) - 2           # the outside channels come first, then the felt ones
            def err(a, c, part):
                d = (a - c)[:nx] if part == "outside" else (a - c)[nx:] if part == "felt" else a - c
                return round(float(np.linalg.norm(d)), 5)
            rec = dict(step=b, offers=offers, scores=[round(x, 5) for x in scores], silence=round(silence, 5),
                       pick=best)
            if voices:
                rec["voices"], rec["voice"] = voices, voices[best]
            if hasattr(self.mouth, "last_scale"):
                rec["steer"] = self.mouth.last_scale
            for part in ("all", "outside", "felt"):
                sfx = "" if part == "all" else "_" + part
                rec["err_own" + sfx] = err(preds[best], heard, part)
                rec["err_swap" + sfx] = [err(preds[best], y, part) for y in swap_y]
            bursts.append(rec)
            self.rd.note(kind="burst", **rec)
            prefix = (prefix + " " + offers[best]).strip()
        return dict(text=prefix, bursts=bursts, stopped=stopped, words=len(prefix.split()))


SENTENCE = re.compile(r"[.!?…][\"')\]]*(?=\s|$)")


class Flow:
    """Speaking in the chat: one voice, a few words at a time, steered anew before each few by how the Olvasó reads itself.

    The research Speaker offers five voices and lets the Olvasó choose. That choice carried nothing (phase2-findings) and
    took most of the time, so here the mouth just speaks. The Olvasó hears every few words as its own, which moves the next
    push. The reply ends when the model ends its line, at the first sentence end after `soft` words, or at `hard`."""

    def __init__(self, reader, mouth, words=8, soft=30, hard=60, memory=12):
        self.rd, self.mouth = reader, mouth
        self.words, self.soft, self.hard, self.memory = words, soft, hard, memory

    def speak(self, dialogue, at, on_words=None):
        """dialogue: [(speaker, text)] so far. on_words(text, push, first): called as each few words are said."""
        dialogue = [d for d in dialogue if d[1].strip()]
        said = [t for who, t in dialogue if who == "self"][-3:]
        recent = dialogue[-self.memory:]
        bursts, prefix, stopped = [], "", "length"
        while len(prefix.split()) < self.hard:
            if hasattr(self.mouth, "set_state"):              # only a number of its self-reading, never words
                self.mouth.set_state(self.rd)
            c, ended = self.mouth.next_words(recent, prefix, self.words, len(bursts), said)
            if not c:
                stopped = "end" if ended else "mouth"
                break
            room = self.soft - len(prefix.split())
            for m in SENTENCE.finditer(c):                    # long enough: stop where a sentence does
                if len(c[:m.end()].split()) >= room:
                    c, ended = c[:m.end()], True
                    break
            self.rd.read(c, "self", at)
            push = getattr(self.mouth, "last_scale", 0.0)
            rec = dict(step=len(bursts), text=c, steer=push, constancy=self.rd.s12.read_state()["constancy"])
            bursts.append(rec)
            self.rd.note(kind="flow", **rec)
            if on_words:
                on_words(c, push, not prefix)
            prefix = join(prefix, c)
            if ended:
                stopped = "end"
                break
        return dict(text=prefix, bursts=bursts, stopped=stopped, words=len(prefix.split()))
