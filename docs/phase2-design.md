# Phase II design

How the lived body, the burst loop, the steered mouth and the ablations work. Results, with the correction of
2026-12-23: [phase2-findings](../reports/phase2-findings.md).

## Phase II: the body (M0, M1)

Phase II is planned in [reports/plan-20261209-restructure.md](../reports/plan-20261209-restructure.md): no state in the
prompt; the LLM offers, the Olvasó lives each offer through and keeps what does it good by its own reward. M0 and M1
build and test the body that needs, offline. Settings in `[olvaso]`, all off by default (Phase I replays exactly):

| Setting | What it does |
| --- | --- |
| `drive = 0.025` | what words mean acts on its hidden quantities (chatel/body.py: a fixed, low-dimensional susceptibility from the NRC Emotion Lexicon; needs the NRC lexicon, see the README: an error if it is missing) |
| `throat = true` | its felt act channel is on while it speaks, so its own speech is felt as its own |
| `clock = "event"` | a pause is lived whole (one moment), and 'usual' is learned once per message, not over silence |

`python -m chatel m1 reports/decoy-*.json` runs the three M1 gates on the rated Laguna replies (no LLM). Results:
[reports/findings-20261209-m1.md](../reports/findings-20261209-m1.md).

### M2: speaking in bursts

This is how the test benches speak (`m2`, `m3`); the chat speaks more simply, see "The steered chat" below.
The model only continues a plain transcript; it is never told anything about the Olvasó's state. It offers a few
continuations of up to 8 words; the Olvasó lives each through in a copy of itself and keeps the one that does it most
good, burst by burst, or falls silent.
`python -m chatel m2 reports/decoy-*.json` runs the offline bench: [reports/findings-20261209-m2.md](../reports/findings-20261209-m2.md).

### The steered chat

`python -m chatel --config config.steer.toml web` (or `talk`) puts the steering below into a usable chat
(`Flow` in `chatel/speaker.py`). Choosing among five voices carried nothing live and cost most of the time, so here the
mouth speaks in one voice: before every eight words or so the push is set from the Olvasó's self-reading, the model says
the next words, and the Olvasó hears them as its own. A reply ends when the model ends its line, at the first sentence
end after 30 words, or at 60. It repeats nothing from its last three replies, and sees the last 12 lines of the
conversation. This way of speaking has not been measured; the findings are about the bench.

Without a `[steer]` section `talk` speaks the same way through Ollama, unsteered.

### Steering the mouth's insides (vector level)

The state can reach the mouth without words. `chatel/steer.py` loads a local Hugging Face model (default
Qwen2.5-0.5B-Instruct in config.steer.toml, the model of the Dec 2026 runs) and adds a shaky-minus-calm direction to its hidden activations. The
direction is scaled by the Olvasó's own self-read steadiness. Ollama cannot do this, so the model runs in Python:

```
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install transformers accelerate
.venv\Scripts\python -m chatel steer          # first run downloads the model (~1 GB); shows each strength
.venv\Scripts\python -m chatel m3 --steer-config config.steer.toml --rater-config config.nemotron.toml --arms fixed --quick
```

Plan and pass marks: reports/findings-20261210-steer.md.

### M5 ablations

`python -m chatel m5 reports/m3-*.json` grows a word coupling from the Olvasó's own felt changes (no lexicon) and
compares it with the fixed NRC coupling offline. The m3 arm `prosody` is `steer` plus a sampling temperature that
follows the same state. Pass marks and results: reports/findings-20261212-m5.md.
