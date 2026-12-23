# ChatEL

[![tests](https://github.com/csikiati/chatel/actions/workflows/tests.yml/badge.svg)](https://github.com/csikiati/chatel/actions/workflows/tests.yml)

A research chat in which an **Olvasó** (the reader of [endolexis](https://github.com/csikiati/endolexis)) is the self
in the middle, the outside world is text, and an LLM is its mouth. The question: can the Olvasó's own state reach the
words, without the LLM being told what that state is? The research is closed: the
[closing note](reports/closing-note.md) sums it up. ChatEL continues as a chat.

## Where it stands

| | What was tried | Result |
|---|---|---|
| Phase I (closed) | The state is put into words for the LLM; the Olvasó picks among its replies | Label relay, not introspection. [Findings](reports/phase1-findings.md), [design](docs/phase1-design.md) |
| Phase II (closed) | No state in the prompt. The Olvasó lives what words mean, speaks in bursts and keeps what does it good | Choosing among the mouth's words carries nothing live. [Findings](reports/phase2-findings.md), [design](docs/phase2-design.md) |
| Phase II, steering | One number from its self-read scales a shaky-or-calm direction in the activations of a local Qwen2.5-0.5B | A blind rater hears it (rated ease −0.149, −0.124, −0.127 in three runs; unsteered: null) |

**Correction, 2026-12-23.** The live Phase II runs did not use the NRC lexicon, as was first written, but a 24-word
built-in list, and one of the three told wordings carries most of the steering effect. Offline, a
running count of emotional words with a sense of what is usual steers almost exactly as the Olvasó does
([rival test](reports/findings-20261223-rival.md)). Details are at the top of the
[Phase II findings](reports/phase2-findings.md).

**What the commands run.** With `--config config.steer.toml`, `web` and `talk` are the steered chat: the Phase II body,
and a local mouth whose activations follow the Olvasó's reading of itself. Without it, `web` and `chat` are the Phase I
design and `talk` has the Phase II body with an unsteered mouth. The steered chat is for use, not a test: it speaks in
one voice instead of choosing among five, so the measured results above are not about it.

## Install (Windows, PowerShell)

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -e ".[test]"
pytest
```

Python 3.11 or newer. This installs numpy and endolexis, at the commit all runs used. If PowerShell says running
scripts is disabled, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (for that window only), or
use `.venv\Scripts\python -m ...` for every command. The tests need no LLM and no lexicon.

**An LLM.** By default Ollama at `localhost:11434` with `qwen2.5:3b` (`config.toml`). `provider = "openai"` speaks to
any OpenAI-compatible API (`config.nvidia.toml`, `config.laguna.toml`, `config.nemotron.toml`): put the key in
`apikey.txt` (git-ignored) or `CHATEL_API_KEY`, never in a config. `provider = "echo"` is a stand-in without a model.

**The NRC Emotion Lexicon**, for Phase II (the steered chat, `talk`, `m1`, `m2`, `m3`, `m5`, `rival`). It is not part of ChatEL. Its
[terms](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm) allow free use for non-commercial research and
education, forbid redistribution, and ask commercial users to contact the author. `pip install NRCLex` brings a copy
(only its data file is read), or put a JSON of the form `{"word": ["fear", "negative"]}` at `resources/emolex.json`. If it is
missing, these commands stop and say so. To run on the built-in 24 words on purpose, as the live runs of December 2026
did, set `lexicon = "builtin"` in `[olvaso]` or `CHATEL_LEXICON=builtin`. Every log and report records which was used.

**The steered mouth** needs a CUDA GPU (4 GB is enough for the 0.5B model):

```
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install transformers accelerate
```

## The steered chat

```
python -m chatel --config config.steer.toml web     # in the browser: http://localhost:8765
python -m chatel --config config.steer.toml talk    # in the terminal
```

Speak English to it. It needs the lexicon and the steered mouth above; the first start downloads the model. The
Olvasó speaks about eight words at a time and hears them as its own. Before each few words, how much less (or more) steady
than usual it reads itself sets how hard the model is pushed towards a shaky (or calm) voice. The model gets no word
about this. "Than usual" needs a past, so the push is near zero at the very start. In the browser the panel shows the push under
each few words, and the strength can be set (0 is off); in the terminal use `/steer 0`, `/steer 8` and `/state`.

## Use

```
python -m chatel check                          # is the LLM there?
python -m chatel web                            # the web chat with its live state (Phase I design): http://localhost:8765
python -m chatel talk                           # a Phase II chat (Ollama, unsteered)
python -m chatel read examples\vers.txt --times 3   # it reads a text file three times over
python -m chatel replay runs\<log>.jsonl        # the same run again: are the states the same?
python -m chatel steer                          # what the steered mouth says at each strength
python -m chatel m3 --steer-config config.steer.toml --rater-config config.nemotron.toml --arms steer,on --points 6 --no-pairs
```

`python -m chatel --help` lists the rest (`chat`, `compare`, `introspect`, `decoy`, `m1`, `m2`, `m5`, `rival`, `fitread`,
`probe`); the design pages explain them.

## Logs and results

`runs/*.jsonl` holds one record per message, with the settings and the lexicon in the first; `replay` runs it again and
compares every state. `m3` writes `reports/m3-*.json` with every reply, rating and, since the correction, the whole
chat between the test points. Both folders are git-ignored except the written findings, so back up the JSON files.

## Licence and credits

MIT. Built on [endolexis](https://github.com/csikiati/endolexis), the engine and theory of the Olvasó. The ChatEL
code was developed with AI assistance (Claude, Anthropic).

