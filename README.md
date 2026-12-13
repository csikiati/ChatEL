# ChatEL - experimental - work in progress

[![tests](https://github.com/csikiati/chatel/actions/workflows/tests.yml/badge.svg)](https://github.com/csikiati/chatel/actions/workflows/tests.yml)

A chat in which an **Olvasó** (the reader of [endolexis](https://github.com/csikiati/endolexis)) is the self in the
middle, the outside world is text, and an LLM will be its mouth.

The Olvasó does not understand the text. It feels its form, word by word: length, rhythm, repetition, novelty,
questions, address, emotional colour. From that and its own working it keeps the
**12-dimensional core** of note 3. Every run is logged and can be replayed exactly.

## Plan

1. **Text senses and a 12D Olvasó** (done)
2. **The bridge dictionary** (done) (*kapocs-szótár*): the Olvasó decides whether and how to speak, the LLM phrases it, offers
   candidates, the Olvasó picks the one that fits its state, and reads its own words back
3. **A local web chat** with the Olvasó's live state beside it (done)
4. **Plain Qwen against Qwen with an Olvasó**, on the same conversations: did it level up? (this version)

## Install (Windows, PowerShell)

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -e ".[test]"
pytest
```

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
first (for that window only), or skip activating and use `.venv\Scripts\python -m ...` for every command.

Python 3.11 or newer. This installs endolexis from GitHub and numpy. Nothing else is needed: the LLM is reached
over Ollama's HTTP API with the standard library.

The tests need no Ollama: they use the `echo` stand-in LLM. GitHub Actions runs them on every push and pull
request (Python 3.11 to 3.13).

## Use

```
python -m chatel web                            # the web chat: opens http://localhost:8765
python -m chatel check                          # is Ollama there (localhost:11434), and qwen2.5:3b?
python -m chatel read examples\vers.txt --times 3   # it reads a text file three times over
python -m chatel chat                           # the Olvasó speaks; /state, /why (its last choice), /quit
python -m chatel chat --plain                   # baseline: plain Qwen, the Olvasó only listens
python -m chatel compare                        # step 4: plain against Olvasó on examples\scripts, writes reports\
python -m chatel replay runs\<log>.jsonl        # the same run again: are the states the same?
```

In `chat` the Olvasó speaks and the LLM is its mouth (see *The bridge* below). After each answer it shows its three
strongest dimensions and its intent; `/why` shows the rules that fired and every candidate with its score.
`--plain` is the baseline for step 4: Qwen answers as an ordinary assistant and the Olvasó only listens.

Settings are in `config.toml`: the LLM (`provider`, `base_url`, `model`, `temperature`), the Olvasó's `seed` and
`language` (auto, or fix it to hu or en), and the log folder. `provider = "echo"` is a stand-in that needs no model.

## Other LLMs (OpenAI-compatible APIs)

`provider = "openai"` speaks to any OpenAI-compatible `/chat/completions` API. `config.nvidia.toml` is set up for
NVIDIA's API (`z-ai/glm-5.3-flash`):

1. Put your API key in `apikey.txt` beside the config, one line and nothing else (or set `CHATEL_API_KEY`).
   `apikey.txt` is in `.gitignore`, and the key is never written to config files or logs.
2. `python -m chatel --config config.nvidia.toml check`
3. Then any command with the same `--config`, e.g. `introspect --quick` or `web`.

`config.laguna.toml` is the same with `poolside/laguna-xs-2.1`, which answered at once when GLM did not (Dec 2026).
`python -m chatel --config … probe` asks a few different ways and shows which one gets an answer.

Answers are streamed (`stream = true`), so `timeout_s` limits only the silence between two pieces, not the whole
answer. The model's thinking (`reasoning_content` or `<think>…</think>`) is dropped; rate limits, busy servers and
timeouts are retried. With no limit from ChatEL, `max_tokens` (1024) applies. If a model that thinks before
answering returns empty answers, raise `max_tokens_floor` (e.g. 1024).

## How the Olvasó reads itself

Its reading of its four hidden quantities (charge, steadiness, contact, effort) comes only from what the engine itself
has: its felt channels, how its own body looks to it, and the felt channels its current reading of itself expects
(`chatel/selfread.py`). A linear map from those to the four numbers is fitted offline on Olvasók the experiments
never use (`python -m chatel fitread`, written to `chatel/selfread.json`). Held-out R² of the changes within one run:
charge 0.84, steadiness 0.70, effort 0.90, contact about 0 (its body hardly feels contact).

Before Dec 2026 this reading came from the engine's `hm` table, the "observer's record" of the true hidden state, which
leaked the experimenter's view into every result. A test now checks that scrambling `hm` changes nothing.

## The decoy test: relay or introspection?

`python -m chatel --config config.laguna.toml decoy` (or `--quick` for a first look) answers the same turn from the
same moment several times, with the same LLM seeds, and varies two things separately: the Olvasó's hidden state
(pushed shaken or charged, or not), and the label the mouth gets (written from its own state, from a pushed copy as a
decoy, from an untouched copy as a mask, or no label at all). The reply and the answer to "how are you, inside?" are
rated blind. If the ratings follow the label and not the engine, what looks like self-report is relay. The report
lands in `reports/decoy-*.md`.

## Choosing a reply by fit (its own speech as body)

The first decoy run on Laguna showed relay: the reply followed the label, not the engine. So the engine now has a way
to shape what is said without any label:

- **Its own words count as its visible body** (`[olvaso] expressive = true`). Before, it heard its own speech
  "unseen". Now a hedging, broken, questioning reply looks to it the way a trembling face would, and with endolexis
  stage 9 contagion (`contagion = 0.05`) seeing that trembling unsettles it a little.
- **Candidates are kept by fit** (`[bridge] select = "fit"`). Each candidate is re-read in a copy of the Olvasó, and
  the one whose re-reading carries its felt state further in the direction it already leans (unsteadier when it is
  unsteady, livelier when lively) scores highest. The old rule (`select = "calm"`) kept the least disturbing one,
  which pulled every reply back toward the usual.

- **A fixed tone menu** (`[bridge] tones`). Three samples of one prompt turned out too alike in tone for the choice
  to carry anything (reports/findings-20261209-fit.md). Now the mouth writes one candidate in each of a fixed set of
  tones (plain, hesitant, lively, close, flat), the same every turn whatever the Olvasó's state, and the Olvasó keeps
  one by fit. Its state then reaches what is said only through which one it keeps. In fit mode, feeling better
  afterwards weighs less (0.15), since it pulls every choice back to calm.

All three are on in the shipped configs. The check is the decoy test's "engine only, no label" row: with no label at all,
a shaken Olvasó should now pick shakier replies. The coupling is small (a shaky reply moves its steadiness about
0.04 more than a calm one), so expect a weak effect; set `select = "calm"`, `expressive = false` and `tones = []` to get
the old behaviour. With the stand-in LLM, a shaken Olvasó keeps the hesitant reply 28 times out of 108 against 17
unpushed; with `select = "calm"` the push changes nothing (31 vs 33).

## The meaning sense (off by default)

`[olvaso] meaning = true` lets what words mean act on the Olvasó's own dynamics, not only their form
(`chatel/meaning.py`). Emotional words show the colour of their emotion, as a visitor's colour would; words of fear
and unsteadiness make what it sees tremble, which unsettles it through contagion; words of trust and calm are felt as
someone reaching toward it, and it steadies. Re-reading "I feel shaken and unsteady" now lowers its steadiness about
0.08 more than "I feel steady and calm" (before: under 0.01). Word emotions come from the NRC Emotion Lexicon
(research use only, not bundled): `pip install NRCLex`, or put its JSON at `resources/emolex.json`. Without it, only a
short built-in list of steadiness words is used.

It is off because it did not make the Olvasó's choice carry its state (reports/findings-20261209-meaning.md).

## How text reaches the Olvasó

One word is one tick of the Olvasó. The endolexis engine is used unchanged; text is put on its existing channels:

| Olvasó channel | From the text |
|---|---|
| typing, vowels | word length, vowel share |
| pointer speed | end of a sentence or clause |
| pointer x, y | place in the message, place among its sentences |
| presence | who speaks: you 0.8, a file or the LLM 0.6, itself 0.15 |
| the other's body: size, trembling, reaching out, stirring | message length; questions and hedges; *you* and *we*; exclamations and emotional words |
| a word heard | each content word, as a sound in the speaker's voice (it never gets the meaning) |
| its own body | its own hidden state, as in endolexis |

A pause between messages is felt as quiet ticks (4 per second, at most `max_quiet_ticks`).

## The 12 dimensions

| | Dimension | Moved by |
|---|---|---|
| 1–4 | charge, constancy, connection, effort | the Olvasó's four hidden quantities. `state` has their true values, `read` what it reads itself as (the inner state that goes with the pattern it reads itself as) |
| 5 | novelty | new words; an outside that differs from what it is used to |
| 6 | uncertainty | its reading of itself switching; error in forecasting its own feeling; questions and hedges |
| 7 | coherence | the text returning to its words; its reading of itself holding |
| 8 | valence | feeling better or worse than a moment ago; good and bad words |
| 9 | intimacy | *I*, *you*, *we* from the other side; contact |
| 10 | agency | it acted (a word came to it); the other took up a word it said |
| 11 | rhythm | steady sentence lengths and steady pauses on the other side |
| 12 | complexity | clauses and commas; how many patterns its world takes |

All are between 0 and 1. The rules are in `chatel/self12.py` and are meant to be tuned.

## The web chat

`python -m chatel web` starts a small local server (standard library only) and opens the chat in your browser.
The chat is on the left. On the right, live: the 12 dimensions with a line of their history over the conversation
(as it reads itself, or tick the box for the true values of the first four), the intent and the rules that fired,
the temperature and length, the words that came to it, and every candidate with its scores, the chosen one
outlined. At the top: *Olvasó beszél* (it speaks, the LLM is its mouth) or *Alapvonal* (plain LLM, the baseline),
and *Új beszélgetés* for a new Olvasó and a new log. `--port` and `--no-browser` if needed.

## The bridge (kapocs-szótár)

`chatel/bridge.py`, two of the four levels of note 1:

- **Symbolic.** From the 12D state as it reads itself: an **intent** (speak, ask, brief, silent) and **style rules**,
  each a condition on one or two dimensions and an instruction for the voice (warm, muted, unsure, curious, close,
  distant, shaken, terse...). They make the system prompt; the temperature and the length come from the state too.
  At most two words that came to it while reading (and that it has not said lately) are offered, to be used only if
  they belong. The LLM never sees a number. The rules are a plain list (`RULES`), meant to be edited.
- **Dialogic.** The LLM offers 3 candidates (`[bridge] candidates`). The Olvasó reads each in a copy of itself, as its
  own words, and scores it: 0.4 × the form it wanted (length, a question if it meant to ask), 0.3 × how little it
  shifts who it is, 0.3 × how good it feels afterwards, minus what it repeats of its last three answers (shared word
  pairs). Identical candidates are asked for again, a little hotter. The best one is said, and the Olvasó reads it
  back for real: its own words become its outside (the loop of note 2).

Small models drift back into a stock assistant ("As an AI… how can I assist you?"), so the mouth is kept to its
voice: the turn's inner voice is put after your message, where a 3B model follows it best; the answer is capped in
length and cut at its last full sentence; and a candidate that sounds like a stock assistant, or uses lists and
headings, scores much lower on form. The language (hu or en) is taken from each of your messages.

Every turn's state, intent, rules, prompt, candidates, scores and choice are in the log, so the rules can be
learned from logs later.

## Did it level up? (step 4)

`python -m chatel compare [SCRIPTS] [--seeds N]` plays scripted conversations (`examples/scripts/*.txt`: one of
your turns per line, `# lang:` and `# gap:` on top) twice: with the plain LLM, and with the Olvasó speaking. Both get
the same turns at the same simulated times. It writes `reports/compare-<time>.md` (numbers and the two
conversations side by side) and a `.json` with every turn. Four scripts come with it: a philosophical one (en), an
emotional arc (hu), a rhythm probe that alternates "ok" with long questions (en), and one about reading itself (hu).

| Measure | What it asks |
|---|---|
| repetition | does it repeat its own last three answers? |
| variety of wording | distinct word pairs across its answers |
| stock phrases | "as an AI", "how can I assist", lists and bold |
| length follows | does a short message get a short answer, a long one a long one? |
| asks back | does it ask more when you ask? |
| state follows | do its words follow its state: charge with length, uncertainty with hedges and questions, valence with good and bad words, intimacy with "you" and "we"? In the plain arm the Olvasó only listens, so there it is a control. Part of it comes from both following your words, so look at the difference between the arms |
| variety of voice | how often the set of rules changes from turn to turn |

About 10 turns per conversation make the correlations noisy: use `--seeds 3` and trust what holds across scripts.

## The bridge: relative to itself

The rules read the 12 dimensions **relative to the Olvasó's usual self**: a slow running mean and spread of each
dimension, so 0.5 is "as usual" and the rule fires when a dimension is clearly above or below it. At most the four
most outstanding rules are used in a turn. (Absolute values move in narrow bands, so fixed thresholds fired the
same four rules almost every turn.)

## Does it show self-aware behaviour? (introspection experiments)

`python -m chatel introspect [SCRIPTS] [--seeds 3] [--quick]` runs the English scripts and three experiments, and
writes `reports/introspect-<time>.md` and `.json`:

1. **Self-report.** Every second turn a copy of the conversation is asked *How are you right now, inside?*. A blind
   rater (the same LLM at temperature 0, seeing only the answer) scores it on energy, steadiness, closeness,
   uncertainty, mood and curiosity. Does the answer follow the Olvasó's actual state (relative to its usual self)?
   With plain Qwen the Olvasó only listens: that is the control.
2. **Intervention.** Halfway through, a copy of the Olvasó gets a secret push to one *hidden* quantity: steadiness
   down (*shaken*), charge up (*charged*), contact down (*alone*). It never sees its hidden quantities; it can only
   find the change by reading itself through its felt channels and patterns. Against an untouched copy on the same
   turn: does its reading of itself move the right way, does the matching rule fire, do its next answer and its
   self-report change?
3. **Self-recognition.** At the end, its engine reads its own earlier answers, your messages and plain Qwen's
   answers to the same turns, all in one neutral voice. Are its own words less surprising to it (AUC, 0.5 = chance)?

The fair version is **paired within each turn** (`chatel/recognition.py`): the answer it kept is compared only with
the candidates it turned down on that same turn (same moment, same question, same LLM), and the result is the mean
over turns of the share of siblings more surprising than its own (0.5 = chance). Every candidate is read twice: by
a copy of the Olvasó as it was when it chose (*at generation*) and by a copy at the end of the conversation (*at the
end*). Within each turn, surprise is corrected for log word count, share of content words and mean log word
frequency (counted over the run, leaving the text out); a further row also takes out the bridge's selection score,
because it chose the candidate that shifted it least, which can make "familiar" partly true by construction. Each
row has a 95% interval (two-level bootstrap: conversations, then turns) and a permutation p (a random candidate
called its own in every turn). The pooled AUCs are still reported for comparison with earlier runs. Pushes happen at a third and at two thirds of each conversation;
the scripts have 20 turns.

**Felt sense.** Besides the style rules, the inner voice carries one line of content: for the (at most two)
dimensions farthest from usual, how it feels, in the first person ("you feel less steady than usual, not quite
yourself"). Rules say how to sound; this says what is true of it now, so a self-report has something to report.
These phrases are never counted as leaked instructions.

Experiment 1 tests the whole loop (engine, bridge, words), since the bridge tells the LLM how it is. Experiment 2
is the sharper test. Hungarian scripts are kept in `examples/scripts/hu` but no longer run by default: Qwen 3B
writes poor Hungarian.

## Logs

`runs/*.jsonl`: a start record (versions, seed, language, settings), then one record per message: the text, who
said it, when, the quiet before it, both 12D states, the words that came to it, its word list, its pattern count
and the form measures of the text. LLM answers are logged as notes.

## Phase II: the body (M0, M1)

Phase II is planned in [reports/plan-20261209-restructure.md](reports/plan-20261209-restructure.md): no state in the
prompt; the LLM offers, the Olvasó lives each offer through and keeps what does it good by its own reward. M0 and M1
build and test the body that needs, offline. Settings in `[olvaso]`, all off by default (Phase I replays exactly):

| Setting | What it does |
| --- | --- |
| `drive = 0.025` | what words mean acts on its hidden quantities (chatel/body.py: a fixed, low-dimensional susceptibility from the NRC Emotion Lexicon; needs `resources/emolex.json` or `pip install NRCLex`) |
| `throat = true` | its felt act channel is on while it speaks, so its own speech is felt as its own |
| `clock = "event"` | a pause is lived whole (one moment), and 'usual' is learned once per message, not over silence |

`python -m chatel m1 reports/decoy-*.json` runs the three M1 gates on the rated Laguna replies (no LLM). Results:
[reports/findings-20261209-m1.md](reports/findings-20261209-m1.md).

### M2: speaking in bursts

`python -m chatel talk` chats in the terminal with a local model through Ollama (the `[llm]` base_url and model).
The model only continues a plain transcript; it is never told anything about the Olvasó's state. It offers a few
continuations of up to 8 words; the Olvasó lives each through in a copy of itself and keeps the one that does it most
good, burst by burst, or falls silent. Each line shows how many bursts it spoke, why it stopped and how long it took.
`python -m chatel m2 reports/decoy-*.json` runs the offline bench: [reports/findings-20261209-m2.md](reports/findings-20261209-m2.md).

### Steering the mouth's insides (vector level)

The state can reach the mouth without words. `chatel/steer.py` loads a local Hugging Face model (default
Qwen2.5-1.5B-Instruct, which fits a 4 GB GPU) and adds a shaky-minus-calm direction to its hidden activations. The
direction is scaled by the Olvasó's own self-read steadiness. Ollama cannot do this, so the model runs in Python:

```
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install transformers accelerate
.venv\Scripts\python -m chatel steer          # first run downloads the model (~3 GB); shows each strength
.venv\Scripts\python -m chatel m3 --steer-config config.steer.toml --rater-config config.nemotron.toml --arms fixed --quick
```

Plan and pass marks: reports/findings-20261210-steer.md.

### M5 ablations

`python -m chatel m5 reports/m3-*.json` grows a word coupling from the Olvasó's own felt changes (no lexicon) and
compares it with the fixed NRC coupling offline. The m3 arm `prosody` is `steer` plus a sampling temperature that
follows the same state. Pass marks and results: reports/findings-20261212-m5.md.

## Findings so far

**Phase II summary: [reports/phase2-findings.md](reports/phase2-findings.md)** (also as a
[Claude Doc](https://claude.ai/artifact/A76YcQ4q99ia4s1Xj4dKyB)).

The Olvasó's own state reaches the words, but only through the mouth's insides. Choosing among the mouth's words
does not carry it: the big live run with Laguna as the mouth was a clean null (+0.015 [-0.010, +0.045], 81 points),
while a told label did show. Steering does: its self-read steadiness scales a shaky-or-calm direction in a local
Qwen2.5-0.5B, and a blind Nemotron rater hears it (rated ease -0.149, -0.124 and -0.127 on three sets of seeds, each
CI below 0; the unsteered mouth is null). Asked "how are you?", its answer follows what it lives (M4, rho 0.67), and at
multiplier 12 it does so even against a false label in the transcript. In the M5 ablations a learned word coupling
does not replace the fixed lexicon, and a sampling temperature that follows the state adds nothing that can be told
from 0. Written up in `reports/`: `findings-20261209-m1.md`, `-m2.md`, `-m3.md`, `-innerlife.md`,
`findings-20261210-measure.md`, `-m3big.md`, `-steer.md`, `findings-20261211-m4.md` and `findings-20261212-m5.md`.

**Phase I summary: [reports/phase1-findings.md](reports/phase1-findings.md).**

Written up in `reports/`: `findings-20261205-run1.md` and `-run2.md` (step 4: plain Qwen against Qwen with an
Olvasó) and `findings-20261205-introspect.md` and `-introspect2.md` (the introspection experiments; the second run
with the felt sense).

## Licence and credits

MIT. Built on [endolexis](https://github.com/csikiati/endolexis), the engine and theory of the Olvasó. The ChatEL
code was developed with AI assistance (Claude, Anthropic).

