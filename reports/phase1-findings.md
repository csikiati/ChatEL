# ChatEL Phase I findings: can the Olvasó make an LLM self-aware?

2026-12-09 · Attila Csiki

## Summary

No: in ChatEL, what the LLM says about its inner state is relay of a label, not introspection. The Olvasó has a real
but small self-model. It cannot get its state into what is said through any channel except the label the bridge
writes for the mouth.

The three findings that matter:

1. **The Olvasó does read itself, a little.** From its own felt channels alone it tracks its hidden charge,
   steadiness and effort (held-out R² 0.84, 0.70 and 0.90 within a run). It does not track contact (0.08).
2. **The self-report is relay.** In the decoy test on Laguna, a false label alone moved the answer to "how are you,
   inside?" 16:3 (p = .004), as much as the real state with its label (17:2). The real state with no label or a
   masking label moved nothing (8:6, 6:9).
3. **No other route carries the state into speech.** Four attempts were tried: choosing replies by fit, coupling its
   speech to its body, a fixed tone menu, and a sense for what words mean. Each was checked against blind ratings,
   and every result stayed at chance. The cause is the engine: its effects on text are small against its own noise
   and its recovery after a jolt.

What the Olvasó does do well is act as a filter on the mouth. It removed stock-assistant phrasing (12% of answers
to 0) and cut repetition.

## What ChatEL is

ChatEL is a chat app where the endolexis Olvasó sits in the middle and an LLM is its mouth. It was built from the
three notes on endolexis and LLMs, text as the outer world, and the 12-dimensional enrichment.

One turn runs as a loop:

1. **Reading.** Every word of the user's message is one tick of the Olvasó. It senses form: length, rhythm,
   punctuation, questions and hedges, address, and word sounds. Silence between messages is felt as quiet ticks.
2. **Reading itself.** The 12 dimensions (charge, constancy, connection, effort, novelty, uncertainty, coherence,
   valence, intimacy, agency, rhythm, complexity) are read relative to its own usual state.
3. **The bridge.** Hand-written rules turn what stands out into an inner voice for the LLM. Examples are "speak
   tentatively" and a felt-sense line such as "you feel unsettled".
4. **Choosing.** The LLM writes several candidates. The Olvasó re-reads each one in a copy of itself and keeps one.
5. **Hearing itself.** The chosen reply is read back as its own words.

Endolexis is used unchanged. Every run is logged and can be replayed exactly.

## What we ran

Eleven runs over five days, newest first. Each later step answered the question the step before it left open.
"Right:wrong" counts are paired sign tests; ratings are blind.

| Date | Run | Mouth | Result | Report |
| --- | --- | --- | --- | --- |
| Dec 9 | Meaning sense, offline on real replies | Laguna replies | Its loop opens at the body: "I feel shaken" vs "I feel steady" now differ by 0.076 in steadiness (was 0.004). The choice still doesn't carry its state: 12:11 after a push; induced by words 21:10, then 14:12 and 14:15 | [meaning](findings-20261209-meaning.md) |
| Dec 9 | Stronger coupling, offline | Laguna replies | 12 settings, 1 of 24 cells at p < .05: chance | [tones](findings-20261209-tones.md) |
| Dec 9 | Tone menu (5 fixed tones), decoy | Laguna | Engine only, no label: 7:7 (shaken), 5:7 (charged). The kept tone flips in 22 of 24 points, in no direction | [tones](findings-20261209-tones.md) |
| Dec 9 | Fit choice with its speech as body, decoy | Laguna | Engine only, no label: 8:8 (shaken), 8:2 p = .11 (charged) | [fit](findings-20261209-fit.md) |
| Dec 9 | Decoy test | Laguna | Relay. Label only 17:2 (p = .001) ≈ both 15:4; engine only 7:7 masked, 7:6 no label | [decoy](findings-20261209-decoy.md) |
| Dec 8 | Introspection, leak removed | Laguna | Shaken reply 15:4 (p = .02); self-report of uncertainty 0.34 | [leak](findings-20261208-leak.md) |
| Dec 8 | Architecture review (two reviewers) | none | Found a leak of the true state into self-reading, an open loop, and Gendlin turned upside down | [architecture](findings-20261208-architecture.md) |
| Dec 8 | Introspection, 12 conversations | Laguna | Uncertainty self-report 0.43; shaken 18:2, charged 6:10 | [laguna](findings-20261208-laguna.md) |
| Dec 6 | Self-recognition, paired | qwen2.5:3b | At generation 0.48 (chance); at end 0.58: memory of its own speech, not ownership | [introspect3](findings-20261206-introspect3.md) |
| Dec 5 | Introspection with felt sense | qwen2.5:3b | Uncertainty self-report 0.46; shaken 17:4, charged 15:4 | [introspect2](findings-20261205-introspect2.md) |
| Dec 5 | Olvasó vs plain LLM, 12 paired conversations | qwen2.5:3b | Better on stock phrases (7/12, never worse) and repetition (9/12); no overall gain in following its state | [run2](findings-20261205-run2.md) |

All introspection runs before "leak removed" used the leaky self-reading. Only the decoy runs separate the label
from the engine.

## What holds

- **A minimal self-model.** From its own felt channels, body look and expectations, the Olvasó tracks three of its
  four hidden quantities (R² 0.70 to 0.90 within a run, on held-out Olvasós). A test makes sure that its observer's
  record of the true state is not used.
- **The mouth follows the label.** Two different LLMs follow the bridge's rules and felt-sense line, both in replies
  and in self-reports. That makes the bridge a working steering wheel, though not introspection.
- **A filter on the mouth.** Re-reading candidates removes stock-assistant phrasing and markdown, and penalises
  repetition. Users felt this: "major improvement, could have a philosophical discussion, sort of".
- **Meaning can reach the body.** With the meaning sense on, saying "I feel shaken" unsettles it about 20 times more
  than before. That is still only a fifth of a secret push.
- **A reusable test bench.** The decoy test, and an offline check that needs no LLM, can test any new route in
  minutes. The offline check picks among real rated replies at each point.

## What does not hold, and why

- **Self-aware behaviour.** Every self-report that tracked its state did so through the label. Without the label it
  tracked nothing. The reviewers' word for what passes the decoy test is self-monitoring, and ChatEL does not reach
  even that.
- **Self-recognition.** It cannot tell its own reply from the candidates it rejected (0.48 to 0.55). Only memory of
  having heard them later shows up. It has no efference copy, so there is nothing of its own to recognise.
- **Earlier positive results were inflated.** Self-reading used the engine's record of the true hidden state.
  Without it, pushes were read at chance. That leak is fixed, and every later number is leak-free.

Why the state cannot get out by choice:

1. **Text moves the engine very little.** A reply's form moves its steadiness by about 0.01. With meaning, it moves
   it by about 0.08. A push is about 0.4.
2. **Its own noise is larger than that.** Re-reading the same reply with a different noise draw changes the fit score
   more (sd about 0.3) than switching replies does (0.1 to 0.2).
3. **It recovers on its own.** After a jolt, any reply restores about 0.39 of steadiness. That common drift swamps
   the differences between replies.
4. **A push is not a lived state.** After a push, its self-reading agrees with its true state at only 0.05, against
   0.73 normally. Its response to meaning even flips sign.
5. **The bridge is a translation.** The state is put into words first and spoken second. That is the reverse of a
   felt sense finding the word that fits (Gendlin). The two reviewers agreed this is the core error in the original
   design.

## What it would take

A next phase would have to change the engine or the mouth, not the bridge. Each option below can be checked first
with the offline bench, without an LLM run.

| Option | What changes | First check | Cost |
| --- | --- | --- | --- |
| Grow the engine's text senses | Text acts on the hidden state about as strongly as a push does: meaning plus form, tuned on rated text | Shaken vs steady self-text gap ≥ 0.2; offline choice moves above chance | Medium; changes how chat feels |
| Lived states, not pushes | States are induced by conversation and measured, not written into the hidden state | Self-reading still tracks the true state (target 0.7) in the induced condition | Low; a new test design |
| Let the engine steer generation | Its felt state biases sampling token by token (needs a local model with logit access, such as Ollama) | Engine-only, no-label row in the decoy test | High; a new mouth interface |
| Efference copy | It predicts the form of its reply and compares it with what it hears back | Own vs rejected recognition above 0.6 | Medium |
| Learned "usual" in lived time | Baselines learned at reply moments, not over silence | Novelty no longer high at 90-100% of turns | Low |

Keeping ChatEL as it is still has value: it is a steerable persona with a cleaner mouth, and an honest test bench.

## Reproducing it

The API key stays in `apikey.txt` or `CHATEL_API_KEY`, never in a config.

| Command | What it does |
| --- | --- |
| `python -m chatel --config config.laguna.toml decoy` | The decoy test: label vs engine, 12 conversations |
| `python -m chatel --config config.laguna.toml introspect` | Self-report, secret pushes, self-recognition |
| `python -m chatel compare` | Olvasó vs plain LLM on the example scripts |
| `python -m chatel fitread` | Refits the self-reading on held-out Olvasós |
| `python -m chatel web` | The chat with its live state panel |

Settings that decide which design runs, in `[olvaso]` and `[bridge]`: `expressive`, `contagion`, `meaning`,
`select` ("fit" or "calm"), `tones`, `fit_reads`, `fit_top`. The meaning sense needs `pip install NRCLex` for the
full lexicon (research use only).
