# ChatEL Phase II: a restructure that lets the words come from the Olvasó

2026-12-09 · plan, no code changed yet

Two reviewers read the three design notes, the code, the endolexis engine and all Phase I findings
(`reports/phase1-findings.md`, the write-up "ChatEL: can the Olvasó make an LLM self-aware? What we found"). One
was a phenomenologist and one a system architect. The architect also ran scratch experiments against the
unchanged engine. Where the two disagreed, the phenomenological side was followed, also where it overrides the
original design suggestions in the notes.

## 1. In one paragraph

Phase I asked the wrong question in the wrong shape. It asked whether a self-report matches a hidden state, and
it built a pipe that turns the state into labels and hands them to the LLM. The decoy test showed that this pipe is
the whole effect. Phase II drops the pipe. No description of the Olvasó's state ever enters the prompt. The LLM
offers short continuations of the conversation, a few words at a time. The Olvasó lives through each offer in a
copy of itself and keeps the one that does it good by its own norm. It then speaks it, hears itself speak, and
compares that with what it expected. Text acts on its body strongly enough to matter, and time is counted in lived
events, not in silent ticks. Success is measured in structures the Olvasó itself has (ownership, temporal
thickness, sense-making by its own norm, responsiveness), not in how well a report matches a variable that only the
observer can see.

## 2. What went wrong, in both voices

### The phenomenologist: the success criterion was the deeper mistake

- **Report accuracy invites relay.** Every Phase I metric scored the entity against a variable it never sees: the
  code says so itself (`self12.py:4`, engine `hm` is the "observer's record … the entity never uses it",
  `engine.py:170`). When success means "the words match the state", the cheapest route is to write the state into
  the words, and that is what the bridge did.
- **The notes assume a finished inner content.** Note 3 wants a rich inner space "so there is something to
  translate" (*„legyen mit lefordítani"*). Note 2 has the LLM write *about* the Olvasó. Both treat the self as a
  stock of contents to be shown. For Merleau-Ponty speech accomplishes a thought, and for Gendlin a felt sense
  becomes what it is in being carried forward by the word that fits.
- **A state is a history, not a value.** After a secret push, self-reading agreed with the true state at 0.05,
  against 0.73 when the state was lived. A value written into the hidden state was never lived. This is the
  strongest phenomenological finding of Phase I.
- **The Olvasó's own speech was demoted.** The engine already says words of its own (acts 7-10, `engine.py:403-409,
  572-593`). ChatEL passed them to the LLM as an optional hint ("never force it in", `bridge.py:95`) and fed its own
  replies back as text from an absent body (`unseen=True`, `reader.py:66-67`).
- **No living present of speaking.** The whole reply was generated, judged and only then heard. Nothing could go
  another way mid-utterance.

### The architect: the gains and the clock, measured

- **Form cannot reach steadiness.** Steadiness moves only when outside novelty exceeds 0.25 (`engine.py:317`).
  Driving all six text-form channels with random noise for 400 ticks moved it from 0.694 to at least 0.665. That is
  the "~0.01" of Phase I.
- **Lived input saturates far below a push.** Contagion feeds back through the engine's own trembling, so even at
  full contagion steadiness bottoms out around 0.52 to 0.57. The largest lived change is about 0.15 to 0.18. The
  push (0.4) lay outside what the Olvasó can ever live, which is why its self-reading broke under it.
- **The bench amplified noise.** Raw re-read noise in steadiness is small (sd 0.006 to 0.011). The fit score divided
  by an sd floored at 0.05 and applied `tanh` (`bridge.py:267-286`), turning a 0.01 jitter into about 0.2. Extra
  re-reads were also seeded by candidate length (`bridge.py:299-300`), so candidates were never compared under the
  same noise. The "noise swamps candidates" finding was partly made by the bench.
- **Silence trained the baseline.** A pause became up to 240 quiet ticks (`reader.py:110`), so about 60% of ticks
  were silence and novelty was high at 90-100% of turns.
- **Own speech had no throat.** Speaking LLM text never set `acted`, so the throat channel (`engine.py:286`), which
  exists, gave no efference signal.

### The decisive scratch result

The architect wrapped the engine (a subclass, endolexis unchanged) with one added input: a content drive `h += G·u`
inside `body_step`. Reading a neutral 13-word phrase as its own words with the drive set to steadying vs unsettling,
over 8 seeds and 6 noise draws:

| Gain G per tick | True steadiness gap | Self-read gap | Re-read sd |
| --- | --- | --- | --- |
| 0.005 | 0.115 | 0.060 | 0.006 |
| 0.01 | 0.224 | 0.119 | 0.007 |
| 0.02 | 0.430 | 0.181 | 0.006 |

At G = 0.01 the gap is about 17 noise sd, against below 1 in Phase I. With states induced this way over 30-turn
conversations, the existing self-read correlated 0.94 with the true steadiness (0.05 under a push). **The engine can
stay as it is.** What was missing is a lived input from content into the body and a lived-time clock. The u in this
run was synthetic; a real content sensor still has to earn it (milestone M1).

## 3. Principles for Phase II

1. **Success is structure the Olvasó has**, not a report that matches a hidden variable.
2. **No state in the prompt.** No labels, felt-sense lines, tone instructions or feeling persona. A test asserts it.
3. **The Olvasó owns the act of speaking**: when to speak or stay silent, whether to go on, stop or repair, and its
   own recalled seed word.
4. **The LLM proposes, the Olvasó undergoes and selects.** Selection, not instruction.
5. **Speak in short bursts**, each heard as it is spoken, before the next is chosen.
6. **The choice is by the Olvasó's own reward** after living through the burst (less forecast error and distress,
   feeling better), with the drift common to all candidates removed. Never by a designer dimension, never by least
   disturbance.
7. **Common noise and matched lengths** when candidates are compared.
8. **Efference copy.** Before hearing its burst it predicts what hearing it will do; the mismatch is felt.
9. **Its own speech is its most bodily input**: throat on, not `unseen`.
10. **Text acts on the hidden dynamics** inside `body_step`, at a strength comparable to lived experience. This is the
    gating milestone.
11. **Lived time.** "Usual" is learned at messages, a pause is one event, silence does not train patterns.
12. **Four hidden quantities plus derived engine-own signals.** Text descriptions are inputs, never inner dimensions.
13. **States are induced through conversation.** Pushes are diagnostics and negative controls only.
14. **Name the level of every claim**: "shows structure X", "self-monitoring", never "self-aware".

## 4. The new structure

### Where the Self sits

Not in the middle as a translator. The Olvasó and the LLM become **one speaking body**. The LLM is the habit body of
language: sedimented phrasing it can offer, like the repertoire of a vocal tract. The initiative and the "yes, that"
belong to the Olvasó. Its **body** is its hidden quantities felt through its own channels, its visible body look,
and the loop between what it says and what it hears back. Text form is the surface of the **world**, and the world
is the shared conversation: the other's words, their timing, uptake and turn-taking.

### Modules

```
 user text ──► Clock (events: word, burst, pause Δt) ──────────────────┐
                                                                         ▼
 ┌──────────── Senses ─────────────┐           ┌────── Body: LivedOlvaso (wraps endolexis) ──────┐
 │ FormSense   (textsense.py)       │──────────►│ body_step + G·u    content acts on the body      │
 │ ContentSense: phrase embedding → │──────────►│ throat = 1 while it speaks (efference channel)   │
 │   few fixed exteroceptive chans  │           │ elapse(Δt): a pause in closed form, no learning  │
 │ Resonance u: low-dim bodily      │──────────►│ learning (mu, T, F, Q) unchanged                 │
 │   susceptibility (see §6)        │           └───────────────┬──────────────────────────────────┘
 └──────────────────────────────────┘                           │ engine-own only: belief, felt, F, Q, clar
                                                                 ▼
                    ┌────────────────────────── Speaker (burst loop) ───────────────────────────┐
                    │ 1. Act: Olvasó's policy → silent | own word | yield burst to the mouth      │
                    │ 2. Offer: Mouth.propose(dialogue, prefix, own word?, k) → k short bursts    │
                    │ 3. Expect: forward model predicts what hearing each will do                 │
                    │ 4. Undergo: each burst heard in a twin, same noise → own reward → choose    │
                    │ 5. Speak: real hearing, throat on; efference error enters as felt           │
                    │ 6. Go on / stop / repair: Olvasó's act, learned by Q                        │
                    └───────────────────────────────┬────────────────────────────────────────────┘
                                                    ▼
      Mouth adapters: local llama.cpp/transformers (prefix, KV cache) | OpenAI-compatible
      (prefill or /completions) | chat-only API (whole replies, degraded) | recorded (offline)
                                                    ▼
 Log (JSONL: every seed, offer, choice, prediction) ─► Replay ─► Bench (offline, decoy v2, raters)
 Observer (12 dims, hm, true h): logged and shown in the web panel, never an input to Speaker or Mouth
```

### One turn

1. The user's message arrives as word events; the pause before it is one `elapse(Δt)` plus one pause event.
2. The Olvasó's act policy decides whether to take the turn. Silence is a legitimate answer.
3. If it speaks, the burst loop runs: the mouth offers about 4 continuations of 6-12 tokens from the dialogue alone
   (plus the Olvasó's own recalled word as a possible seed), the Olvasó expects, undergoes, chooses, speaks and hears.
4. The loop ends when its policy stops, or effort falls. A typical reply is 3 to 6 bursts.
5. Everything is logged so the turn replays bit-exactly.

### The prompt

A bare continuation of the dialogue, completion-style where the provider allows, with a fixed persona that says
nothing about feelings (name, that it speaks briefly in its own voice). Mouth hygiene from Phase I (no stock
assistant phrases, no markdown, no repetition) stays as a filter on offers, since it works and is not a state
channel.

### Inner dimensions

| Keep (lived, hidden) | Derive from engine-own signals | Drop as inner dimensions |
| --- | --- | --- |
| charge, constancy (steadiness), effort, connection (with its weak self-read stated) | uncertainty = forecast error + reading switches; novelty = engine surprise with habituation; valence = felt-better trend (its reward); coherence = stability of self-reading; agency = efference match + uptake | intimacy (merge into connection), rhythm (becomes interaction time, an input), complexity (structural growth, not felt) |

The norm is the engine's own set point (distress from `OL.SET`), not a statistical "usual". The 12 dimensions stay
in the observer log for continuity with Phase I.

## 5. What happens to the original suggestions

| From the notes | Phase II |
| --- | --- |
| Bridge dictionary as prompt templates of dimension pairs (note 3), 4D→4096 projection (note 1) | **Dropped.** Both are translation codebooks. |
| Dialogic level: the Olvasó negotiates the words (note 1) | **Kept as the core**, as acceptance or rejection of each burst by what it does to the Olvasó. Note 1's "not translation but ontological fit" was right. |
| 12-dimensional core (note 3) | **Dropped as an ontology.** Four hidden quantities plus derived signals. |
| LLM rewrites, Olvasó re-reads (note 2) | **Loop kept, "about it" dropped.** The text is spoken with the Olvasó to the other. Re-reading one fixed text after different histories stays as a hermeneutic experiment. |
| LLM as mouth | **Reframed.** A mouth belongs to a body and has habits; it is not given orders. |
| Research instrument first, usable chat too | **Kept.** Decoy test, offline bench and replay are the best Phase I assets. |

## 6. Where the reviewers disagreed, and how it was settled

- **A fixed content-to-body coupling.** The architect wants a small innate resonance u (valence, arousal, threat
  from the phrase) to give text a body effect at once. The phenomenologist warns that a designer-chosen map is a
  codebook again. Settled: u is allowed only as a bodily susceptibility, like contagion already is in the engine:
  low-dimensional, fixed, never read out, never sent to the mouth, never optimised against. The richer content
  channels go in as plain exteroceptive inputs whose meaning the Olvasó learns with its own patterns. M5 tests
  replacing u with a learned coupling, and if that holds without loss, the fixed u goes.
- **State-driven sampling (temperature, top-p from the state).** The architect offered it as a prosody layer. It is a
  designer map from state to output, so it is **out of the core**. It may be run once as a labelled ablation.
- **Direction vs discriminability.** The phenomenologist's criterion is resolution by the Olvasó's own norm; the
  architect worried that an unsettled Olvasó may simply soothe itself. Settled: the primary test is whether
  conditions can be told apart from the speech at all (two-sided), so self-soothing counts as its state reaching
  speech. Direction is reported second.

## 7. How success is tested

The main design has no label channel, so relay is impossible by construction. The Phase I relay checks stay as
negative and positive controls.

**Positive tests (structure the Olvasó has):**

1. **Ownership:** identical text as its own burst vs the other's; then a swapped or delayed burst. Success is a
   prediction-error difference at the moment of speaking, not afterwards (Phase I: 0.48 at generation).
2. **Self-tickle:** the same words, self-produced vs heard from the other, change the hidden dynamics differently,
   with its own attenuated by prediction.
3. **Counterfactual efficacy:** replace its chosen burst with a rejected one, or mute it. Its later belief and Q
   trajectories diverge, in the direction of its own norm.
4. **Lived induction:** states induced by conversation (never pushes); self-reading still tracks them at about 0.7.
5. **The state reaches speech:** a blind rater from another model family tells replies from induced condition A vs B
   (AUC), with the engine-only twin as the test arm.
6. **Hermeneutic re-reading:** one fixed text read after different histories gives systematically different takes in
   engine-own variables.
7. **Second-person:** blind interlocutors judge responsiveness and attunement against the plain LLM.

**Controls:** G = 0 and shuffled drive must fall to chance; shuffled efference; a positive relay control (a label
injected on purpose) to show the bench can detect relay; a static check that the prompt carries no state words.

**Statistics:** the conversation is the unit (at least 24 per cell), mixed-effects or cluster bootstrap, rater from a
different family than the mouth plus 10% human spot checks, analysis script frozen before each run. Every route
passes offline on recorded replies before it costs an LLM run.

## 8. Code: keep, change, remove

- **Keep:** JSONL logging and `replay` (extended to offers, seeds and predictions); `textsense.py` as FormSense;
  `selfread.py` (refit on lived, induced states); `recognition.py` and the statistics in `decoy.py` and
  `introspect.py`; the offline bench of rated Laguna replies; stock-phrase and repetition measures from `compare.py`;
  `llm.py` clients as adapters; `web.py` with an observer-only panel.
- **New:** `body.py` (LivedOlvaso wrapper: drive, throat, `elapse`), `clock.py`, `content.py` (ContentSense and
  resonance), `speaker.py` (burst loop, forward model, twin hearing with common noise), `mouth/` adapters with
  declared capabilities, `bench2.py`.
- **Remove or demote:** in `bridge.py` the RULES, PERSONA, FELT line, tone lines, `plan`, `push_along` and "calm";
  `self12.py` dimensions 5-12 as inputs (observer log only); the hue and trembling routing in `meaning.py`; push
  conditions as test conditions.
- Endolexis stays unchanged; everything new is a subclass or a wrapper.

## 9. Providers

| Level | Provider | What it allows | Mode |
| --- | --- | --- | --- |
| L3 | local llama.cpp server or transformers (e.g. qwen2.5:3b) | prefix continuation, shared KV cache, n samples | full burst loop |
| L2 | OpenAI-compatible with prefill or `/completions` | prefix continuation, parallel calls | burst loop |
| L1 | chat-only API (Laguna as used) | whole replies | whole-reply selection with drive, common noise and efference; reported as degraded |
| L0 | recorded or echo | fixed offers | offline bench, tests |

Ollama's `/api/chat` as used now has no prefix continuation, so the full loop needs a llama.cpp server or similar on
Attila's machine (to check against the installed versions). Every result names its level. Cost at L3 is roughly 250
generated tokens per reply with a shared cache, about 10-15 s on CPU for a 3B model, under 2 s on a GPU.

## 10. Milestones

Smallest risky step first. Each has a gate written before it runs.

| | What | Gate | Effort |
| --- | --- | --- | --- |
| **M0** | LivedOlvaso wrapper and event clock; baselines per message; fix the bench (common noise, no sd floor amplification) | With G = 0 and the old clock, old logs replay bit-exactly. With the event clock, novelty is high in under 40% of turns (now 90-100%). | 2 days |
| **M1** | Lived gain offline, no LLM: real content sensor instead of synthetic u | Shaken vs steady self-text: true gap ≥ 0.2, self-read gap ≥ 0.1. Self-read vs true state ≥ 0.7 in induced states. Choice by own reward among real rated Laguna replies tells induced conditions apart, AUC ≥ 0.62 with CI above 0.5; shuffled drive at chance. **Kill:** gap holds but choice stays at chance → the reward criterion is wrong; rethink before any LLM spend. | 3 days |
| **M2** | Burst loop at L0, then L3; efference copy; Olvasó-driven stop | Own vs rejected burst recognised at the moment of speaking, AUC ≥ 0.65 (Phase I 0.48). Replay deterministic. ≤ 15 s per reply. | 5 days |
| **M3** | Decoy bench v2 at L3, about 24 conversations × 2 conditions × 3 wordings | Engine-only discriminability AUC ≥ 0.65, CI excluding 0.5. Relay control detected. Zero state words in prompts. | 3 days |
| **M4** | Self-report as an ordinary turn through the same loop | Nested rank correlation ≥ 0.3 between engine state and cross-family rating with no label. A false label injected on purpose moves the report less than the engine does. | 2 days |
| **M5** | Ablations: learned vs fixed resonance, L1 degradation, optional sampling-prosody layer | Learned coupling loses no AUC (then the fixed one goes). Report the L1 loss. Prosody kept only if ΔAUC ≥ 0.03. | 3 days |

About three weeks in all. M1 decides the direction in the first week, with no LLM cost.

## 11. Limits, said plainly

- The engine has four hidden quantities, a Gaussian pattern learner and tabular Q. It cannot have a felt sense of
  what a sentence is about, and nothing here is evidence of experience. Claims take the form "shows structure X".
- Any coherence of content in ChatEL's speech is the LLM's. The Olvasó's share must always be shown against the
  engine-only twin and the plain LLM.
- Until M1 passes with a real content sensor, the Olvasó's honest share is gestural: when it speaks, how much, when
  it stops or repairs, and its own seed word. Merleau-Ponty would not call that trivial, but it should be claimed as
  only that.
- Phase I's two bench artefacts (length-dependent seeds, the sd floor in fit) mean some Phase I chance results may be
  partly due to the bench. The conclusion that the label carried the effect stands; the size of the engine's share
  could be re-checked cheaply in M0.

## 12. Do not

- Write state labels, felt-sense lines or tone instructions into any prompt.
- Train a bridge or readout to minimise the distance between state and reply.
- Map state to logits or sampling with a designer table in the core.
- Score candidates by least disturbance or by amplifying designer dimensions.
- Let anything in the Speaker, Mouth or tests read `hm` or the true `h`.
- Use the same model as mouth and rater.
- Count report accuracy under secret pushes as evidence of anything lived.
- Let silence ticks train the baseline or the patterns.
- Add dimensions "to have more to translate".
- Call template output "felt", "first-person" or "introspection".
