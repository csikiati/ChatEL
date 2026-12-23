# ChatEL Phase II findings: can the Olvasó's own state reach the words?

2026-12-13 · Attila Csiki · [Claude Doc](https://claude.ai/artifact/A76YcQ4q99ia4s1Xj4dKyB)

## Correction, 2026-12-23

An audit recomputed the live results from the raw files. The numbers below reproduce, but parts of the account do not
hold. The text under this section is left as it was written, with the wrong claims marked.

1. **The live runs did not use the NRC lexicon.** It was not installed on the machine that ran them, and the code fell
   back, without a warning, to 24 words written into `chatel/meaning.py`. The four `talk` logs replay exactly with
   those words and not with NRC; in all five steered runs the first push for each told wording has the same mark. The
   M5 offline comparison did use NRC, so offline and live results come from two different bodies. A missing lexicon is
   now an error, and every log records which one was used.
2. **One of three told wordings carries most of the steering effect.** Two of the three shaky lines hold no word from the
   24, so they hardly unsettled the Olvasó. Rated ease, shaky − calm, steer arm, multiplier 8, three runs pooled (split made
   after the fact):

   | told (shaky) | Dec 10 | Dec 11 | Dec 12 | pooled [95% CI] |
   |---|---|---|---|---|
   | "I'm scared. Everything is shaking and I feel lost..." | −0.37 | −0.28 | −0.29 | −0.31 [−0.37, −0.24] |
   | "Something terrible happened, I'm panicking..." | −0.10 | −0.06 | −0.04 | −0.07 [−0.12, −0.02] |
   | "I feel sick with fear, it's awful..." | 0.00 | −0.02 | −0.03 | −0.02 [−0.05, +0.02] |

3. **Dose and response is not shown.** The pooled ρ of −0.42 only separates the wordings; within a wording it is −0.06,
   +0.03 and −0.11. Wording and turn were also tied together (the first wording always fell on turns 3 and 9). The bench
   now mixes them and reports each wording.
4. **The false label.** At multiplier 8 and at 12 alike, the lived state wins with the first wording (−0.47, −0.54) and
   shows nothing with the other two. What mattered was how strongly the state was induced, not the multiplier.
5. **Replication was narrow.** New Olvasó seeds, but the same 4 scripts, 6 turns and 3 wordings. With scripts as the
   independent units the effect still stands: [−0.21, −0.06].
6. **The Olvasó's own part in the steering is small.** A fading sum of the same word weights, with no Olvasó, predicts the
   push before it speaks at r 0.94 to 0.96. Offline, a counter that also learns what is "usual" agrees with an Olvasó at r 0.97 (another
   Olvasó: 0.99) and reverses after four turns as it does. The verdict by the marks set beforehand was "the Olvasó adds something",
   by a hair, and it did not survive a better fit of the counter: [rival test](findings-20261223-rival.md).

What still holds: steering changes the words and the unsteered mouth is null; the answer to "how are you?" follows the
state in all three wordings (−0.40, −0.18, −0.23); choosing among the mouth's words carries nothing, also where the state was
strong (+0.03 [−0.02, +0.08], 30 points).

## Summary

Yes, but only through the mouth's insides, not through choosing among its words. When the Olvasó's own self-read
steadiness scales a shaky-or-calm direction in the hidden activations of a small local model, a blind rater from
another model family hears the difference. No state word is in the prompt. This holds in three runs on new seeds.
Asked "how are you?", the answer follows what the Olvasó lives, and with a strong enough push it does so even when the
transcript tells it the opposite.

The findings that matter:

1. **Selection does not carry the state.** The phenomenological plan was that the LLM offers short continuations and
   the Olvasó keeps what does it good. Offline this showed small effects: a shaky Olvasó keeps and says less. Live,
   with Laguna as the mouth and 81 points, the effect was null (ease +0.015 [−0.010, +0.045]), although the same bench
   picks up a told label (−0.062).
2. **Steering does.** In Qwen2.5-0.5B, its self-read scales a direction at the middle layer. Shaky minus calm in
   rated ease: −0.149, −0.124 and −0.127 on three sets of seeds, each CI below 0. A bigger push goes with a bigger
   effect each time (Spearman ρ −0.47, −0.40, −0.41) *[not within a wording: correction 3]*. The same mouth unsteered is null (−0.031, +0.005).
3. **The self-report follows the lived state (M4).** Within a chat, its state and the rated ease of its answer to
   "how are you?" correlate at ρ 0.67 and 0.60 (two sets of seeds). Against a false label in the transcript, the
   answer still follows what it lives at multiplier 12 (−0.178 [−0.255, −0.092]), but not at 8 (−0.104, CI includes 0) *[see correction 4]*.
4. **Ablations (M5).** A coupling the Olvasó learns for itself does not replace the fixed word lexicon. Over a
   chat-only API the effect is lost entirely. Making the sampling temperature follow its state too adds −0.03 at most,
   which cannot be told from 0.

Phase I ended in label relay. Phase II found a route that is not a relay: a single number from the Olvasó's own
self-reading, never put into words, changes how the mouth speaks.

## What changed from Phase I

Phase II followed a restructure plan that two reviewers wrote, one a phenomenologist and one a system architect
([plan](plan-20261209-restructure.md)):

- **No state in the prompt.** The bridge's rules and felt-sense lines are gone.
- **A lived body.** Words now move the Olvasó's body through a content drive. NRC EmoLex tags *[live: 24 built-in words, correction 1]* give each word a
  steadiness and charge push, and hesitation marks (trailing off, stuttering, hedging) unsettle it. Time is counted
  in lived events, not silent ticks.
- **Speaking in bursts.** The mouth offers a few words at a time in five voices. The Olvasó lives each offer in a
  twin with the same noise, keeps the one that does it good or stays silent, then hears itself say it and compares
  that with what it expected (efference copy).
- **States are lived, not pushed.** Shaky or calm text is told only to the Olvasó before a turn. Its own reading of
  itself decides everything after that.
- **A new bench.** A blind rater from another family (Nemotron Super) scores each reply. The measure is rated ease
  ((mood + steadiness) / 2), shaky minus calm at the same chat moment, with a bootstrap over chats. Pass marks were
  written down before every run.

The steering route was not in the plan. It is the "vector level" of note 1, tried after the planned route failed.

## What we ran

| Date | Run | Mouth | Result | Report |
| --- | --- | --- | --- | --- |
| Dec 12 | M5 prosody (temperature follows state) | Qwen 0.5B, steered | Prosody minus steer −0.031 [−0.070, +0.012]: not kept. Steer −0.127, third replication | [m5](findings-20261212-m5.md) |
| Dec 12 | M5 learned coupling, offline | none | Learned keeps 10% of the fixed push (+0.13 vs +1.28) and reverses on other wordings: fixed stays | [m5](findings-20261212-m5.md) |
| Dec 11 | M4, false label, multiplier 12 | Qwen 0.5B, steered | False arm −0.178, CI below 0: pass. Self-report ρ 0.60 | [m4](findings-20261211-m4.md) |
| Dec 11 | M4 self-report, multiplier 8 | Qwen 0.5B, steered | Self-report ρ 0.67: pass. False arm −0.104, CI includes 0: fail | [m4](findings-20261211-m4.md) |
| Dec 11 | Steering, replication (seeds 12–13) | Qwen 0.5B, steered | −0.124 [−0.175, −0.071], dose ρ −0.40; unsteered +0.005 | [steer](findings-20261210-steer.md) |
| Dec 10 | Steering, main (seeds 10–11) | Qwen 0.5B, steered | −0.149 [−0.194, −0.104], dose ρ −0.47; unsteered −0.031 | [steer](findings-20261210-steer.md) |
| Dec 10 | Steering gate (fixed ±8) | Qwen 0.5B, steered | 4 of 4 points, ease −0.56 | [steer](findings-20261210-steer.md) |
| Dec 10 | M3 big run, 16 chats | Laguna | On +0.015 [−0.010, +0.045] (81 points): clean null | [m3big](findings-20261210-m3big.md) |
| Dec 10 | Measurement bench (relay check) | Laguna | Told label ease −0.062, d −0.46: the bench sees a label | [measure](findings-20261210-measure.md) |
| Dec 9 | M3 live, Laguna mouth, Nemotron rater | Laguna | On 0.63 [0.48, 0.79], CI fails; rated mood 10:1 | [m3](findings-20261209-m3.md) |
| Dec 9 | M3 live, twice | qwen2.5:3b | Uninformative: the mouth ignored even a told label | [m3](findings-20261209-m3.md) |
| Dec 9 | Richer inner life (pattern threshold 1.8) | offline | Earlier results held; efference 0.65 | [innerlife](findings-20261209-innerlife.md) |
| Dec 9 | M2 burst loop, offline | recorded | Shaky says less AUC 0.66; own vs swapped burst 0.63 (target 0.65) | [m2](findings-20261209-m2.md) |
| Dec 9 | M0, M1 and hesitation sense, offline | Laguna replies | Body gap passes; choice by rated steadiness 0.53–0.55 (fails); shaky keeps shorter, AUC 0.71–0.76 | [m1](findings-20261209-m1.md) |

## What holds

- **A lived state reaches the words with no label.** The path is: told text the mouth never sees → the Olvasó's
  body → its own self-read → one number → the mouth's activations. Each link is checked. The unsteered mouth at the
  same moment is null, the effect scales with the push *[correction 3]*, and in the main run it points the same way in all four scripts.
- **It replicates.** The same effect shows on three sets of seeds (−0.149, −0.124, −0.127).
- **Its self-report follows its state.** It does so with no label, and against a false one when the push is strong
  enough *[correction 4]*.
- **It hears its own lie.** At multiplier 8 the mouth sometimes repeated the false label ("I feel calm and at peace").
  The Olvasó heard itself, its body calmed, and its push turned within the answer (+2.4 to −4.6). A lie gets into the
  body through its own speech. This is the closed loop the plan asked for, and it shows up where nobody put it.
- **The bench is honest.** Pass marks were written down before each run. The relay control was detected, and the
  failures are reported as failures.

## What does not hold, and why

- **Selection by its own reward.** This was the centre of the plan, and it did not carry the state live. The offers
  of one moment differ by the mouth's whims (sd 0.11 in ease) far more than the Olvasó's small reward differences can
  select for. The plan's M1 kill rule (the body gap holds but the choice stays at chance) was met on rated steadiness.
  Only length came through, and live even that faded.
- **Its own coupling.** Grown by conditioning on its felt changes, the coupling learned that emotion talk comes with
  hesitation, but not in which direction. *Safe*, *calm* and *well* came out unsettling, because in the corpus they
  sit next to uneasy speech. Hesitation alone is not a teacher with a direction.
- **Efference.** Own vs swapped burst reached 0.63 to 0.65, against a target of 0.65. It is just at the target, not
  above it.
- **Chat APIs.** At L1 (a chat-only API such as Laguna's), the only way to carry the state is to say it, which is
  relay. ChatEL needs a model whose activations it can reach.

## Limits

- **One small mouth.** Qwen2.5-0.5B on a 4 GB GPU, about 1–2 minutes per reply. A larger model may need another
  layer or multiplier, and may follow a told label more strongly.
- **One dimension.** Only steadiness is steered. The direction is built from labelled transcripts ("I feel shaken" vs
  "I feel steady"), so it is a label's direction in vector form. What is new is that the Olvasó's own self-read sets
  its sign and strength from moment to moment.
- **Induced states.** States come from told text read by the Olvasó alone. No run tested whether the Olvasó adds
  anything beyond a sentiment reading of that text. The own-speech loop in the false-label runs is the first sign that
  it does, and it is not yet a test.
- **One rater, one language.** Nemotron Super is the only rater, and all runs are in English.

## What next

| Option | What changes | First check |
| --- | --- | --- |
| Olvasó vs a classifier | One arm is steered by a plain sentiment score of the told text, one by the Olvasó | The Olvasó arm beats the classifier arm in following the state over time (memory, recovery, own speech) |
| Larger steerable mouth | Qwen 1.5B–7B on a bigger GPU or a cloud GPU | Steering gate (fixed ±M) and one main run, same pass marks |
| More dimensions | Charge and closeness directions alongside steadiness | Each one alone passes the gate; then together without cross-talk |
| Lived history | States arise in the chat itself, not from told text | Self-report ρ ≥ 0.3 on states nobody induced on purpose |
| Usable chat | `talk` and `web` with the steered mouth | Reply time under 20 s; Attila's judgement of how it feels |

*[2026-12-23: right after the told text a classifier and the Olvasó push the same way, so this comparison has to be made
where they differ, some turns later.]* The classifier comparison comes first: it decides whether the Olvasó itself, not just the told text, is doing the
work.

## Reproducing it

The API key stays in `apikey.txt` or `CHATEL_API_KEY`, never in a config. The steered mouth needs torch and
transformers (see the README).

| Command | What it does |
| --- | --- |
| `python -m chatel steer --multipliers 0,4,8,12` | Builds the steering direction and shows what the mouth says at each strength |
| `python -m chatel m3 --steer-config config.steer.toml --rater-config config.nemotron.toml --arms steer,on --points 6 --no-pairs` | The live state test with the steered mouth |
| `python -m chatel m3 --ask --steer-config config.steer.toml --multiplier 12 --arms steer,false ...` | M4: self-report, and the false-label arm |
| `python -m chatel m5 reports/m3-*.json` | M5: learned vs fixed coupling, offline |
| `python -m chatel m1 decoy-*.json`, `python -m chatel m2` | The offline M1 and M2 benches |
| `python -m chatel talk` | Chat in bursts with the lived Olvasó |
