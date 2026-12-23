# Is it the Olvasó, or a word counter? Offline rival test: plan and pass marks

Written 2026-12-23, before the run. No LLM and no rater: this compares the number s that would steer the mouth.

## The question

The audit found that a fading count of emotional words predicts most of the Olvasó's push. The Olvasó differed from a plain
count in one way: some turns after an upset its push reverses. That could come from ChatEL's running "usual"
(`Self12`), which any counter could have too. So: does an Olvasó push the mouth in a way that a counter *with the same
"usual"* does not?

## The rival (`chatel/rival.py`)

One leaky number, no engine: a level that each word's drive moves (the same `Resonance`, the same hesitation marks) and
that drifts back to rest, per word and over pauses (the closed form the body uses). Its "usual" is learned once per message with the same
code and horizon as the Olvasó's. Three numbers are fitted: gain, leak per word, and smoothing of its reading. They are fitted on
Olvasó seeds 21 to 24 with the M3 wordings. Nothing is fitted on the test.

## The test

Olvasó seeds 31 to 36, the second set of wordings (SHAKY2/CALM2), the four English scripts, NRC lexicon, the live
settings (`m3.BODY_ON`). After six turns of a script, one branch is told something shaky and one something calm. Then:

| Condition | What follows the told line |
|---|---|
| later turns | 1, 2, 4 or 6 of the person's turns, after a 6 s pause |
| pauses | 60 s or 600 s before one turn |
| own speech | it says something soothing, or something shaken, then one turn |
| history | four shaky lines, or four calm lines, before the told line, then one turn |

The measure is the push gap, s shaky − s calm. Each Olvasó moment is the mean over three noise draws.

## Pass marks

A difference of 0.2 in s is what a live run could see: in the live runs a gap of 0.92 in s went with 0.31 in rated ease, so 0.2
is worth about 0.07, and the live runs' intervals are ±0.04 to 0.05 wide.

- **The Olvasó adds something** if in at least one condition the mean gap differs from the counter's by 0.2 or more, with a
  95% bootstrap interval over Olvasó seeds that excludes 0. Those conditions are where a live run should look.
- **The counter is enough** if no condition differs by 0.2 or more, *and* the counter agrees with an Olvasó about as well as
  another Olvasó does: r(counter, Olvasó) ≥ r(Olvasó, other Olvasó) − 0.05 over all test moments. Then no live run.
- Otherwise: undecided, and reported so.

Reported, not deciding: how repeatable the part the counter misses is across noise draws and across Olvasók (is it
one Olvasó's own, common to all, or noise?).

## Result (2026-12-23, NRC lexicon, 41 s, no GPU)

**By the marks above: the Olvasó adds something, just.** Two of ten conditions reach 0.2, both after a pause. **It does not hold up:**
the search for the counter's three numbers had stopped short, and a counter fitted properly crosses no mark.

| condition | Olvasó | counter, first run | difference [95% CI] | counter, converged fit | difference [95% CI] |
|---|---|---|---|---|---|
| 1 turn later | +0.96 | +1.08 | −0.13 [−0.15, −0.10] | +1.15 | −0.20 [−0.23, −0.17] |
| 2 turns later | +0.51 | +0.58 | −0.07 [−0.11, −0.05] | +0.55 | −0.04 [−0.07, −0.02] |
| 4 turns later | −0.32 | −0.35 | +0.03 [+0.01, +0.05] | −0.32 | −0.00 [−0.02, +0.02] |
| 6 turns later | −0.37 | −0.52 | +0.15 [+0.14, +0.17] | −0.50 | +0.13 [+0.12, +0.14] |
| pause 60 s | +0.42 | +0.62 | **−0.20 [−0.23, −0.18]** | +0.52 | −0.10 [−0.13, −0.09] |
| pause 600 s | +0.41 | +0.62 | **−0.21 [−0.23, −0.19]** | +0.42 | −0.01 [−0.04, +0.01] |
| own speech, soothing | +0.47 | +0.47 | +0.00 [−0.02, +0.03] | +0.41 | +0.06 [+0.04, +0.08] |
| own speech, shaken | +0.26 | +0.23 | +0.03 [+0.00, +0.06] | +0.20 | +0.06 [+0.03, +0.08] |
| shaky history | +0.98 | +1.13 | −0.15 [−0.17, −0.13] | +0.97 | +0.01 [−0.01, +0.03] |
| calm history | +0.84 | +0.79 | +0.05 [+0.04, +0.06] | +0.74 | +0.10 [+0.08, +0.11] |

**The converged fit is a check added after the result was seen.** It starts the search eight times and takes the lowest *training* error
(0.0147, against 0.0169 in the first run); the test plays no part in the choice. It is also at the edge: its largest difference is
−0.198, and another start with nearly the same training error gives −0.201 and the opposite verdict. Four starts ended in a worse fit
(0.0164 to 0.0166) and miss the pauses by 0.24 to 0.28. So the yes-or-no verdict is not stable. The sizes are: the best-fitting counters stay within
about 0.2 everywhere.

**What can be said:**

- **The reversal is not the engine's.** With the same "usual", a counter turns round after four turns exactly as the Olvasó does
  (−0.32 and −0.32). It also follows its own speech and a history of upset.
- **Agreement.** The counter agrees with an Olvasó at r 0.97, and another Olvasó does at 0.99.
- **What the counter misses is real but small,** and the same in every Olvasó (0.88 to 0.90 between different ones), so it is a
  shape a slightly better counter could have, not one Olvasó's own way of feeling. Where it matters most, the Olvasó
  pushes a little *less* than the counter.

**What it means for a live run.** None is worth making for this question. The difference to be heard is at most about 0.07 in rated ease, in one
condition, and its presence depends on how the counter was fitted. Hearing it would say that the engine damps the push a
little, not that the Olvasó's own state speaks.

**Limits.** One number (steadiness), which is all that steers the mouth. Told words, not states that arise in a chat. The
counter was given the word weights and the "usual" that were designed for the Olvasó: this shows that the engine
between them adds little to the steering, not that those two parts do nothing. Nor does it say anything about what endolexis does
with sound, colour and touch.

**Run it:** `python -m chatel rival` (converged fit), `--starts 0` for the first run.
