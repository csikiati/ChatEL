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
