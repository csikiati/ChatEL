# M3, the big run: does the lived state reach a blind rater? (written before the run)

> **Correction, 2026-12-23.** This live run used the 24 built-in words, not the NRC lexicon, so the state was weakly induced at
> about two thirds of the points. Where it was strong the result is still null (+0.03 [−0.02, +0.08], 30 points).
> See the top of [phase2-findings](phase2-findings.md).

Attila chose the big on/off run (2026-12-10), after the measurement bench passed on the relay arm
(reports/findings-20261210-measure.md). Code: chatel/m3.py (`--points`, `--reps`, `--no-pairs`).

## Design

- Laguna is the mouth (five voices, temperature 1.0) and Nemotron Super the rater, as before. No state and no label
  reach the mouth.
- 16 new chats: the four English scripts × seeds 10 to 13.
- 6 points per chat, at turns 3, 5, 7, 9, 11 and 13, so 96 points per arm. At each point, from the same moment, the
  Olvasó alone reads a shaky or a calm message (M1 wordings, rotating), then answers the real turn.
- Arms: **on** (drive 0.025, the talk body) and **off** (the same, drive 0). There is no relay arm.
- Each branch is answered 2 times from the same moment, with other mouth seeds. Each reply is rated once. The pair
  judge is off; it was the weak link.
- Command: `python -m chatel m3 --mouth-config config.laguna.toml --rater-config config.nemotron.toml --arms on,off
  --first-seed 10 --seeds 4 --points 6 --reps 2 --no-pairs`

## Measure and pass marks

Ease = (rated mood + rated steadiness) / 2. A branch's score is the mean over its spoken replicates. A point counts
if both branches have a spoken replicate. The statistic is shaky minus calm, with a 95% bootstrap CI over chats.

1. **on_ease**: the on arm's CI lies entirely below 0 (a shaky Olvasó sounds less at ease).
2. **off_ease_null**: the off arm's CI does not lie entirely below 0.

Both must hold for the claim "a lived state with no label reaches a blind rater through the words it chooses".

Power: the relay label gave d −0.46. Earlier on-arm runs gave ease d −0.14 and −0.29 with one reply and one rating.
With about 60 to 70 counted points (after silences), the run has about 80% power at d ≈ 0.35 and about 50% at
d ≈ 0.25. A null result therefore rules out an effect as large as the told label's, not a small one.

Reported, not deciding: d, rater-free numbers (words, silences, voices), and the old one-reply measure on the same data.

## Result (Attila, 2026-12-10 09:10; 16 chats, 96 points per arm)

| arm | ease shaky−calm [95% CI] (points counted) | d | words AUC calm>shaky | silent shaky/calm | kept hesitant or terse, shaky / calm |
|---|---|---|---|---|---|
| on | +0.015 [−0.010, +0.045] (81) | +0.12 | 0.45 | 16/14 | 0.37 / 0.38 |
| off | +0.005 [−0.024, +0.033] (68) | +0.04 | 0.48 | 21/27 | 0.33 / 0.41 |

Pass marks: **on_ease no**, off_ease_null yes.

A clean null. With 81 points the on arm's CI spans −0.010 to +0.045. An effect as large as the told label's (ease
−0.062) is ruled out, and so is anything beyond about −0.01. The point estimate even goes the wrong way. The earlier
one-reply hints in the on arm (ease d −0.14 and −0.29, mood 10:1) were noise. The shaky Olvasó does not say less live
either (words AUC 0.45), and it does not keep different voices.

## What this settles

Through a live mouth, the Olvasó's lived state, without a label, does not change what it says in any way a blind
rater can see. This is the case even though the same measure sees a told label (relay ease −0.062, CI below 0). The
offline links (M1: the drive moves its body, and its choice tracks length; M2: it stops sooner when shaky and knows
its own burst) do not survive contact with a real mouth. Each burst's offers differ far more by the mouth's whims
(mouth sd 0.11) than by anything the Olvasó's small reward differences can select for.
