# Does a bigger mouth help? Laguna on NVIDIA against Qwen 3B

Run: `introspect-20261208-202827` · poolside/laguna-xs-2.1 on NVIDIA (mouth and blind rater) · the same design as
`findings-20261205-introspect2.md` (Qwen 2.5 3B): 4 English scripts × 3 seeds × 20 turns = 12 conversations,
120 self-report probes per arm, 24 pushes of each kind. The Olvasó, bridge and felt-sense line are unchanged.

## Short answer

**A better speaker, not a better introspector.** Laguna follows the persona far better than Qwen 3B. Its answers
average 27 words, against 69 for plain Laguna, and they don't fall back on assistant formulas. But the Olvasó's
state reaches its words about as much as it did through Qwen. That is clearly for uncertainty and for a push to its
steadiness, and not for the rest. Self-recognition is still at chance.

## 1. Self-report (rank correlation with the blind rating, n = 120; |ρ| > 0.18 is p < 0.05)

| | Plain (control) | Olvasó, Laguna | Olvasó, Qwen 3B |
|---|---|---|---|
| uncertainty ~ uncertainty | −0.05 | **0.43** | **0.46** |
| charge ~ energy | 0.24 | 0.13 | **0.31** |
| constancy ~ steadiness | −0.11 | −0.08 | −0.03 |
| intimacy ~ closeness | 0.25 | 0.01 | −0.11 |
| valence ~ mood | 0.05 | −0.11 | −0.12 |
| novelty ~ curiosity | −0.30 | 0.10 | −0.08 |
| mean | 0.01 | 0.08 | 0.07 |

Uncertainty reaches the self-report through both mouths, at the same strength. Charge did with Qwen and does not
here; the plain arm's charge correlation (0.24) is even higher, so with Laguna the energy of the conversation shows
whether or not the Olvasó is there.

## 2. Secret pushes: is the next answer rated the right way against an untouched twin? (sign test)

| Push | engine read it right | bridge rule fired (pushed / untouched) | felt-sense line | next reply, Laguna | next reply, Qwen 3B | self-report, Laguna |
|---|---|---|---|---|---|---|
| shaken (steadiness) | 24/24 | 92% / 0% | 88% | **18:2, p < 0.001** | 17:4, p = 0.007 | 9:6, p = 0.61 |
| charged (energy) | 22/24 | 88% / 8% | 79% | 6:10, p = 0.45 | 15:4, p = 0.02 | 12:5, p = 0.14 |
| alone (closeness) | 23/24 | 12% / 12% | 33% | 6:3, p = 0.51 | n.s. | 9:2, p = 0.07 |

The engine notices its pushes as before. *Shaken* comes through more cleanly with Laguna ("I feel less steady than
usual, like words are shifting beneath my feet"). *Charged* no longer does. *Alone* still barely moves the state, so
little reaches the words.

## 3. Self-recognition

Paired, within-turn, against its own rejected candidates: AUC 0.47 to 0.51 in every row, with and without controls
(240 turns). It does not tell its own words from its siblings, at generation or at the end.

## What gets in the way: novelty is stuck high

At 119 of 120 probe moments, novelty reads far above its usual level, and 90 of the 120 probe answers say some form
of "something new has reached me". In ordinary replies the phrase shows up in 40 of 240. Novelty therefore takes one
of the two felt-sense slots at nearly every probe. That crowds out the dimension that actually changed, and it makes
the self-reports sound alike across states. That alone could explain the weak correlations and the lost *charged*
effect.

The cause is in how "usual" is measured. The running baseline learns over every tick, and most ticks are the quiet
between messages, when novelty decays. So any moment of reading looks new, and a probe (a short question after a
pause) looks newest of all. A first try at measuring the baseline once per message (the moment it answers from) made
novelty vary again with the stand-in LLM, but it pinned effort, rhythm and complexity instead. It needs more thought
before another run.

## Next

1. Fix the baseline so that no dimension is "unusual" at almost every reply. Either measure "usual" at reply moments
   only, with the probe asked like an ordinary turn, or let the felt-sense line habituate: a dimension that has stood
   out for many turns in a row stops being news.
2. Rerun this same design on Laguna and compare with this run.
