# Self-recognition, measured fairly: third introspection run

Run: `introspect-20261206-202529` · qwen2.5:3b · 4 English scripts × 3 seeds × 20 turns = 12 conversations,
240 Olvasó turns with 3 candidates each. Same seeds as run 2, so sections 1 and 2 repeat run 2 exactly; only the
new paired test is new.

## Short answer

**It recognises its own words only after it has said them.** When it chose, the answer it kept was no more
familiar to it than the candidates it turned down (AUC 0.48, chance). By the end of the conversation, its own
answers are more familiar than their siblings from the same turn (0.58 [0.51, 0.65], p = 0.002, controlled for
length and word frequency), and the gain from choosing to the end is clear (0.60 [0.54, 0.67], p < 0.001). This
is memory of its own speech (it hears its chosen answer as "self"), not a sense of "this is mine" at the moment
of choosing.

## The paired test

Per turn: the share of turned-down candidates more surprising than the kept one (0.5 = chance). 95% intervals
from a two-level bootstrap, p from a permutation test.

| Read by the Olvasó | Controlled for | AUC [95% CI] | p |
|---|---|---|---|
| at generation | none | 0.47 [0.40, 0.54] | 0.25 |
| at generation | length, word frequency | 0.48 [0.41, 0.55] | 0.50 |
| at generation | + selection score | 0.50 [0.43, 0.56] | 0.90 |
| at the end | none | 0.56 [0.49, 0.63] | 0.03 |
| at the end | length, word frequency | **0.58 [0.51, 0.65]** | **0.002** |
| at the end | + selection score | 0.52 [0.44, 0.59] | 0.49 |
| end minus generation | (change per candidate) | **0.60 [0.54, 0.67]** | **< 0.001** |

The old pooled AUC (own vs all rejected, 0.53) hid this: pooling mixed turns, and length worked against it
(within a turn, longer candidates are slightly *less* surprising at the end, −0.20 per log word).

## Reading it

- At generation, chance: the bridge does not pick by familiarity, so the earlier worry that the choice makes
  "recognition" true by construction does not hold here.
- At the end, above chance, and all of it appears after the choice. The simplest explanation: the chosen answer
  was read back as its own speech, and the engine's word memory kept it.
- The "+ selection score" row at the end falls to 0.52. That control is very strict: the kept answer is by
  definition the one with the highest score in its turn, so the score absorbs almost anything tied to being the
  kept one, including the read-back. It does not show the effect is spurious, only that this design cannot split
  them.

## Next

A control that separates memory from ownership: read one rejected candidate back as "self" too (or the kept one
as "file"), and see whether familiarity follows having *heard* it or having *said* it.
