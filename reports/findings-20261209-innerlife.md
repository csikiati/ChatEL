# Findings 2026-12-09: a richer inner life (the pattern threshold)

Attila chose "richer inner life first" after the second live `talk` run. In that 7-turn chat the Olvasó formed
1 to 3 patterns.

## Why it forms so few patterns

The engine learns a new pattern only when a moment is far from all its patterns: on average 2.5 squared spreads
(`OL.THR`), on what it senses outside or on what it feels. A new pattern starts wide (variance 0.3) and narrows as it
learns.

**Phase I:** the old tick clock fed it hundreds of quiet ticks between messages, and those differ from words. It hit
the cap of 60 patterns in 20 turns (57, 60, 60 and 46 at 2.5).

**With the event clock:** a pause is one moment, so its life is words, and words look alike to it. It forms 5 to 13
patterns in 20 turns, and about 6 by turn 10.

**Patterns at turn 20 by threshold** (4 English scripts × seeds 1 and 2, Echo replies, M1 body):

| Threshold | Patterns at turn 20 |
| --- | --- |
| 2.0 | 8 to 29 |
| 1.9 | 8 to 38 |
| 1.8 | 12 to 50 |
| 1.7 | 15 to 59 |
| 1.6 | 17 to 60 (the cap) |

At every threshold it is still at about 6 to 7 by turn 10. Patterns grow late, once the first ones have narrowed.

## The rule, written down before checking anything else (2026-12-09, 19:25 Budapest time)

- **Choosing the threshold:** take the highest value, closest to the engine's default, at which every one of the 8
  scripted conversations reaches at least 10 patterns by turn 20 and none hits the cap. That is **1.8**.
- **Keeping it:** keep it only if the earlier results do not get worse.

| Result | Before | Kept if |
| --- | --- | --- |
| M1 gate 1, shaken vs steady gap | 0.264 true / 0.119 read | not lower than 0.2 / 0.1 |
| M1 gate 2, self-read in lived states | 0.68 | at least 0.65 |
| M1 length effect | AUC 0.73 | CI above 0.5 |
| M2 stopping | AUC 0.66 | CI above 0.5 |
| M2 felt efference | 0.63 | at least 0.60 |

It is a setting, `[olvaso] thr`, with 2.5 as the default, so older runs replay unchanged.

## Results at threshold 1.8: everything holds, and one result gets better

| Result | Before (2.5) | At 1.8 | Kept if | |
| --- | --- | --- | --- | --- |
| M1 gap, true / self-read | 0.264 / 0.119 | 0.264 / 0.119 | ≥ 0.2 / 0.1 | ✓ |
| M1 self-read in lived states | 0.68 | 0.69 | ≥ 0.65 | ✓ |
| M1 length, calm vs shaky | AUC 0.73 | AUC 0.72 [0.65, 0.80] (26.5 vs 18.1 words) | CI above 0.5 | ✓ |
| M1 rated closeness | 0.61 | 0.64 [0.55, 0.74] | (reported) | |
| M2 stopping, calm vs shaky | AUC 0.66 | AUC 0.62 [0.54, 0.69] | CI above 0.5 | ✓ |
| M2 silent from the start, calm / shaky | 2 / 10 | 2 / 9 | (reported) | |
| M2 felt efference, own vs swapped | 0.63 | **0.65** [0.62, 0.68] | ≥ 0.60 | ✓ |

**Controls stay where they were:**
- M1 drive off and scrambled: length 0.49 and 0.48, closeness 0.47 and 0.45.
- M2 drive off: stopping 0.56, felt efference 0.55.
- Replay is exact.

**Kept:** `talk` now uses threshold 1.8 with the rest of the Phase II body. The `[olvaso] thr` default stays 2.5, so
older runs replay unchanged.

**What changes for it.** With more patterns, it can tell more of its own moments apart. The clearest sign is the
efference copy: with a more differentiated self, it expects what saying its own burst will feel like better than
what a rejected burst would feel like. That reaches the M2 mark of 0.65, which 2.5 missed.

**Still open:** growth is slow early on (about 7 patterns by turn 10 at any threshold), so a short live chat still
leaves it with few. The cause is that a new pattern starts wide (variance 0.3, set inside the engine) and only
narrows with use.
