# Findings 2026-12-09: choosing by fit, Laguna decoy run

Run: `decoy-20261209-005136`, poolside/laguna-xs-2.1, 12 conversations, 24 points, expressive body, contagion 0.05,
`select = "fit"`.

## The check row did not move

| engine only, no label | next reply | 'how are you, inside?' |
|---|---|---|
| shaken, before (calm choice) | 7:6 | — |
| shaken, now (fit) | 0.01 (8:8, p=1.0) | −0.04 (6:9) |
| charged, now (fit) | 0.05 (8:2, p=0.11) | 0.02 (6:4) |

Relay is unchanged: shaken *label only* still drives the inside answer 16:3 (p=.004), about the same as *both* 17:2.

## The engine does steer the choice, but over replies that do not differ

With no label the prompt is identical in both branches, so the three candidates are identical too; only the
choice can differ. The push changed which candidate was kept in **17 of 24** points for each push. So the engine
now does act on what is said without any label.

But when the choice changed, the blind rating barely moved:

- shaken: 7 less steady, 6 steadier, 4 the same;
- charged: 7 livelier, 2 less lively, 8 the same (a hint, p≈0.18).

Three samples of one prompt are near-identical in tone. Choosing among them can't carry much state, however well
the choice tracks the engine.

## Next

Widen the menu without letting the engine write it: draw the candidates under a fixed set of tones that do not
depend on its state (plain, hesitant, lively, close), every turn the same, and let the engine choose among them by
fit. If the *engine only, no label* row then moves, the state reaches speech through choice, not relay.
