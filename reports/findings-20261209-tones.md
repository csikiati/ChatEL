# Findings 2026-12-09: tone menu, Laguna decoy run

Run: `decoy-20261209-102858`, poolside/laguna-xs-2.1, 12 conversations, 24 points, expressive body, contagion 0.05,
`select = "fit"`, tones plain/hesitant/lively/close/flat.

## The check row still did not move

| engine only, no label | next reply | 'how are you, inside?' |
|---|---|---|
| shaken | −0.02 (7:7) | −0.09 (5:10) |
| charged | −0.00 (5:7) | 0.07 (10:8) |

The one nominal hit (charged, engine masked, next reply 10:2, p=.04) is 1 of 16 tests and has no partner row.

The tone menu also weakened relay: shaken *label only* on the inside answer fell from 16:3 to 9:8. The tone line
crowds out the label.

## Why: the choice is noise

With no label, the five candidates are the same in both branches. The push changed the kept one in **22 of 24**
points, but in no consistent direction: 7:7 for shaken, 5:7 for charged. On a neutral Olvasó, the pushed pick did
not even move the engine itself more in the push's direction (11:11 shaken, 13:9 charged).

Offline, on 864 rated texts from the two runs, the engine's own felt reading of a text does agree with the blind
rater (its steadiness drop vs rated steadiness: Spearman −0.27; its charge rise vs rated energy +0.26). So its senses
are not the problem. The problem is the size of the effect:

- **One re-read is mostly the engine's own noise.** Re-reading the same candidate with a different noise draw gives a
  fit sd of about 0.3. The differences between candidates are 0.1 to 0.2.
- **Homeostasis swamps the lever.** After a shaken push, re-reading any reply restores about 0.39 of steadiness. The
  hesitant reply restores 0.012 less than the close one. Averaged over 24 noise draws, fit still prefers *close*
  over *hesitant* under shaken, because the four felt dimensions add up and the pushed one is not the one that
  differs most between candidates.

So at contagion 0.05, the Olvasó's state cannot reach speech by choice, however the candidates are made. This is a
property of the engine's dynamics, not of the bridge.
