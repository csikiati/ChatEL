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

## Stronger coupling, checked offline (no LLM)

Attila chose one last check with a stronger coupling. The candidate pool at each of the 48 points of the two Laguna
runs is the set of distinct replies Laguna actually wrote there (up to 10, each rated blind). The Olvasó is replayed
to that point, pushed or not, and picks one with no label. Positive means the pushed Olvasó picked a reply rated
further its push's way (shaken: less steady; charged: more energy).

| contagion | re-reads averaged | fit on | shaken: mean (right:wrong, p) | charged: mean (right:wrong, p) |
|---|---|---|---|---|
| 0.05 | 1 | all four | 0.029 (13:8, .38) | 0.012 (14:7, .19) |
| 0.05 | 1 | top one | 0.042 (15:5, .04) | −0.004 (13:9, .52) |
| 0.05 | 8 | all four | 0.025 (6:4, .75) | 0.031 (8:2, .11) |
| 0.05 | 8 | top one | 0.027 (9:5, .42) | 0.013 (6:4, .75) |
| 0.15 | 1 | all four | −0.010 (11:12, 1) | 0.008 (11:7, .48) |
| 0.15 | 1 | top one | 0.002 (14:12, .85) | −0.023 (7:8, 1) |
| 0.15 | 8 | all four | 0.025 (9:6, .61) | −0.017 (7:6, 1) |
| 0.15 | 8 | top one | 0.015 (11:9, .82) | 0.002 (7:4, .55) |
| 0.3 | 1 | all four | 0.015 (11:9, .82) | −0.015 (7:8, 1) |
| 0.3 | 1 | top one | −0.033 (5:11, .21) | 0.017 (7:4, .55) |
| 0.3 | 8 | all four | 0.002 (10:9, 1) | −0.015 (5:7, .77) |
| 0.3 | 8 | top one | 0.008 (9:5, .42) | 0.004 (6:5, 1) |

One cell of 24 reaches p < .05, which is what chance gives. A stronger coupling does not help, and neither does
averaging out the noise. **The speech-to-body route is closed for this engine**: the Olvasó's state does not reach
what is said by its choice among real replies. What it says about its state comes from the label (relay).
