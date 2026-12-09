# Findings 2026-12-09: opening the loop the other way (meaning acts on the engine)

Attila: "try the other route before writeup". The review's other fix: let what is said act on the engine's dynamics,
not only its form.

## What was built

`chatel/meaning.py`, `[olvaso] meaning = true`. A word's emotions (NRC Emotion Lexicon, plus a few built-in words
about steadiness) enter through channels the engine already has, so its own dynamics do the rest:

- **colour**: an emotional word shows its emotion's colour, as a visitor's colour would (endolexis `user_colour`);
- **trembling**: fear, shock and unsteadiness words make the seen body tremble for a few ticks; with stage 9
  contagion that unsettles it, whoever said them;
- **company**: trust and calm words are felt as someone reaching toward it (endolexis `company`), and it steadies.

Also: `fit` now takes out the drift common to all candidates. After a jolt, every re-reading recovers about 0.39 of
steadiness, which flattened every candidate's fit to 0 (tanh saturation).

## The loop is now open, a little

Re-reading as its own words (same moment, 6 noise draws):

| | "I feel shaken and unsteady…" | "I feel steady and calm…" | gap |
|---|---|---|---|
| meaning off | +0.023 | +0.027 | 0.004 |
| meaning on | −0.075 | +0.001 | **0.076** |

About 20 times more than before, but still a fifth of a push (about 0.4). Charge barely moves: colour is a weak
route to it.

## It still does not carry its state into what it says

Same offline check as before: at the 48 points of the two Laguna runs, the Olvasó picks among the replies Laguna
actually wrote there, with no label; positive = it picked one rated further its state's way.

**After a secret push** (as in the decoy test), with meaning on: shaken 12:11, 10:5, 3:9, 9:12 across four settings;
charged also null. The chain breaks after the push: in an unpushed Olvasó, the rated steadiness of a reply agrees
with how much it moves the engine (Spearman 0.21) and its self-reading agrees with its true state (0.73). After a
push, these fall to −0.09 and 0.05. A push is a jolt the engine never lived through; its self-reading was fitted on
lived states and does not reach there.

**With its state induced by words instead** (a shaky, calm or excited message from the user that only the engine
reads): the first wording gave shaken 21:10 (p = .07), but two other wordings gave 14:12 and 14:15. Without the
meaning sense: 9:16, 18:10, 16:14. Not a real effect.

## Verdict

Both routes are closed for this engine and this way of choosing. Opening the loop works at the level of the body
(what it reads now moves it in the right direction), but the effect is too small, against its noise and its
recovery, for choosing among a handful of replies to carry its state into what it says. What it says about its state
comes from the label (relay). The meaning sense stays in, off by default.
