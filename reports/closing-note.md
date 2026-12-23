# ChatEL closing note: what carries a state into words

2026-12-23

ChatEL asked whether an Olvasó, the self-reading creature of endolexis, could let its own state show in what a language model says. A state can reach the words without being named, by steering the model’s activations. But the state that arrived was, very nearly, a running count of emotional words. The Olvasó’s own part was too small to matter.

## Four routes from state to words

Each route was judged by a model that saw only the replies. “Ease” is the rated calm of a reply; negative means the shaky Olvasó sounded less at ease than the calm one.

| Route | What happened | Verdict |
|---|---|---|
| Tell the model the state in words | A false label moved the self-report as much as the true state did (16:3 against 17:2). With no label, nothing moved | Relay, not introspection |
| Let the Olvasó choose among replies | Live with Laguna: +0.015 [−0.010, +0.045], 81 points | Carries nothing |
| Steer the model’s activations by the Olvasó’s self-reading | Live with Qwen2.5-0.5B: −0.149, −0.124 and −0.127 in three runs. Unsteered: no effect | Carries the state |
| Also vary the sampling temperature | Adds −0.031 [−0.070, +0.012] | No clear gain |

When the steered model was asked “how are you?”, its answer followed the state for all three test wordings. No state word was in the prompt.

## How much of it was the Olvasó

Very little, for this one signal. A word counter was given the same word weights and the same running sense of what is usual, and nothing else. Its steering agrees with an Olvasó’s at r 0.97. Two different Olvasók agree at 0.99.

The most lifelike behaviour, sounding calmer than usual a few turns after an upset, appears in the counter too. It comes from the sense of the usual, not from the engine.

By the marks set before the test, the Olvasó did add something, in 2 of 10 conditions and by a hair. A better fit of the counter, added after the result was seen, removed those two. The remaining differences are about 0.2 at most, roughly the smallest a live run could detect.

## What went wrong along the way

- **A leak in Phase I.** The Olvasó’s self-reading used the engine’s record of its true state. Results from before the fix were inflated.
- **A missing lexicon in Phase II.** The live runs used 24 built-in words instead of the NRC lexicon, unnoticed until the December audit. One of three wordings carried most of the steering effect.
- **A claim withdrawn.** “A bigger push has a bigger effect” does not hold within a wording.

## What is worth reusing

- **The decoy test.** Vary the state and its label separately. If the answer follows the label, it is relay.
- **The rival test.** Before crediting an inner model, give a trivial counter the same inputs and compare.
- **Steering from a live signal.** One number, updated every few words, can colour a small local model’s speech without a prompt.

## Limits

The steering result rests on one 0.5B model, one automated rater, English, four scripts and one dimension (steadiness). States were induced by told sentences and did not arise in the chat. None of this tests endolexis with colour, sound or touch, which is what it was built for.

## Where everything is

The code, plans and findings are in this repository. The details are in the [Phase I findings](phase1-findings.md), the [Phase II findings](phase2-findings.md) with their correction, and the [rival test](findings-20261223-rival.md).

The research ends here. ChatEL continues as a chat.
