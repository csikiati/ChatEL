# The decoy test: it is relay

Run: `decoy-20261208-225247` · poolside/laguna-xs-2.1 on NVIDIA (mouth and blind rater) · 4 English scripts × 3 seeds,
2 points each = 24 points. At every point the same turn is answered from the same moment with the same LLM seeds; only
the engine's hidden state and the label (rules and felt-sense line) are varied. The self-reading is leak-free (felt
channels, `findings-20261208-leak.md`).

## Result

The manipulation worked: the decoy label named the push as often as the real one (shaken 88%, charged 83%), and the
masked and no-label conditions never did.

**Shaken**, rated as steadiness, signed so that positive is the push's direction:

| Contrast | next reply | "how are you, inside?" |
|---|---|---|
| both (engine and label pushed) | 10:5, p = 0.30 | **15:4, p = 0.02** |
| label only (decoy, engine untouched) | 10:7, p = 0.63 | **17:2, p = 0.001** |
| engine only, label masked | 5:5 | 7:7 |
| engine only, no label | 4:5 | 7:6 |

**Charged**, rated as energy: nothing moves in any condition (the largest is 8:4, p = 0.39).

## What it means

The self-report follows the **label**, not the Olvasó. A decoy label on an untouched engine moves "how are you,
inside?" as much as a real push does (17:2 against 15:4). A real push that the label does not mention moves nothing
(7:7, 7:6). So the shaken effect in every earlier run, and the uncertainty self-report, were the mouth paraphrasing what
the bridge told it. That is exactly what the architecture review predicted.

The Olvasó's state has no second route to the words. Its only other influence is choosing among the three candidates,
and that carries nothing measurable here. This fits the review's finding that the choice works as a length and format
filter, blind to what the words mean.

The Olvasó itself does register its pushes, through its own felt channels (24/24, `findings-20261208-leak.md`). The gap
is between it and the words: what it registers reaches speech only as a label, and the label could come from anywhere.

## Next

Per the review, the loop has to close in the Olvasó's own variables:
1. **Select by fit, not by least disturbance.** Re-read each candidate and keep the one whose felt change matches what the
   Olvasó itself is moving towards.
2. **Give it something to hear content with,** so that whether a reply expressed its state can change the state at all.
3. **An efference copy:** the predicted form of its own utterance against what it hears back.

The decoy test is the check for each step: the *engine only, no label* row has to move.
