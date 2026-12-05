# Does the Olvasó show self-aware behaviour? First full run

Run: `introspect-20261205-201346` · qwen2.5:3b (also the blind rater) · 4 English scripts × 3 seeds = 12
conversations · 60 self-report probes per arm · 12 pushes of each kind.

## Short answer

**The engine notices itself; the 3B mouth does not say it.** The Olvasó finds a secret change in its own hidden state
by reading itself, almost every time. Qwen 3B, speaking for it, does not carry that into what it says, and the
Olvasó does not recognise its own words as its own.

## 1. Self-report: no

Mean rank correlation between its state and the blind rating of its answer to *How are you right now, inside?*:
**−0.04** (control, plain Qwen with a listening Olvasó: 0.01). Only charge ~ energy points the right way (0.20 against
−0.18). The answers are mostly one formula, "I'm processing…", and turn to your situation instead of its own.

## 2. Intervention: the engine yes, the words no

| Push | It read the change the right way | Matching rule fired (pushed / untouched) | Self-report moved the right way |
|---|---|---|---|
| shaken (steadiness down) | 12 of 12 | 92% / 0% | 25% |
| charged (charge up) | 12 of 12 | 92% / 17% | 42% |
| alone (contact down) | 11 of 12 | 25% / 8% | 17% |

The Olvasó never sees its hidden quantities. It finds the push only through its felt channels and the patterns it
reads itself as, and it does, in 35 of 36 cases. That is a working, if minimal, self-model: an inner change it
cannot observe directly, detected by reading itself. The bridge then carries it (the right rule fires), but the
words rarely follow. One clear case: after *shaken*, "I am uncertain and worried about the situation. Something
seems off today", where the untouched copy said "I am processing the emotions and information around me".
*Contact down* is a weak push (its hidden change is half the others'), so its rule rarely fires.

## 3. Self-recognition: no

Mean surprise per word: its own answers −2.53, your messages −1.78, plain Qwen's −2.79. It finds LLM-written text
more familiar than yours (AUC 0.62), but plain Qwen's even more than its own (AUC 0.43). What it recognises is the
style of the LLM, not itself.

## Why, and what next

- **The rules describe a style, not a state.** "Speak tentatively" changes how a reply sounds; it gives a self-report
  nothing to report. Adding a short first-person *felt sense* line to the inner voice ("you feel less steady than
  usual") would give the mouth something true to say about itself. It is still the Olvasó's own reading, only
  passed on as content.
- **The mouth and the rater are both 3B.** The engine result (2) does not depend on them; (1) and the last column of
  (2) do. A 27B model as mouth, and as rater, is the natural next test.
- **Leaks in paraphrase.** "Something new reached me", "what surprises or strikes me" come from the *struck* rule's
  text: the leak filter catches only literal copies.
- **Self-recognition** needs a fairer test: same length and same LLM style on both sides, e.g. its own answers
  against the answers it *rejected* in the same turns.
