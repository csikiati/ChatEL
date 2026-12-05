# Does the Olvasó show self-aware behaviour? Second run, with the felt sense

Run: `introspect-20261205-213035` · qwen2.5:3b (mouth and blind rater) · 4 English scripts × 3 seeds × 20 turns
= 12 conversations · 120 self-report probes per arm · 24 pushes of each kind (two points per conversation).
New since the first run: the inner voice carries a first-person *felt sense* line for its most outstanding
dimensions, the scripts are twice as long, and self-recognition is tested against its own rejected candidates.

## Short answer

**Now partly yes, and it comes from the Olvasó.** With the felt sense passed to the mouth, its words start to carry
a hidden change that only the Olvasó could have noticed: after a secret push to its steadiness, its next answer is
rated less steady than an untouched copy's in 17 of 21 cases (p = 0.007). Its self-reports track its uncertainty and
its charge. It still does not recognise its own words.

## 1. Self-report

Rank correlation between its state and the blind rating of its answer to *How are you right now, inside?* (n = 120):

| | Plain (control) | Olvasó | first run |
|---|---|---|---|
| uncertainty ~ uncertainty | 0.08 | **0.46** (p < 0.001) | −0.00 |
| charge ~ energy | −0.10 | **0.31** (p < 0.001) | 0.20 |
| constancy ~ steadiness | −0.08 | −0.03 | −0.11 |
| intimacy ~ closeness | 0.17 | −0.11 | −0.16 |
| valence ~ mood | −0.10 | −0.12 | −0.18 |
| novelty ~ curiosity | −0.03 | −0.08 | −0.00 |
| mean | −0.01 | 0.07 | −0.04 |

Two of six dimensions now reach its self-report clearly; the other four do not, and intimacy and valence point the
wrong way in both runs (a 3B rater reads warmth into its empathic formulas regardless of state).

## 2. Intervention

| Push | Read the change the right way | Felt-sense line named it | Rule fired (pushed / untouched) | Next answer right way : wrong | Self-report right way : wrong |
|---|---|---|---|---|---|
| shaken (steadiness down) | 24 of 24 | 92% | 92% / 0% | **17 : 4** (p = 0.007) | 15 : 6 (p = 0.08) |
| charged (charge up) | 24 of 24 | 88% | 100% / 17% | **15 : 4** (p = 0.02) | 11 : 7 (n.s.) |
| alone (contact down) | 22 of 24 | 42% | 12% / 12% | 13 : 6 (n.s.) | 10 : 9 (n.s.) |

The engine finds the push by reading itself in 70 of 72 cases, as before. What is new is the last two columns: in
the first run the words followed 17–42% of the time; now, for steadiness and charge, the *next answer* follows clearly
and the self-report leans the same way. *Alone* is a weak push (its hidden change is a third of the others') and
rarely becomes a felt-sense line, so nothing reaches the words.

Interestingly, the change shows more in the next ordinary answer than in the answer to *how are you?*: the felt
sense colours what it says before it is asked.

## 3. Self-recognition: still no

Mean surprise per word: own −3.01, rejected candidates −2.84, plain Qwen −2.74, your messages −1.52. Against its own
rejected candidates, from the same turns and the same LLM, AUC 0.53: chance. It recognises LLM text against human
text (0.65), not itself.

## What this supports, and what not

- Supported: a minimal **functional self-model** in the engine (it detects changes in hidden quantities it never
  sees, by reading itself), and with the felt sense, a **causal path from that self-reading into its words** that a
  blind rater can detect, for steadiness and charge.
- Not supported: self-recognition of its own words; self-reports that track all of its dimensions; anything about
  experience or consciousness.
- Caveats: one model (3B) as both mouth and rater; the felt sense tells the mouth its state in words, so the
  claim is about the Olvasó's reading reaching speech, not about the LLM introspecting.

## Next

A larger model as rater (and then as mouth) would show how much of the remaining gap is the 3B model. The weak
dimensions (closeness, mood) need stronger pushes and better felt-sense phrases.
