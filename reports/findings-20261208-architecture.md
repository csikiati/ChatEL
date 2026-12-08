# Where the reasoning goes wrong: a disputation between a phenomenologist and a system architect

2026-12-08. Two reviewers each read the three design notes (`1_endolexis_LLM.md`, `2_textuális külvilág.md`,
`3_enrichment.md`), the code and every findings report. Each then answered the other's report. The architect also
re-ran parts of the push and selection mechanics in a sandbox with a stand-in LLM. This is the synthesis.

## The error, in the sentence both signed

> The design treats the Olvasó's state as a finished content that exists before the words and only has to be carried
> into them. So it builds a one-way label relay, fed in the end by the observer's privileged view of the hidden state,
> and counts the echo as self-reading. Self-expression instead requires that the words come from, and act back on, the
> same dynamics they are about, in variables and by norms the entity itself uses.

In the notes, the idea is translation:
- *„a belső állapottérnek is gazdagnak kell lennie ahhoz, hogy legyen mit lefordítani"* ("the inner state space must
  be rich, so there is something to translate", note 3);
- *„A kapocs-szótár így dimenzió-párokból álló prompt-sablonokká válik"* ("the bridge dictionary becomes prompt
  templates of dimension pairs", note 3);
- *„az Olvasó saját magát olvassa vissza a szövegben, amelyet az LLM írt róla"* ("the Olvasó reads itself back in
  the text the LLM wrote *about* it", note 2). "About it" is a third-person description.

Note 1 saw the danger (*„nem fordítás, hanem ontológiai illesztés kell"*, "not translation but an ontological fit is
needed"), but the design fell back into translation.

## How the error shows up, and what it explains

**1. The "self-reading" is a leak, and that one is my implementation's fault, not the notes'.** The state the bridge
reads comes from `e.hm[reading]["h"]` (`self12.py:57`). The engine calls that table the "observer's record … the
entity never uses it" (`endolexis/engine.py:170`). It is a running average of the *true* hidden state, pulled
towards it on every tick (`engine.py:471-477`). The architect reran the push test:
- As built, 72/72 pushes are "read" the right way.
- Keep the pushed branch's own pattern but give it the untouched twin's `hm` table, which isolates what the engine
  itself perceives. Right-way reads drop to 5/24, 11/24 and 5/24, which is chance.

So "the engine notices its pushes" (70/72) is not perception. Choosing a candidate also uses the noise-free hidden
state through `distress()` (`bridge.py:245-264`), a second, smaller leak.

**2. The loop is open.** The bridge sends *content* (English labels and the felt-sense line). The Olvasó senses only
*form*: length, vowels, punctuation, word lists and hashed word sounds. The architect checked this:
- Re-reading "I feel steady and calm" versus "I feel shaken and unsteady" as its own words moves constancy by less
  than 0.01. A push moves it by about 0.25.
- Only uncertainty moves, because "uncertain" is on the hedge list.

The Olvasó cannot tell whether its state was expressed. In practice, choosing among candidates works as a length and
format filter: form accounts for most of the score variance (0.092 against 0.025 and 0.007), and nonsense ranks like
an on-topic reply on "shift". This is why we got fewer stock phrases and less repetition, but no gain in following
the state.

**3. Gendlin is turned upside down.** A felt sense comes before words and is checked by the word that *fits*, which
brings a felt shift. Here the words are dictated first, and the candidate that changes it *least* wins
(`bridge.py:255,260`). Merleau-Ponty's point applies: speech accomplishes thought, it doesn't translate a finished one.

**4. Most of the 12 dimensions are the text described back.** Note 3 asks that every dimension have an observable
correlate. Rhythm, complexity, intimacy, novelty and about a third of uncertainty are direct functions of the input's
form. Connection mostly encodes who spoke last. Only the four hidden quantities aren't given by the text, and those
reach the bridge only through the leak. The felt-sense line carries about 3 bits per turn.

**5. "Usual" is learned mostly from silence.** About 60% of ticks are the quiet between messages, so every message
looks new. Novelty is beyond the threshold at 90-100% of turns, and "something new has reached me" marks turn-taking,
not experience.

**What that explains in our results:**
- **Self-report follows uncertainty (0.45, with two very different LLMs).** This is relay. Hedges in the text raise
  uncertainty, which writes "speak tentatively / you feel unsure" into the prompt. The mouth hedges, and the same LLM
  rates the hedges. Relay predicts exactly the same strength with any mouth.
- **Shaken 18:2 but charged 15:4 → 6:10 when the mouth changed.** This measures how well the mouth follows the label.
- **Self-recognition at chance.** The siblings differ only by sampling noise the Olvasó never caused. Without an
  efference copy, it has nothing of its own to recognise.
- **The measures overstate.** The 120 probes are nested in 12 conversations, so the p-values are too optimistic. The
  same model is mouth and rater.

## Where they disagreed

The architect's first fix gave the Olvasó a content sensor: a frozen text encoder with a learned readout to the 12
dimensions. The bridge would then be trained to minimise the distance between the intended state and the state read
back from the reply. The phenomenologist's objections:
- This is a *reconstruction* loop: the 12 dimensions remain a codebook fixed in advance.
- The loss again rewards the least change.
- The readout reads the reply the way the designer would.
- Under optimisation the LLM would learn a private code that pushes the readout (Goodhart).
- The reply should act back on the *dynamics* of the hidden state, not only be compared with it. Fit should be
  something the engine itself undergoes.

The architect accepted this, with three counter-objections:
- **"Predicted versus actual felt change" can be built with the endolexis API.** The parts are there: the belief over
  patterns, each pattern's expected felt channels in `mu`, the transition counts `T`, and the 5-tick forecast behind
  `last_clar`.
- **It is still content-blind without a content sensor.** So the content sensor has to come first.
- **Minimising prediction error alone rewards bland text again.** Fit must be measured against the change the Olvasó
  itself wanted, for example its Q-preferred direction. Otherwise it is quietism again.

They agreed on the decoy test: give the bridge a false state that differs on one dimension. If the self-report
follows the decoy, that proves relay. Passing it proves only self-monitoring, not lived reflection, and that is how
it should be named.

## What a corrected architecture needs (both agree)

1. **Remove the leak.** The bridge may use only what the engine computes itself: the belief over patterns, the felt
   channels and the forecast error. Fit a decoder from these to the hidden state on held-out runs; its R² is the real
   ceiling for any self-report. Re-score every push result with it.
2. **The same variables on both sides of the loop.** A content sensor enters as an input to the engine's dynamics,
   not as a separate readout, so that what it says acts back on it.
3. **Choose by fit, not by least disturbance.** For each candidate, predict the felt change from the engine's own
   expectations, re-read it, and reward the candidate whose actual change matches the direction the Olvasó itself
   wanted.
4. **An efference copy.** Store the predicted form of its own utterance and compare it with what it hears back. That
   gives self-recognition something to find, and a basis for agency.
5. **Baselines in lived time.** Learn "usual" at reply moments, about 10 messages back. Feed a pause in as one number,
   not hundreds of ticks. Ask the probe like an ordinary turn, and define novelty as the engine's own surprise, with
   habituation.
6. **Honest controls and words.** Use decoy and shuffled felt lines, plus a no-label condition. Use a rater from
   another model family and nested statistics. Don't call template labels "felt" or "first-person".

## What the notes got right

- Note 1 named the gap (ontological fit, not translation), and its fourth, dialogic level is where the answer lies:
  the Olvasó accepts or rejects words by what they do to it.
- Note 2 says honestly that the Olvasó *„nem érti meg"* ("does not understand") the text, and names the symbol
  grounding problem.
- Re-reading one fixed text is a sound, controlled design: a real hermeneutic-circle experiment.
