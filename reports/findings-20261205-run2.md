# ChatEL step 4, second run: did it level up?

Run: `compare-20261205-164543` · qwen2.5:3b · 4 scripts × 3 seeds × 2 arms = 12 paired conversations, 10 turns each.
"Better in n of 12" counts the conversations where the Olvasó arm beat the plain arm on the same turns.

## Short answer

**Partly, and in specific ways.** With an Olvasó, Qwen stops sounding like a stock assistant, repeats itself less,
and its words start to follow two of its inner dimensions (uncertainty and valence). It does not yet follow its
state as a whole, it meets the length of your message less, and Hungarian is limited by the 3B model itself.

| Measure | Plain | Olvasó | Olvasó better in |
|---|---|---|---|
| stock-assistant phrases or formatting | 0.12 | 0.01 | 7 of 12 (5 ties, never worse) |
| repeats its last 3 answers | 0.09 | 0.05 | 9 of 12 |
| variety of wording | 0.90 | 0.92 | 8 of 12 |
| uncertainty ~ hedges and questions | −0.02 | 0.23 | 10 of 12 |
| valence ~ good and bad words | 0.01 | 0.20 | 8 of 12 |
| asks back more when you ask | −0.06 | 0.08 | 5 of 12 (5 worse): the first run's lead did not hold |
| state follows, mean of 4 links | 0.12 | 0.09 | 5 of 12: no overall gain |
| charge ~ answer length | 0.26 | −0.13 | 3 of 12 |
| intimacy ~ "you" and "we" | 0.23 | −0.04 | 3 of 12 |
| answer length follows yours | 0.42 | 0.08 | 3 of 12 |
| words per answer | 21.5 | 13.4 | |
| seconds per answer | 1.3 | 5.3 | |
| instructions spoken aloud | 0.00 | 0.00 | the run-1 leak is gone |

## Reading it

- **What the bridge does well is epistemic and affective colour.** Uncertainty → hedges and questions (10 of 12) and
  valence → good and bad words (8 of 12) are the clearest result: those rules ("speak tentatively", "speak warmly",
  "voice muted") reach the words.
- **Charge works against itself.** The "lively" rule said *brisk, short sentences*, so more charge meant shorter
  answers. Changed after this run: lively now means *speak with energy, and say more*.
- **Intimacy and "you/we"**: in the plain arm both follow your message, which is why the control scores 0.23. The
  Olvasó's "close"/"distant" rules do not yet show in its pronouns.
- **Length**: the Olvasó decides its own length from its state, so it no longer mirrors yours. That is by design, but
  it costs the "meets your form" measure.
- **Hungarian**: no more leaked instructions, but both arms write broken Hungarian at 3B ("Gratulálkozom!",
  "Te megsemmisül azzal dönt fel."). The Olvasó also falls into a "Köszönöm!" opening. Hungarian needs a larger model.

## Next

1. Run the same comparison with a larger model (`model = "qwen2.5:7b"` in `config.toml`), mainly for Hungarian.
2. Learn the bridge from the logs (note 1's tanult periféria): every turn logs state, rules and candidates, so rule
   weights can be fitted to which candidates actually express the state.
3. Make the state measures sharper: more turns per script, and links for all 12 dimensions.
