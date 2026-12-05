# ChatEL step 4, first run: what it shows

Run: `compare-20261205-163633` · qwen2.5:3b · 4 scripts × 1 seed × 2 arms (plain, Olvasó).
One seed and 10 turns per script: read these as leads, not results.

## Where the Olvasó made Qwen better

- **No stock assistant.** Plain Qwen fell into "segíthetek / how can I help", "I'm not a person" in 12% of answers
  (30% in the emotional Hungarian script). With the Olvasó: 0%.
- **It asks back when asked.** Plain: −0.12 (it asks back *less* when you ask). Olvasó: +0.44, and +0.78 in the
  emotional script.
- **Its words carry its valence.** Valence ~ good/bad words: −0.03 plain (control), +0.25 Olvasó. The only one of the
  four state links with a clear gap so far.
- **English philosophy reads like a voice.** Plain gives 39-word textbook paragraphs ("Some schools of thought, like
  idealism…"); the Olvasó answers in 11 words, in the first person, and asks ("Feels and knows internally first.
  Curious, how does that manifest?").

## Where it did not

- **Hungarian broke.** In both Hungarian scripts the Olvasó often *spoke its own instructions aloud* ("most távolabb
  érzed a másikat: udvariasan, kevés személyességgel. Legfeljebb 2 mondat."), or treated them as a text to correct
  ("nem tudom használni az utalványodat"). The 3B model copies Hungarian instructions into a Hungarian answer.
  Plain Qwen's Hungarian is poor too (it answered "¿Cómo puedo ayudarte?" to "Ki vagy te?"), so part of this is the
  model's Hungarian, not the bridge.
- **Length follows your length less** (0.13 against 0.43): its length comes from its state, not from yours. Whether
  that is a loss is a design question.
- **State follows overall: equal** (0.13 and 0.13). Charge ~ length is even higher in the plain arm (0.41), because
  in the plain arm both follow your message. Only valence separates the arms.
- **5× slower** (6.8 s against 1.4 s per answer): three candidates per turn.

## Changed after this run

- The LLM is now always **instructed in English**, with "answer in Hungarian" when you write Hungarian
  (`[bridge] instructions = "en"`; `"same"` restores the old way).
- Anything after a `[` in an answer is cut; a candidate whose word pairs come from its own instructions
  (**leak** > 0.15) scores near zero. The report now counts leaks.

## Next

Run `python -m chatel compare --seeds 3` on this version. For Hungarian, try a larger model in `config.toml`
(for example `qwen2.5:7b`), since the plain arm shows the 3B model's Hungarian is the ceiling.
