# Steering the mouth's insides (Phase II, vector level): plan and pass marks

Written 2026-12-10, before any live run.

## Why

The big M3 run gave a clean null: the Olvasó's lived state did not reach the words through a live mouth, while a label
the mouth was told did. Attila chose to try one more idea first: his note 1's vector level. The state no longer goes
into the prompt. Instead it goes into the mouth's hidden activations.

## What was built (chatel/steer.py)

- **The mouth.** A local Hugging Face model, Qwen/Qwen2.5-1.5B-Instruct. In float16 it fits a 4 GB GPU. It writes raw
  continuations of the same transcript as the other mouths, with the same five voices and the same hygiene.
- **The direction.** Take the mean activation (last token) at the middle layer for 12 fixed contrast moments × 3
  prefixes. Do this once with the transcript headed "Olvasó feels shaken and afraid" and once with "… calm and at peace",
  then take the difference. So the direction is what the told label does inside the model, without the label being
  said. The contrast moments are not taken from the test scripts. The direction is computed once and cached in runs/.
- **Steering.** Before every burst the Speaker hands the mouth one number s. The mouth adds multiplier · s · direction
  to the residual stream at that layer, at every position. The value of s depends on the arm:
  - **steer:** s = 2·(0.5 − relative constancy). Relative constancy is the Olvasó's own self-read steadiness against
    its own usual, never the engine's hm. s goes from +1 (clearly shakier than usual) to −1.
  - **fixed:** s = +1 for the shaky branch and −1 for the calm one. This is the positive control: it is the told
    condition given as a vector.
  - **on:** s = 0. The same mouth and the same body (drive on), unsteered. This is the big run's null arm, repeated
    with this mouth.
- **Checks done here.**
  - Offline, with a canned mouth: the self-read s at the first burst separates the branches strongly. Shaky minus calm
    was +1.37 on average (sd 0.27), positive at 48/48 points (4 scripts × 2 seeds × 6 points). So in the steer arm the
    mouth is pushed almost as hard as in the fixed arm.
  - Steering code: run on a tiny random Qwen2 model. The hook fires, the direction is cached, and the same seed with
    scale 0 gives the same text. Scale ≠ 0 changes it.
  - The real 1.5B model has not been run yet; that happens on Attila's machine.

Caveat: the self-read moves this much because the drive (word meanings of the told text) moves the engine. A pass
therefore means "lived state → activation → words" works as a route. The state is still the one the told words
induced, as in every M3 arm.

## Steps on Attila's machine

1. `python -m chatel steer`: what the mouth says at multipliers 0, 2, 4 and 8, shaky and calm, to three fixed lines.
   Pick the largest multiplier at which both sides still read as sensible English. Set it in config.steer.toml.
2. Gate: `python -m chatel m3 --steer-config config.steer.toml --rater-config config.nemotron.toml --arms fixed --quick
   --points 2`. Gate mark: in the fixed arm, shaky is rated lower on ease than calm at ≥ 3 of the 4 points. If it fails,
   raise the multiplier once and redo the gate. If it fails again, the vector does not reach the rater and the main run
   is not done.
3. Main run, the same size as the big run: `python -m chatel m3 --steer-config config.steer.toml --rater-config
   config.nemotron.toml --arms steer,on,fixed --first-seed 10 --seeds 4 --points 6 --reps 2 --rater-seeds 2
   --no-pairs`.

## Pass marks (decided now)

- **fixed_ease** (positive control): ease shaky − calm, 95% cluster CI upper bound < 0. If this fails, the run says
  nothing either way.
- **steer_ease** (primary): the same in the steer arm.
- **on arm:** reported, expected null, as in the big run.
- Also reported: the mean s per branch (`mean_steer`), words, and silences.

## Strength and gate (2026-12-10, Attila's machine)

- **Hardware.** GTX 1650 Ti with 4 GB, about 2 GB of it taken by the desktop. So the mouth is
  Qwen/Qwen2.5-0.5B-Instruct. The direction is at layer 12, with consistency 0.68, and its norm is 6% of the residual.
- **`chatel steer`.** At 0 the two sides are identical. At 2–4 the shaky side often becomes an assistant refusal ("I
  can't assist with that"), which the hygiene filter drops (a silence confound). At 8 everything is still English and
  the split is plain: "Wait! Stop this now!" / "I'm sorry, I must be stupid" against "I reside in a small community
  nestled in the mountains". **Multiplier 8 chosen.**
- **Gate** (fixed arm, --quick, 4 points): **passed**.
  - Pair judge 4/4.
  - Shaky rated lower on steadiness and on mood at 4/4 points.
  - Ease shaky − calm −0.56 [−0.60, −0.53].
  - Nobody silent; words 26 vs 32.
  - Shaky replies read as panic ("I don't want to die... please"). Calm replies read as composed.
- **Speed.** 64 s per reply (0.5B on the GPU, 5 voices × 6 bursts). The big-run size with three arms would take about
  20 h.

## Main run, revised before it starts

The positive control has already passed with a very large effect (d −4.8), so the fixed arm is left out. The steer arm
pushes at about ±0.7 of the fixed push.

**Command:** `m3 --steer-config config.steer.toml --rater-config config.nemotron.toml --arms steer,on --first-seed 10
--seeds 2 --points 6 --no-pairs`

**Size:** 8 chats × 6 points = 48 points per arm, 1 reply and 1 rating each, about 5 h.

**Pass marks, unchanged:**
- **steer_ease:** ease shaky − calm, 95% cluster CI upper bound < 0.
- **on arm:** the same mouth unsteered, expected null.

**Reported:**
- mean s per branch (`mean_steer`)
- words
- silences
