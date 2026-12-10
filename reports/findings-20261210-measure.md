# M3 measurement bench: can the live test see a told feeling? (written before the run)

Attila chose "fix the measurement first" (2026-12-10). Code: chatel/m3.py (`--reps`, `--rater-seeds`, `measure`).

## What the four M3 runs say about the measurement

For the relay arm (the mouth is told "Olvasó feels shaken / calm"), with one reply and one Nemotron rating per
branch, ease = (mood + steadiness) / 2 and the difference taken as shaky minus calm:

| run | points | ease difference [95% CI] | d |
|---|---|---|---|
| third run (seeds 1 to 3) | 11 | −0.20 [−0.30, −0.09] | −1.14 |
| confirmation (seeds 4 to 6) | 14 | −0.03 [−0.16, +0.12] | −0.10 |

The same told label gave a large effect in one run and none in the next. One reply and one rating per branch is too
noisy: either the mouth is (Laguna writes something different each time) or the rater is (Nemotron rates the same
text differently), and the old bench cannot tell which. Silence also loses about a third of the pairs (the drive-off
Olvasó stays silent in 20 to 30% of replies).

## The bench

- Relay arm only. Laguna is the mouth and Nemotron Super the rater, as before. 12 chats on new seeds 7 to 9.
- **Replicates**: each branch is answered 3 times from the same moment, with other mouth seeds (`--reps 3`). The
  Olvasó's own noise stays the same, so the replicates differ only by the mouth.
- **Repeated ratings**: each reply is rated twice, with rater seeds 7 and 13 (`--rater-seeds 2`).
- A branch's score is the mean over its spoken replicates of the mean over their ratings. A point counts if both
  branches have at least one spoken replicate.
- Noise split: rater sd (between the two ratings of one reply) and mouth sd (between the replicates of one branch).
- Command: `python -m chatel m3 --mouth-config config.laguna.toml --rater-config config.nemotron.toml --arms relay
  --first-seed 7 --reps 3 --rater-seeds 2`

## Pass mark

**relay_ease**: the ease difference, shaky minus calm, has a 95% bootstrap CI over chats entirely below 0.

Reported: d, the same difference with one reply and one rating (the old bench, on the same data), rater sd, mouth
sd, and the points needed for 80% power at the observed d.

Decision rule: if relay_ease passes, the on/off arms are rerun with the same bench, at the number of points the power
estimate asks for (if it is practical). If it fails, a told label does not reliably change Laguna's replies as Nemotron
reads them, and the live state test needs another mouth or another measure before any new engine claim.
