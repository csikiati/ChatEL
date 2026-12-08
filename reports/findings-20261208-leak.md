# The self-reading leak removed: what is left

After `findings-20261208-architecture.md`. Until now the Olvasó's reading of its hidden quantities came from the
engine's `hm` table. The engine calls it the "observer's record … the entity never uses it", and it tracks the true
hidden state. The bridge also scored candidates by the noise-free hidden distress. Both are removed.

## What it reads itself from now

`chatel/selfread.py` uses only engine-own quantities:
- its eight felt channels, smoothed (six body feelings, the felt act, and the innate "how bad it feels");
- how its own body looks to it;
- the felt channels that its current reading of itself expects (belief × each pattern's mean felt vector).

A linear map to the four numbers is fitted on Olvasós 101–106, with random secret pushes, and checked on Olvasós
107–109. The experiments use seeds 1–3, which the fit never sees. Held-out R²:

| | level | changes within one run |
|---|---|---|
| charge | 0.84 | 0.84 |
| steadiness | 0.70 | 0.70 |
| contact | −0.60 | 0.08 |
| effort | 0.89 | 0.90 |

Each Olvasó has its own felt wiring, so one shared map can be off in level while still getting the changes right. The
bridge only uses changes against the Olvasó's own usual state. **Contact is essentially unreadable**: its body hardly
feels contact. Candidates are now scored by its felt "how bad it feels" channel, not by the hidden distress.

`tests/test_chatel.py::test_self_reading_does_not_use_the_observers_record` scrambles `hm` and checks that nothing
changes. It fails on the old code.

## The push test, re-scored (stand-in LLM, 12 conversations, 24 pushes each)

| Push | read the change the right way (sign test) | mean read change | felt-sense line names it (before → now) |
|---|---|---|---|
| shaken (steadiness −0.4) | 24/24, p < 0.001 | 0.19 (true 0.22) | 92% → 54% |
| charged (charge +0.4) | 24/24, p < 0.001 | 0.23 (true 0.22) | 75% → 83% |
| alone (contact −0.35) | 24/24, p < 0.001 | 0.06 (true 0.10) | 21% → 4% |

The reviewers' sandbox test pointed to chance, but that test used only its *pattern* (which pattern it took itself to be). Read
through its felt channels, the Olvasó still notices every push. This is now real interoception, not a leak: a push
changes how its body feels, and it reads that. It is also the modest version of the claim. It feels its body. It does
not yet reflect on itself.

## What changes for the earlier results

- "The engine notices its pushes" holds, for a better reason, except that contact barely registers.
- Everything downstream (rules, felt-sense line, self-report, choice of candidate) changes slightly, because the
  reading is noisier and no longer exact. The Laguna and Qwen runs were made with the leak. They should be rerun
  before their push and self-report numbers are quoted again.
- The other errors in the architecture review remain: the loop is still open (content out, form in), and choosing is
  still by least disturbance. These are the next steps.
