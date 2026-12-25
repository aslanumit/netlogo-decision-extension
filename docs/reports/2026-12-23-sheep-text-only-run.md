# Sheep model on the text-only prompt (2026-12-23)

Run `data/micro-sims/models/sheep-text-only/`: the states, labels and training settings of `sheep-decay`
(`2026-12-23-sheep-decay-run.md`; 10,000 steps, cosine decay from 1e-4 to 0), with the text-only prompt of
commit `5746f24`. From the base model; settings and file hashes are in its `run.json`. 118 minutes, with the
measurements next to it.

**Result: the model eats grass as well as `sheep-decay` but avoids wolves less well.** Agreement 66.4%
against 68.5%, regret 14.22 against 11.23. It is the second-best sheep model so far.

All numbers are on the 2,000 validation states. The test set was not used.

| | Agreement (not three-way ties) | Agreement, a death possible | Regret | Takes the least deadly move (1) | Lands on grass (2) |
|---|---|---|---|---|---|
| **Finished model** | **66.4%** | **60.6%** | **14.22** | **62.6%** | **95.1%** |
| `sheep-decay`, finished | 68.5% | 65.4% | 11.23 | 70.1% | 95.1% |
| `sheep-textview`, finished | 55.2% | 50.7% | 18.56 | 49.7% | 99.6% |
| Grass, then far from wolves (3) | 54.1% | 55.8% | 14.47 | 58.7% | 100% |
| Far from wolves, then grass (3) | 52.0% | 60.0% | 10.67 | 70.2% | 61.9% |
| Always left | 40.0% | 43.8% | 27.04 | 48.7% | 48.6% |
| Random | 34.4% | 35.5% | 26.60 | 35.5% | 51.0% |

(1) In the 795 states where the moves' death shares differ by 5 points or more; they hold 93% of a random
choice's regret. (2) In the 278 states without a possible death where only some moves end on grass.
(3) Computed from this prompt's rounded angles and distances, so they differ a little from the reports with
patches ahead and to the right (54.4% / 14.36 and 52.4% / 10.47).

Differences of the finished model, with 95% intervals from resampling the 16 validation episodes:

| Against | Agreement, points | Regret | Least deadly move, points |
|---|---|---|---|
| `sheep-decay`, finished | -2.1 (-4.2 to -0.0) | +2.98 (1.34 to 4.58) | -7.5 (-10.2 to -4.9) |
| `sheep-textview`, finished | +11.3 (8.7 to 13.9) | -4.34 (-6.76 to -2.05) | +12.9 (9.6 to 16.3) |
| Its own step 7,500 | +1.9 (0.6 to 3.2) | -1.00 (-1.97 to -0.05) | +2.4 (0.5 to 4.3) |

The intervals cover the choice of validation states, not the luck of a training run.

## Over the run

In brackets: with the model's overall preference for a label removed.

| Step | Agreement | Regret | Takes the least deadly move | `sheep-decay` at that step |
|---|---|---|---|---|
| 1,000 | 42.5% | 25.21 | not computed | not measured |
| 1,500 | 47.8% (48.8%) | 22.91 (22.07) | 48.3% | 49.7% (50.0%), 23.50 (23.67), 46.6% |
| 5,000 | 59.5% (58.8%) | 18.16 (18.56) | 55.3% | 58.1% (62.4%), 15.48 (13.22), 56.5% |
| 7,500 | 64.5% (64.6%) | 15.22 (15.35) | 60.3% | 67.8% (68.2%), 10.63 (10.85), 67.8% |
| 10,000 | 66.4% (66.6%) | 14.22 (13.84) | 62.6% | 68.5% (68.0%), 11.23 (11.55), 70.1% |

- **It ended with a similar training loss and a higher validation loss** than `sheep-decay` (training 0.62
  against 0.60, over the last 500 steps; validation 0.82 against 0.78). Up to step 7,500 its training loss was higher
  too (0.83 against 0.77). So it fitted the 5,000 examples almost as well in the end, but carried less over
  to new states.
- **The last quarter still helped a little**, unlike in `sheep-decay`. The validation loss was flat from about
  step 8,250 on (0.82 to 0.83), so more passes over the same data are unlikely to close the gap.

## Where the gap is

The least deadly move, in the 795 states where danger differs:

| | States | `sheep-text-only` | `sheep-decay` |
|---|---|---|---|
| 1 wolf listed | 104 | 68.8% | 77.4% |
| 2 wolves | 173 | 66.8% | 71.7% |
| 3 or more | 516 | 59.9% | 68.0% |
| Nearest wolf closer than 1.5 patches | 152 | 53.0% | 62.2% |
| 1.5 to 2.5 patches | 293 | 61.6% | 65.7% |
| 2.5 patches or more | 350 | 67.7% | 77.3% |

Two of the 795 states have no wolf in view. In 21 of the 795 the sheep has less than 3 energy and can also
starve within the teacher's 3 steps; in the other 774 only wolves can kill, and the least deadly move is taken in
62.3% (`sheep-text-only`) and 70.3% (`sheep-decay`). The gap is there with one wolf and with many, near and far.
Without a possible death the two models are level.

## What this does and does not show

- **The prompt holds enough information.** A chooser that uses everything in it could reach 98.3% agreement
  (measured on 2026-12-23 before the run). The model did not learn to use it as well.
- **It does not show which change costs the most.** Between the two runs, the picture went away, positions
  changed from patches ahead and to the right to angle and distance, the other sheep lost their facing, and
  the rules text was rewritten. Missing facing of the other sheep costs almost nothing in principle (0.04
  regret).
- **That `sheep-decay` hardly used its picture once trained** (67.8% / 11.28 without it) did not carry over to
  a model trained without one. Either the picture helps during training, or the new numbers are harder to
  learn from. With an angle and a distance, judging a wolf's distance after a move takes sines and cosines;
  with patches ahead and to the right, a straight move is a subtraction. This is a possible reason, not a
  tested one.
- **One run each, one seed.** How much a result moves when a training is repeated is not known.

Scripts: `data/micro-sims/diagnostics/2026-12-23-sheep-text-only/` (`compare.py`, `wolves.py`; not in git).

## Options (the author decides)

Option 1 was chosen on 2026-12-23. That run (`2026-12-23-sheep-patches-run.md`) is level with `sheep-decay`, so the
angles explain the gap better than the missing picture.

1. **Text only, with patches ahead and to the right again.** It changes one thing, so it shows what the
   angles cost. The prompts are rebuilt from the collected rows (no new collection); `textview.py` and the
   Decision model change together. One run of about 2 hours.
2. **Keep the angles and add a fact about wolves to "Where each move lands you"**, such as the distance to
   the nearest wolf after each move. Likely to help, but it does part of the reasoning for the model: the
   wolves-first rule needs only this number.
3. **More examples.** 7,791 sheep training states are collected and 5,000 are used.
4. **Go on with this model** to the conversion and the simulation, and accept the weaker avoidance.
