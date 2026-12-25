# Sheep model with a decaying learning rate (2026-12-23)

Run `data/micro-sims/models/sheep-decay/`: the same data and settings as `sheep-textview`
(`2026-12-23-sheep-textview-run.md`), with 4 passes instead of 2 (10,000 steps) and a cosine decay of the
learning rate from 1e-4 to 0. From the base model; settings and file hashes are in its `run.json`.

**Result: the model eats grass and avoids wolves.** It names a best action far more often than the
simple rules (68.5% against 54.4% and 52.4%). It loses less reward than the grass-first rule and about as
much as the wolves-first rule. It stopped improving at about step 7,500.

All numbers are on the 2,000 validation states. The test set was not used.

| | Agreement (not three-way ties) | Agreement, a death possible | Regret | Takes the least deadly move (1) | Lands on grass (2) |
|---|---|---|---|---|---|
| **Finished model** | **68.5%** | **65.4%** | **11.23** | **70.1%** | **95.1%** |
| `sheep-textview`, finished | 55.2% | 50.7% | 18.56 | 49.7% | 99.6% |
| Grass, then far from wolves | 54.4% | 56.0% | 14.36 | 58.5% | 100% |
| Far from wolves, then grass | 52.4% | 60.4% | 10.47 | 70.1% | 62.2% |
| Always left | 40.0% | 43.8% | 27.04 | 48.7% | 48.6% |
| Random | 34.4% | 35.5% | 26.60 | 35.5% | 51.0% |

(1) In the 795 states where the moves' death shares differ by 5 points or more; they hold 93% of a random
choice's regret. (2) In the 278 states without a possible death where only some moves end on grass.

Differences of the finished model, with 95% intervals from resampling the 16 validation episodes:

| Against | Agreement, points | Regret |
|---|---|---|
| Grass, then far from wolves | +14.1 (11.4 to 16.9) | -3.13 (-5.19 to -0.83) |
| Far from wolves, then grass | +16.1 (13.4 to 18.9) | +0.76 (-1.55 to 3.31) |
| Its own step 7,500 | +0.7 (-0.4 to 1.8) | +0.61 (-0.38 to 1.86) |

## Over the run

In brackets: with the model's overall preference for a label removed (fitted on half of the
episodes, scored on the other half).

| Step | Agreement | Regret | Takes the least deadly move | Picks left / straight / right |
|---|---|---|---|---|
| 1,500 | 49.7% (50.0%) | 23.50 (23.67) | 46.6% | 67 / 2 / 30% |
| 5,000 | 58.1% (62.4%) | 15.48 (13.22) | 56.5% | 46 / 35 / 19% |
| 7,500 | 67.8% (68.2%) | 10.63 (10.85) | 67.8% | 39 / 25 / 36% |
| 10,000 | 68.5% (68.0%) | 11.23 (11.55) | 70.1% | 44 / 20 / 36% |

- **The swings between labels are gone** at the end: removing the preference no longer helps.
- **The last quarter brought no measurable gain.** The trainer's validation loss stayed between 0.76
  and 0.78 from step 7,500 on, while the training loss fell from about 0.8 to 0.62. The model was
  then fitting its 5,000 examples rather than learning more. More passes over the same data are
  unlikely to help; more examples might.
- The run changed two things at once (length and decay), so it does not show which of them helped.
  At step 5,000, with the same number of steps as `sheep-textview`, it was already ahead of that model.

## The machine

The Mac overheated with the lid closed: macOS forced it to sleep almost 300 times between 01:45 and
07:00. The run was paused at step 7,687 from 07:01 to 10:11 and continued with the lid open. Neither
changes what is computed. With the lid open, 10,000 steps take about 3 hours.

## What is open

- **In the simulation.** These are choices in single states. How sheep with this model live has not
  been tested; it needs the text view in NetLogo (plan, Task 7).
- **More examples.** 7,791 sheep training states are collected and 5,000 are used. A larger set needs a
  new collection.
- **One run, one seed.** How much the result moves when the training is repeated is not known.
