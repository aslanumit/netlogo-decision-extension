# Sheep model on the text-only prompt with patches ahead and to the right (2026-12-23)

Run `data/micro-sims/models/sheep-patches/`: the states, labels, settings and text of `sheep-text-only`
(`2026-12-23-sheep-text-only-run.md`), except that positions are patches ahead and to the right instead of
angle and distance (commit `3294b90`). 10,000 steps from the base model, 124 minutes with the measurements
next to it. Settings and file hashes are in its `run.json`.

**Result: better than with angles, and level with `sheep-decay`, which also had a picture.** Agreement 68.6%,
regret 12.01.

All numbers are on the 2,000 validation states. The test set was not used.

| | Agreement (not three-way ties) | Agreement, a death possible | Regret | Takes the least deadly move (1) | Lands on grass (2) |
|---|---|---|---|---|---|
| **`sheep-patches`** | **68.6%** | **64.2%** | **12.01** | **68.1%** | **96.3%** |
| `sheep-text-only` (angles) | 66.4% | 60.6% | 14.22 | 62.6% | 95.1% |
| `sheep-decay` (picture) | 68.5% | 65.4% | 11.23 | 70.1% | 95.1% |
| Grass, then far from wolves | 54.4% | 56.0% | 14.36 | 58.5% | 100% |
| Far from wolves, then grass | 52.4% | 60.4% | 10.47 | 70.1% | 62.2% |
| Always left | 40.0% | 43.8% | 27.04 | 48.7% | 48.6% |
| Random | 34.4% | 35.5% | 26.60 | 35.5% | 51.0% |

(1) In the 795 states where the moves' death shares differ by 5 points or more. (2) In the 278 states without a
possible death where only some moves end on grass.

Differences of `sheep-patches`, with 95% intervals from resampling the 16 validation episodes:

| Against | Agreement, points | Regret | Least deadly move, points |
|---|---|---|---|
| `sheep-text-only` | +2.2 (-0.0 to 4.4) | -2.20 (-3.48 to -1.01) | +5.5 (2.6 to 8.7) |
| `sheep-decay` | +0.0 (-1.5 to 1.5) | +0.78 (-0.37 to 1.83) | -2.0 (-4.0 to 0.1) |
| Its own step 7,500 | +1.2 (0.2 to 2.3) | -0.51 (-0.99 to -0.02) | +2.1 (0.8 to 3.5) |

The intervals cover the choice of validation states, not the luck of a training run.

## Over the run

In brackets: with the model's overall preference for a label removed.

| Step | Agreement | Regret | Takes the least deadly move | Picks left / straight / right |
|---|---|---|---|---|
| 1,000 | 46.7% | 23.82 | not computed | 82 / 3 / 16% |
| 1,500 | 47.4% (47.5%) | 23.17 (22.51) | not computed | 75 / 5 / 20% |
| 5,000 | 53.6% (53.6%) | 18.40 (18.75) | 53.1% | 26 / 15 / 59% |
| 7,500 | 67.4% (67.9%) | 12.52 (12.53) | 66.0% | 40 / 25 / 36% |
| 10,000 | 68.6% (68.9%) | 12.01 (12.08) | 68.1% | 43 / 21 / 36% |

- **Step 5,000 misled.** There it was 5.9 points behind `sheep-text-only`, and 2.9 ahead at step 7,500. Most of
  what these runs learn about wolves comes after step 5,000. Comparisons between runs at that step say little.
- **Losses at the end** (validation; training over the last 500 steps): 0.80 and 0.66; `sheep-text-only` 0.82 and
  0.62; `sheep-decay` 0.78 and 0.60. The validation loss was nearly flat from step 8,500 on.

## Where its mistakes are

The least deadly move, in the 795 states where danger differs:

| | States | `sheep-patches` | `sheep-text-only` | `sheep-decay` |
|---|---|---|---|---|
| 1 wolf listed | 104 | 72.6% | 68.8% | 77.4% |
| 2 wolves | 173 | 72.5% | 66.8% | 71.7% |
| 3 or more | 516 | 65.6% | 59.9% | 68.0% |
| Nearest wolf closer than 1.5 patches | 157 | 58.9% | 53.2% | 62.1% |
| 1.5 to 2.5 patches | 294 | 66.8% | 61.7% | 65.8% |
| 2.5 patches or more | 344 | 73.5% | 67.7% | 77.5% |

(The distances are computed from the numbers in this prompt; the groups differ by a few states from the table in
the report of `sheep-text-only`.)

- 92% of its regret comes from the 795 states where danger differs, 40% of all states.
- 11% comes from only 21 of them, in which the sheep has less than 3 energy and can also starve. Such states are
  rare in training too: 47 of 5,000.

## What this does and does not show

- **The way positions are written matters**, most of all for avoiding wolves. The two runs differ in nothing else.
- **A model without a picture can be level with one that had it.** Earlier the missing picture was a possible
  reason for the weaker result of `sheep-text-only`; the angles are the better explanation.
- **One run each, one seed.** How much a result moves when a training is repeated has not been measured. The
  difference in agreement (2.2 points) is small enough that this matters; the difference in regret is clearer.

## Next steps (the author decides)

1. **Make costly mistakes count more.** Training treats all examples alike, while 92% of the regret comes from
   40% of the states. The simplest form shows dangerous states more often; 2,791 collected sheep training states
   are not used yet.
2. **Repeat this run with another seed**, to know how large a difference between runs is by chance. Needed
   before the pre-print claims small differences.
3. **Convert it to GGUF and run it in the simulation.** It is the first good model that fits the prompt in force.
