# Sheep model with dangerous states counting more (2026-12-23)

Run `data/micro-sims/models/sheep-danger/`: the prompt and settings of `sheep-patches`
(`2026-12-23-sheep-patches-run.md`) with another training mix (commit `8a0383f`): all 7,791 collected states
instead of 5,000, and the 2,965 dangerous ones (the moves' death shares differ by 5 points or more) twice per
pass. 2 passes over 10,756 rows, 10,756 steps from the base model, 127 minutes with the measurements next to
it. Settings and file hashes are in its `run.json`.

**Result: no clear gain.** Regret is about the same as for `sheep-patches` (11.46 against 12.01, within the
uncertainty), and agreement is lower (65.6% against 68.6%). The model gave up some quality in calm states for a
small, uncertain improvement with wolves.

All numbers are on the 2,000 validation states. The test set was not used.

| | Agreement (not three-way ties) | Agreement, a death possible | Regret | Takes the least deadly move (1) | Lands on grass (2) |
|---|---|---|---|---|---|
| **`sheep-danger`** | **65.6%** | **64.0%** | **11.46** | **69.9%** | **94.2%** |
| `sheep-patches` | 68.6% | 64.2% | 12.01 | 68.1% | 96.3% |
| `sheep-decay` (picture) | 68.5% | 65.4% | 11.23 | 70.1% | 95.1% |
| Grass, then far from wolves | 54.4% | 56.0% | 14.36 | 58.5% | 100% |
| Far from wolves, then grass | 52.4% | 60.4% | 10.47 | 70.1% | 62.2% |

(1) In the 795 states where danger differs. (2) In the 278 states without a possible death where only some moves
end on grass.

Differences, with 95% intervals from resampling the 16 validation episodes:

| `sheep-danger` against | Agreement, points | Regret | Least deadly move, points |
|---|---|---|---|
| `sheep-patches` | -3.0 (-5.1 to -0.9) | -0.55 (-1.63 to 0.52) | +1.7 (-0.8 to 4.2) |
| `sheep-decay` | -3.0 (-4.5 to -1.4) | +0.23 (-1.18 to 1.59) | -0.3 (-2.4 to 1.8) |
| Its own step 7,500 | +5.1 (3.7 to 6.7) | -2.61 (-3.96 to -1.41) | +2.5 (0.4 to 4.6) |

The intervals cover the choice of validation states, not the luck of a training run.

## Where it is better and worse than `sheep-patches`

| States | Number | `sheep-danger` | `sheep-patches` |
|---|---|---|---|
| Only wolves can kill, danger differs: least deadly move | 774 | 70.3% | 68.2% |
| ... regret | | 23.24 | 25.25 |
| The sheep can also starve: least deadly move | 21 | 54.8% | 66.7% |
| ... regret | | 144.05 | 123.44 |
| No death possible, some moves end on grass: agreement | 278 | 80.9% | 87.2% |
| No death possible, no difference in landing grass: agreement | 385 | 61.0% | 70.4% |

The 21 states in which the sheep can starve hold 13% of its regret. There are too few of them to compare the
models on them alone.

## Over the run

| Step | Agreement | Regret | Picks left / straight / right |
|---|---|---|---|
| 1,000 | 46.2% | 23.66 | 74 / 9 / 17% |
| 1,500 | 46.7% | 23.02 | 75 / 16 / 8% |
| 7,500 | 60.5% | 14.08 | 52 / 6 / 42% |
| 10,756 | 65.6% | 11.46 | 43 / 16 / 41% |

The validation loss ended at 0.81 (`sheep-patches`: 0.80) and was flat from step 9,750 on. The training losses
cannot be compared, since the mix is harder.

## What this does and does not show

- **Showing dangerous states more often moves the balance, not the level.** The label says only which move is
  best, not how bad the others are, and repeating an example does not add that.
- **2,791 more states did not raise the level either.** Three models with different inputs or mixes
  (`sheep-decay`, `sheep-patches`, `sheep-danger`) end at a regret of 11 to 12 and take the least deadly move in
  68 to 70% of the dangerous states. This may be the limit of this model size, this amount of data or these
  labels; the runs do not tell which.
- The effects of the extra states and of the repetition are not separated.
- **One run each, one seed.**

## Next steps (the author decides)

1. **Take `sheep-patches` to the simulation** (conversion, parity, then the comparison with random and
   micro-sims sheep). It has the higher agreement at about the same regret, and the simpler training set.
2. **Repeat `sheep-patches` with another seed**, to know how much a result moves by chance.
3. **Teach the value of every move**, not only the best one: the loss would use the teacher's values, so that a
   deadly mistake costs more than a small one. This is the full form of the idea and needs a loss that the stock
   trainer does not have.
