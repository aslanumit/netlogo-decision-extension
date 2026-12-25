# `sheep-patches` repeated with another seed (2026-12-24)

Run `data/micro-sims/models/sheep-patches-seed1/`: the training files (same hashes), prompt and settings of
`sheep-patches` (`2026-12-23-sheep-patches-run.md`), with seed 1 instead of 0. The seed sets the starting values
of the adapters and the order of the batches. 10,000 steps from the base model, 116 minutes. Purpose: how much
does a result move by chance?

**Result: about 1 point of agreement and 1 of regret.** The repeat is slightly better: agreement 69.4% (seed 0:
68.6%), regret 11.17 (12.01).

All numbers are on the 2,000 validation states. The test set was not used.

| | Agreement (not three-way ties) | Agreement, a death possible | Regret | Takes the least deadly move (1) | Lands on grass (2) |
|---|---|---|---|---|---|
| **`sheep-patches-seed1`** | **69.4%** | **66.3%** | **11.17** | **70.8%** | **95.1%** |
| `sheep-patches` (seed 0) | 68.6% | 64.2% | 12.01 | 68.1% | 96.3% |
| Mean of the two | 69.0% | 65.3% | 11.59 | 69.4% | 95.7% |
| `sheep-text-only` (angles) | 66.4% | 60.6% | 14.22 | 62.6% | 95.1% |
| `sheep-danger` (dangerous states twice) | 65.6% | 64.0% | 11.46 | 69.9% | 94.2% |
| `sheep-decay` (picture) | 68.5% | 65.4% | 11.23 | 70.1% | 95.1% |
| Grass, then far from wolves | 54.4% | 56.0% | 14.36 | 58.5% | 100% |
| Far from wolves, then grass | 52.4% | 60.4% | 10.47 | 70.1% | 62.2% |

(1) In the 795 states where the moves' death shares differ by 5 points or more. (2) In the 278 states without a
possible death where only some moves end on grass.

Differences of the repeat, with 95% intervals from resampling the 16 validation episodes:

| Against | Agreement, points | Regret | Least deadly move, points |
|---|---|---|---|
| `sheep-patches` (seed 0) | +0.9 (-1.0 to 2.6) | -0.84 (-1.96 to 0.48) | +2.6 (-0.3 to 5.4) |
| `sheep-text-only` | +3.0 (0.5 to 5.5) | -3.04 (-4.67 to -1.37) | +8.1 (5.3 to 11.3) |
| `sheep-danger` | +3.9 (1.8 to 6.0) | -0.29 (-1.28 to 0.80) | +0.9 (-2.1 to 3.8) |
| `sheep-decay` | +0.9 (-0.8 to 2.5) | -0.06 (-1.33 to 1.33) | +0.6 (-1.7 to 3.1) |

## The two seeds over the run

| Step | Seed 0: agreement, regret, picks left / straight / right | Seed 1 |
|---|---|---|
| 1,500 | 47.4%, 23.17, 75 / 5 / 20% | 44.4%, 26.19, 19 / 5 / 77% |
| 7,500 | 67.4%, 12.52, 40 / 25 / 36% | 67.3%, 12.14, 46 / 26 / 28% |
| 10,000 | 68.6%, 12.01, 43 / 21 / 36% | 69.4%, 11.17, 44 / 20 / 35% |

- **Early checkpoints depend on luck.** At step 1,500 the two lean to opposite sides and are 3 points apart. The
  check at that step can only show that a model has started to learn.
- The finished models make the same choice in 85% of the states.
- Validation loss at the end: 0.75 against 0.80; training loss over the last 500 steps 0.70 against 0.66.

## What this means for the earlier comparisons

- **Patches against angles:** both seeds are better than `sheep-text-only`, by 2.2 and 3.0 points of agreement
  and 2.2 and 3.0 of regret. That is more than the two seeds differ (0.9 and 0.84), so the effect is probably
  real. The version with angles was trained once only.
- **Dangerous states twice:** no gain in regret, and lower agreement than both seeds.
- **Picture:** `sheep-decay` is level with the text-only prompt.
- **Two runs give a rough idea of the spread, not a measurement of it.** Differences of about 1 point of
  agreement or 1 of regret between single runs should not be claimed.

## Converted for the extension

`~/.netlogo-decision/models/Qwen3.5-0.8B-MicroSims-sheep-patches-seed1-BF16.gguf` (1.56 GB; nothing uploaded),
measured through `llama-server` on the same 2,000 states:

- Same choice as the original in 98.8% of the states, mean probability difference 0.0060 (gates: 95% and 0.01).
  Agreement 69.6%, regret 11.02.
- Time: 46 ms per request (median). In NetLogo 49 ms per decision (10 ticks, 313 decisions, 35 x 35 world);
  `sheep-decay`, with its picture and longer text, took 98.6 ms in a 12-tick test.

## Next step (the author decides)

The simulation: `sheep-patches-seed1`, the better of the two on the validation states, against random and
micro-sims sheep. Final numbers for the pre-print come from
the test set, which has not been used, and should name both seeds.
