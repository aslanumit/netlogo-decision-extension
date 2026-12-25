# Sheep model with contested grass in its training set (2026-12-24)

Run `data/micro-sims/models/sheep-contest/`: `sheep-patches-seed1` (`2026-12-24-sheep-patches-seed1-run.md`) with 1,406
choices between more and less contested grass added to its 5,000 states (commit `a2ca31a`; why: `2026-12-24-food-gap.md`).
Same prompt, settings and seed; 4 passes, 12,812 steps from the base model, 144 minutes.

**Result: the best model on the validation states so far, but the skill it was trained for hardly improved.** It
learned the contested choices of its training set and did not carry them over to new ones.

## The skill: contested grass

269 such choices from the worlds of the comparison, never used for training:

| | Takes the least contested grass | Agrees with the teacher | Food lost where no death is possible |
|---|---|---|---|
| **`sheep-contest`** | **56%** (+-6) | **62%** | **0.47** |
| `sheep-patches-seed1` | 51% (+-6) | 59% | 0.53 |
| Teacher | 78% (+-5) | 100% | 0 |

- The difference in agreement is 2.3 points (95% interval -3.2 to 7.8): not a clear gain.
- **On contested choices from its own training set it agrees in 77%** (300 of them; `sheep-patches-seed1`, which never saw
  them: 62%). So it fitted these examples without learning the rule behind them.

## The 2,000 validation states

| | Agreement | Regret | Takes the least deadly move | Lands on grass |
|---|---|---|---|---|
| **`sheep-contest`** | **71.0%** | **10.63** | **69.9%** | **96.2%** |
| `sheep-patches-seed1` | 69.4% | 11.17 | 70.8% | 95.1% |
| `sheep-patches` (seed 0) | 68.6% | 12.01 | 68.1% | 96.3% |

Against `sheep-patches-seed1`: +1.5 points (0.0 to 3.0), regret -0.55 (-2.56 to 0.86), least deadly move -0.8 points (-4.1
to 2.2). The smaller share of dangerous states did no visible harm. The gain is about as large as the difference
between two seeds, so it may be chance.

Validation loss at the end 0.734 (`sheep-patches-seed1`: 0.751), the lowest so far.

## A mistake in the measurements

The checks at steps 1,500 and 9,500 did not run: the waiting jobs took each other for a running measurement. The
rule for stopping a run at step 1,500 was therefore not applied. The finished model shows that the run was sound.

## Why the skill was not learned (not settled)

- **The rule is hard to see in the prompt.** To know how contested a patch is, the model has to work out, for every
  other sheep, which patches it can reach. The prompt gives their positions and not their facing.
- **1,406 examples may be too few** for a rule of this kind.

## In the simulation (2026-12-25)

Converted (`Qwen3.5-0.8B-MicroSims-sheep-contest-BF16.gguf`; the same choice as the original in 98.6% of the validation
states, 30 ms per request) and run like `sheep-patches-seed1` before: 35 x 35 world, random wolves, 4 seeds, 300 ticks.
Means over the seeds (standard deviation between seeds):

| Sheep | Food efficiency | Sheep | Wolves | Other sheep on its patch | Eats when it goes to grass |
|---|---|---|---|---|---|
| **`sheep-contest`** | **1.96** (0.17) | 167 (13) | 9.6 (7.2) | 0.66 | 81% |
| `sheep-patches-seed1` | 1.96 (0.06) | 174 (7) | 5.0 (3.9) | 0.73 | 78% (1) |
| 20 rollouts | 2.21 (0.04) | 141 (3) | 26.7 (1.7) | 0.18 | 99% |
| 50 rollouts | 2.47 (0.11) | 175 (12) | 6.4 (7.1) | 0.26 | 91% |

(1) From the worlds with seeds 500001 to 500004.

- **No difference between the two trained models** beyond the spread between seeds. The sheep meet a little less often
  on the same patch, which fits the small gain in the skill, but they do not find more food.
- At equal numbers of sheep, wolves catch them about as often as `sheep-patches-seed1` (for example 5.4% against 5.3% of a
  wolf's steps with 130 to 160 sheep).
- `sheep-contest` was therefore taken to the full world, for its better results on the validation states. Which model
  is the final one is the author's decision.

## Next steps (the author decides)

Later the same evening, sections 6 and 7 of `2026-12-24-food-gap.md` showed that even the perfect skill would close only
a small part of the food gap. This speaks against options 1 to 3.

1. **State the fact in the prompt**: in "Where each move lands you", how many other sheep can reach that patch. The
   landing lines already give the ground and the animals on the patch. This does part of the reasoning for the model.
2. **Give the other sheep's facing again**, as in `sheep-decay`. It holds what is missing, but the model still has to
   work out the rule. `sheep-decay` had it and found no more food (one trial, one seed).
3. **More contested examples** from the worlds that are saved or new ones.
4. **Accept the food gap** and report it: the trained sheep avoid wolves like 20 to 50 rollouts and find food like 10.
