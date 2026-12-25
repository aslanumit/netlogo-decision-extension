# Micro-sims with a small decision model: results (2026-12-25)

All results of the pre-print's experiments in one place, with settings, seeds and uncertainty. Each section names the report with
the details. Numbers on the validation set were recomputed from the stored answers for this report.

## In short

- **What was done.** The sheep of Head & Wilensky's (2018) Wolf Sheep model with micro-simulations choose their moves by a small
  language model (Qwen3.5-0.8B with LoRA) instead of rollouts. It was trained on the best moves according to the micro-simulations
  themselves, and runs on the same computer as NetLogo, through the `decision` extension.
- **Single decisions.** On 2,000 unseen test states the trained model picks one of the teacher's best moves in 70.0% (random 34.1%).
  Two larger models without training reach 51.6% (`gemini-decision-2`) and 40.9% (Gemma 4 12B).
- **In the simulation.** In the full world, the trained sheep find food like sheep with 10 rollouts (efficiency 1.95), and the
  populations are between those with 20 and 50 rollouts.
- **A collective effect.** Trained sheep go to grass as reliably as the best micro-sims sheep, but another sheep eats it first in
  about a fifth of the cases. They gather on the same patches, which nobody taught them.
- **The micro-simulations remain faster and, from 50 rollouts on, better.** This work explores the alternative; it does not replace
  them.

![Quality of single decisions against the time per decision](figures/quality-speed.png)

Test states; the numbers on the blue line are rollouts per decision. The points of the micro-sims are imitated outside NetLogo
(section 6); their times are from NetLogo.

## 1. Setup

| | |
|---|---|
| World | NetLogo's "Wolf Sheep Predation - Micro-Sims" (7.1.0-alpha1), its cognitive model unchanged; 51 x 51 patches, 50 sheep and 50 wolves at the start; vision 5; death penalty -1000, as in the paper |
| Decision | Each tick, each sheep turns 30 degrees left, goes straight or turns 30 degrees right, and moves 1 patch. Wolves move at random |
| Teacher | The cognitive model's rollouts (length 3, discount 0.8) outside NetLogo, 100,000 per move; checked against NetLogo's (`2026-12-22-relabelled-sheep-sets.md`) |
| Label | The teacher's best move, drawn at random among equally good ones |
| Input | Text only, about 490 tokens: the rules, the sheep's energy, the ground where each move lands, positions of the 6 nearest wolves (with facing) and sheep and of the grass within 3.75 patches, as patches ahead and to the right. The teacher sees everything within 5 patches |
| Data | Sheep in worlds driven by 1, 3, 10 or 20 rollouts: 5,000 states for training (40 episodes), 2,000 for validation (16), 2,000 for the test (16); no episode in two sets |
| Model | Qwen3.5-0.8B-Base, LoRA rank 8, learning rate 1e-4 with cosine decay to 0, batch size 2, 4 passes; the loss covers the answer's one token. About 2 hours on a MacBook Pro M5 Max (36 GB) |

**Measures.** *Agreement*: how often the choice is one of the teacher's best moves (states where all three are equal left out).
*Regret*: the teacher's value of its best move minus that of the choice, in units of energy; a death costs 1000. *Least deadly
move*: in states where the moves' death shares differ by 5 points or more. *Food efficiency*: NetLogo's own measure, 1 is what
random movement would find. Intervals are 95%, from resampling episodes; they cover the choice of states, not the luck of a
training run.

## 2. Training runs

Validation set, 2,000 states. Every run starts from the base model.

| Run | What was new | Agreement | Regret | Least deadly move |
|---|---|---|---|---|
| `sheep` | Picture and rules text; labels drawn from the teacher's values | 37.5% (35.4 to 40.0) | 27.2 (24.8 to 29.7) | 42.6% |
| `sheep-textview` | The surroundings also as text; best-move labels | 55.2% (52.5 to 57.7) | 18.6 (15.5 to 22.1) | 49.7% |
| `sheep-decay` | Twice as long, decaying learning rate | 68.5% (66.2 to 71.1) | 11.2 (8.6 to 14.1) | 70.1% |
| `sheep-text-only` | No picture; angles and distances | 66.4% (64.1 to 68.8) | 14.2 (11.4 to 17.1) | 62.6% |
| `sheep-patches` | Patches ahead and to the right instead | 68.6% (65.9 to 71.6) | 12.0 (9.3 to 14.8) | 68.1% |
| `sheep-patches-seed1` | The same with another seed | 69.4% (66.6 to 72.5) | 11.2 (8.5 to 14.0) | 70.8% |
| `sheep-danger` | More states, dangerous ones twice | 65.6% (63.3 to 67.4) | 11.5 (9.0 to 14.1) | 69.9% |
| **`sheep-contest`** | 1,406 choices between contested grass added; seed 1 | **71.0%** (67.6 to 74.4) | **10.6** (8.1 to 12.9) | **69.9%** |

- **The picture taught nothing by itself.** The first run answered "left" in nearly every state; three more setups with pictures did
  not learn either. With the surroundings as text the model learned.
- **How positions are written matters.** The same information as angles and distances gave a regret of 14.2, as patches ahead and to
  the right 12.0 and 11.2 (two seeds). The version with angles was trained once.
- **Two seeds differ by about 1 point of agreement and 1 of regret.** Differences of that size between the last runs, among them the
  gain of `sheep-contest`, may be chance.
- **Emphasis did not help:** showing dangerous states twice cost agreement and brought no clear gain in regret.
- `sheep-contest` was meant to teach sheep to avoid grass that others can reach. It fitted its examples (77%) and hardly carried
  the skill over: on 269 new choices it takes the least contested grass in 56% (before 51%, teacher 78%).

Reports: `2026-12-23-*-run.md`, `2026-12-24-sheep-patches-seed1-run.md`, `2026-12-24-sheep-contest-run.md`.

## 3. The final model on the test set

`sheep-contest`, chosen on the validation set and measured once on the test set (`2026-12-25-test-set.md`,
`2026-12-25-model-comparison.md`):

| Test set, 2,000 states | Agreement | Regret | Least deadly move | Lands on grass (1) | Time per decision |
|---|---|---|---|---|---|
| **`sheep-contest`, 0.8B, trained** | **70.0%** (67.6 to 72.3) | **11.2** (9.1 to 13.5) | **68.1%** (65.4 to 70.7) | 95.7% | 30 ms |
| `gemini-decision-2` | 51.6% (49.9 to 53.2) | 20.4 (17.2 to 23.7) | 45.9% (43.1 to 48.8) | 98.6% | 277 ms |
| Gemma 4 12B (4-bit) | 40.9% (38.9 to 42.8) | 24.3 (20.8 to 27.9) | 34.9% (32.3 to 37.6) | 99.7% | 397 ms |
| The 0.8B base model, untrained | 40.6% (38.3 to 42.8) | 25.6 (22.1 to 29.3) | 47.0% (43.4 to 50.8) | 48.6% | |
| Rule: grass, then far from wolves | 55.8% | 13.2 | 61.2% | 100% | |
| Rule: far from wolves, then grass | 52.7% | 10.5 | 69.4% | 64.6% | |
| Random | 34.1% | 26.0 | 35.4% | 49.7% | |

(1) In the 288 states without a possible death where only some moves end on grass.

- All of the skill comes from the training: the untrained 0.8B model answers "left" in every state.
- The larger models know what grass is for and heed the wolves little or not at all. They got no training and one wording of the
  prompt, so this does not show which model is better in general.
- **The model's mistakes are rarer than those of the simple wolves-first rule but cost as much:** the regrets do not differ clearly.
- Against real sheep with 20 rollouts, in the 674 states these were in: agreement 72.7% against 57.3%, regret 7.9 against 8.3 (no
  clear difference).

## 4. In the simulation

`2026-12-25-full-world.md`. Full world, the same 4 seeds for all, 500 ticks; means (standard deviation between seeds):

![Food, sheep and wolves by the number of rollouts, with the level of the trained sheep](figures/full-contest.png)

| Sheep | Food efficiency | Sheep | Wolves |
|---|---|---|---|
| Random | 0.95 (0.01) | 127 (6) | 88.3 (1.0) |
| 5 rollouts | 1.83 (0.03) | 164 (4) | 120.9 (2.5) |
| 10 rollouts | 1.93 (0.02) | 191 (10) | 112.0 (4.5) |
| 20 rollouts | 2.11 (0.04) | 262 (11) | 78.6 (6.4) |
| 50 rollouts | 2.60 (0.05) | 394 (2) | 2.3 (1.5) |
| 200 rollouts | 2.72 (0.04) | 400 (1) | 0.0 (0.0) |
| **Trained (`sheep-contest`)** | **1.95 (0.08)** | **356 (11)** | **19.1 (5.7)** |

- Any skilled sheep push the wolves back, the trained ones too. With the trained sheep the wolves had not died out by tick 500.
- In a smaller world (35 x 35, 300 ticks) `sheep-contest` and `sheep-patches-seed1` find the same amount of food (1.96), and the order
  of all arms is the same (`2026-12-24-patches-seed1-simulation.md`).

## 5. Where the food is lost

`2026-12-24-food-gap.md`. The same worlds, measured step by step:

| Full world | Goes to grass when it is in reach | Eats when it goes | Other sheep on its patch |
|---|---|---|---|
| 20 rollouts | 90% | 98% | 0.18 |
| 50 rollouts | 98% | 93% | 0.28 |
| 200 rollouts | 99% | 92% | 0.37 |
| **Trained** | **97%** | **81%** | **0.63** |

- The whole loss is on arrival: another sheep was there first.
- **Tested and ruled out:** worse choices in the states the trained sheep get into; too much caution (more rollouts bring more food);
  always taking the top move (drawing moves from the probabilities at temperature 0.3 changed nothing); a fixed habit where all moves
  are equal; walking in circles.
- **Part of it** is that the model ignores other sheep: micro-sims sheep that cannot see other sheep lose 0.2 of efficiency; the
  trained sheep are 0.5 behind 50 rollouts in the small world.
- The rest is not explained. The teacher cannot teach it: it imagines the other sheep moving at random.

## 6. Speed

- A decision of the trained model takes 29 to 30 ms in NetLogo, nearly all of it reading the prompt. Since 2026-12-24 the extension
  lets the model read the shared rules once (47 ms before; `2026-12-24-shared-context-speed.md`).
- Micro-sims in NetLogo take 0.4 ms (5 rollouts), 1.2 ms (20), 2.8 ms (50) and 12 ms (200).
- Their quality in the first figure comes from imitating them with the offline teacher on the test states (agreement 49.3, 54.0,
  59.7, 69.1 and 82.3% with 5, 10, 20, 50 and 200 rollouts; mean of 5 repetitions). In the states of real sheep the imitation is
  close to them but somewhat better: 53.5% against 48.4% with 10 rollouts, 60.3% against 57.3% with 20.
- **By single decisions the trained model is level with about 50 rollouts in agreement and with 20 to 50 in regret, at about ten
  times the time of 50 rollouts.**

## 7. A detail of the library's micro-simulations

The library's code compares the *total* reward that the rollouts of each move brought, not the mean: `run-micro-sims` adds the rewards
up and counts the samples, but reports the sums. The first moves are drawn at random, so a move that was tried more often has a larger
total. The paper describes expected values, and the model's own plot divides by the samples. All micro-sims numbers here come from
the unchanged library model. The teacher of our training data uses the mean.

It hardly matters. In a scratch copy that divides by the samples (35 x 35 world, 4 seeds, 300 ticks), the food efficiency is 2.08 (0.03)
instead of 1.98 (0.03) with 10 rollouts, 2.18 (0.06) instead of 2.21 (0.04) with 20, and 2.56 (0.13) instead of 2.47 (0.11) with 50. It
does not explain why our reference runs find less food than the paper reports (2.06 against 2.8 with 20 rollouts).

## 8. Limits

- One world, one species: the wolves move at random, and no wolf model was trained.
- One final model. Two seeds were compared for one setup only; the spread between training runs is known roughly.
- 4 seeds per simulation. The populations depend on few wolves and vary more than the food efficiency.
- Agreement and regret are measured against a teacher that looks 3 steps ahead and imagines everyone else at random. They do not show
  collective effects, which is how the food gap stayed hidden.
- The library's model is not the code of the 2018 paper; our reference runs reproduce the direction of every effect and not all of its
  values (`2026-12-micro-sims-reference.md`).
- The larger models were not trained, and tried with one wording.
- Two things are arguments and not results: that a language model may carry over to other situations or models through what its base model
  knows, and that such models may show behaviour worth studying. The flocking is one example of the second.

## 9. Reproducing it

Settings: `experiments/micro-sims/config.yaml`; code: `tools/microsims/`. Data, runs and stored answers are in `data/micro-sims/` (not in
git). The figures: `python -m tools.microsims.full_world_figure` and `python -m tools.microsims.quality_speed_figure --points
docs/reports/figures/quality-speed.json`.

## 10. Availability

- **The trained language model:** `umitaslan/NetLogo-MicroSims-Sheep-0.8B-GGUF` on Hugging Face (GGUF, 1.56 GB; CC BY-NC-SA 3.0), published
  on 2026-12-25. It is not in the extension's zip; the demo downloads it by name.
- **The extension, the NetLogo demo and the code of this study:** this repository. The code is under the MIT license; the models made
  from NetLogo's library, and `tools/microsims/teacher.c`, are under CC BY-NC-SA 3.0 (`demo/LICENSE.md`).
- **The collected states, runs and stored answers** are not published.
