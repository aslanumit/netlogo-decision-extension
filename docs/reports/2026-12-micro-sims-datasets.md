# Data sets for gate G2 (plan Task 5)

> **Note of 2026-12-16.** This report describes the data sets as built on 2026-12-15. Since then:
> (1) the sets were re-collected with a `view` column and rebuilt with a text view in the prompt;
> the states, labels and teacher values are the same, only the text is longer. (2) The first sheep
> model trained on the sets described here did not learn. (3) The "loss floor" below (the targets'
> entropy) is not reachable: in sheep states with a possible death the targets are sharper than
> 400 rollouts support. See "Current state" in the plan.

Date: 2026-12-15. Plan: `docs/superpowers/plans/2026-12-15-micro-sims-decision-models.md`.
Settings: `experiments/micro-sims/config.yaml`: as approved at gate G1 (start with 5,000 training
states per species), with the teacher raised from 50 to 400 rollouts per action after the first
pass of gate G2.

Files (in `data/micro-sims/datasets/`, not in git): `<species>/train.jsonl`, `val.jsonl`,
`test.jsonl` (one JSON line per example: picture path, text, label, target, Q and standard error
per action, flags), `report.md` (the tables below) and `examples.html` (cards of ties, states with
a death in a rollout, and clear states without one, from the training sets).

## How they were made

- `python -m tools.microsims.collect --set val|test|train`: 16 / 16 / 40 episodes per species of
  300 ticks, seeds 200001+ / 300001+ / 100001+, so no episode is shared between sets. The
  collected species is driven by 1, 3, 10 or 20 rollouts (a quarter of the episodes each), the
  other species moves randomly. Examples from tick 50 on; chance per animal and tick 0.004 (sheep)
  and 0.012 (wolves). Teacher: 400 rollouts per action, length 3.
- `python -m tools.microsims.dataset`: draws the wanted number of examples at random from the
  collected ones and computes targets (softmax(Q / 1.0)) and labels (sampled from the target).
- Time, 8 threads: sheep 450 s + 600 s + 1,121 s, wolves 246 s + 252 s + 284 s. The machine was
  in low power mode for part of it and the reference runs were still going. The pictures and rows
  take 1.3 GB.

## Why 400 rollouts

At the first pass of gate G2 (50 rollouts) the decision was "more teacher rollouts first". A
separate set with 800 rollouts per action (606 sheep and 667 wolf states) gave:

| K per action | Sheep: same best action, all states | Sheep: mean regret | Wolves: same best action, all states | Wolves: mean regret |
|---|---|---|---|---|
| 50 | 0.817 | 4.35 | 0.880 | 0.37 |
| 100 | 0.870 | 2.61 | 0.909 | 0.15 |
| 200 | 0.904 | 1.40 | 0.925 | 0.08 |
| 400 | 0.929 | 0.61 | 0.946 | 0.05 |

"Same best action": two disjoint sets of K rollouts name the same action. "Mean regret": the
reward given up by the choice of the first K rollouts, judged by the last K. The rows keep the
raw rewards of all 400 rollouts, so a smaller number can be used by changing `teacher.rollouts`
in the config, without new runs.

## The numbers (400 rollouts)

| Species | Set | Examples (collected) | Episodes | Labels left / straight / right | Best action left / straight / right | Exact ties (three-way) | Clear | Death in a rollout | Mean target entropy (nats) | Label is a best action (all / clear) |
|---|---|---|---|---|---|---|---|---|---|---|
| sheep | train | 5000 (7791) | 40 | 37% / 26% / 37% | 35% / 21% / 34% | 9.6% (6.6%) | 86.9% | 59.3% | 0.392 | 86.6% / 86.8% |
| sheep | val | 2000 (3155) | 16 | 38% / 25% / 37% | 35% / 21% / 34% | 10.7% (7.4%) | 86.4% | 59.8% | 0.397 | 86.6% / 86.5% |
| sheep | test | 2000 (3092) | 16 | 39% / 24% / 37% | 36% / 21% / 35% | 7.8% (5.5%) | 88.4% | 57.9% | 0.375 | 87.2% / 88.0% |
| wolves | train | 5000 (9145) | 40 | 36% / 29% / 36% | 31% / 17% / 31% | 20.3% (20.0%) | 73.6% | 7.5% | 0.652 | 80.1% / 78.0% |
| wolves | val | 2000 (3680) | 16 | 34% / 30% / 35% | 21% / 11% / 21% | 46.9% (46.8%) | 49.1% | 9.8% | 0.779 | 87.8% / 81.0% |
| wolves | test | 2000 (3683) | 16 | 35% / 29% / 36% | 21% / 12% / 22% | 45.6% (45.3%) | 50.4% | 8.8% | 0.805 | 86.2% / 78.1% |

| Species | Set | Examples per behaviour rollouts | Median energy |
|---|---|---|---|
| sheep | train | 1: 869, 3: 1086, 10: 1307, 20: 1738 | 30 |
| sheep | val | 1: 341, 3: 416, 10: 570, 20: 673 | 31 |
| sheep | test | 1: 354, 3: 414, 10: 558, 20: 674 | 29 |
| wolves | train | 1: 1642, 3: 1425, 10: 1071, 20: 862 | 31 |
| wolves | val | 1: 582, 3: 574, 10: 464, 20: 380 | 29 |
| wolves | test | 1: 575, 3: 554, 10: 447, 20: 424 | 28 |

"Clear" is the plan's definition: the top target probability is at least 0.05 above the second.

Checks: every picture file exists, no placeholder is left in any text, no example id occurs
twice, ticks run from 50 to 299, every collected row has 400 rewards per action.

Against the first pass with 50 rollouts (training sets):

| | Sheep, 50 | Sheep, 400 | Wolves, 50 | Wolves, 400 |
|---|---|---|---|---|
| Median of the largest standard error of Q per example | 12.8 | 4.5 | 0.0 | 0.09 |
| Median gap between the two best actions | 2.6 | 3.1 | 0.0 | 0.06 |
| Exact ties for the best action | 11.3% | 9.6% | 53.4% | 48.2% |
| Mean target entropy (nats) | 0.416 | 0.392 | 0.797 | 0.809 |
| A death in at least one rollout | 54.4% | 59.3% | 9.5% | 8.6% |

(The two passes are different random draws of the same episodes' animals, so small differences
are not all due to the number of rollouts.)

## Wolf ties thinned (gate G2, second pass)

Decision of 2026-12-15: "Thin out the wolf ties first". In the wolf training set, exact three-way
ties are 20% of the 5,000 examples (`three_way_tie_share` in the config) instead of the 48% that
were collected (4,425 of 9,145); the other 4,000 are drawn from the 4,720 collected examples that
are not such ties. Validation and test keep the collected mix, so losses on them are comparable with the
earlier numbers. The table above is the data as trained on.

## What to know before training

1. **The loss floor.** A model that outputs exactly the targets would have a loss of about 0.39
   nats on the sheep labels and 0.80 on the wolf labels; a uniform guess has 1.10. That leaves
   room of about 0.71 nats for sheep and 0.30 for wolves.
2. **Nearly half of the collected wolf examples are exact three-way ties** (45% to 48%): no sheep
   can be reached in three steps, all rollouts cost the same, and the label is a uniform draw.
   The training set holds 20% of them (see above); validation and test hold the collected share.
3. **The teacher is less noisy than before, not noise-free.** For sheep the typical standard
   error of Q (4.5) is still above the typical gap between the two best actions (3.1), because a
   rare death weighs -1000. On the 800-rollout set, two independent teachers with 400 rollouts
   agree on the best action in 93% of all sheep states and 95% of all wolf states. Agreement of a
   model with the teacher's best action cannot be expected above roughly that; the offline
   evaluation should also report the reward of a model's choice under the teacher's Q values
   (regret), which does not depend on which of two near-equal actions is named.
4. **Sampled labels.** The label is one of the teacher's best actions in 87% of the examples of
   both species; the rest are draws of other actions, as the rule intends.
5. **Behaviour mix.** Sheep examples lean towards episodes with stronger sheep (20 rollouts: 35%,
   1 rollout: 17%), because those episodes hold more sheep. Wolves lean slightly the other way.
6. **Training time is not measured for this prompt.** The spike's 0.72 s per step (batch 4) was
   for about 190 tokens per example; these have about 390 (270 or 246 text, 121 picture). 5,000
   examples for 2 epochs are 2,500 steps.
