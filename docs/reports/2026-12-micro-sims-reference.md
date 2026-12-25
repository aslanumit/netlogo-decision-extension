# Reference runs of the micro-simulations (plan Task 2)

Date: 2026-12-15 (runs finished 2026-12-16). Plan:
`docs/superpowers/plans/2026-12-15-micro-sims-decision-models.md`.

These runs are the baseline the decision models will be compared with: the library model
`demo/micro-sims/Wolf Sheep Predation - Micro-Sims.nlogox` (NetLogo 7.1.0-alpha1), unchanged.

## Setup

- `experiments/micro-sims/reference.xml`, experiments `reference-sheep` and `reference-wolves`.
  One species uses rollouts (1, 2, 3, 5, 7, 10, 15 or 20 per decision, of length 1, 2 or 3); the
  other is random (1 rollout). 20 seeds per setting, 2,000 ticks, vision 5, death penalty -1000:
  480 runs per species.
- Efficiency is the model's own measure (1 = what random movement would give at the current
  densities), averaged over all actions of a run. Populations are means from tick 500 on.
- `python -m tools.microsims.reference_report` wrote the tables and the chart in
  `data/micro-sims/reference/` (`reference.md`, `reference.png`, per-run and per-setting CSV
  files; not in git). Values below are means over 20 runs with 95% intervals.
- Machine time, 12 threads: wolves 79 minutes; sheep 4.5 hours (other work ran alongside, and the
  machine was in low power mode for part of it).

## Results

Sheep use rollouts, wolves are random:

| Rollouts x length | Sheep efficiency | Sheep population | Wolf population |
|---|---|---|---|
| 1 (random) | 0.954 ± 0.001 | 131.9 ± 1.1 | 88.0 ± 0.2 |
| 20 x 1 | 1.570 ± 0.003 | 165.9 ± 1.2 | 112.8 ± 0.5 |
| 20 x 2 | 1.962 ± 0.005 | 218.0 ± 1.6 | 100.5 ± 0.8 |
| 20 x 3 | 2.060 ± 0.008 | 258.1 ± 1.9 | 80.2 ± 1.0 |

Wolves use rollouts, sheep are random:

| Rollouts x length | Wolf efficiency | Sheep population | Wolf population |
|---|---|---|---|
| 1 (random) | 0.843 ± 0.006 | 131.9 ± 1.1 | 88.0 ± 0.2 |
| 20 x 1 | 1.453 ± 0.006 | 76.3 ± 0.6 | 84.1 ± 0.3 |
| 20 x 2 | 1.998 ± 0.013 | 55.3 ± 0.5 | 72.7 ± 0.4 |
| 20 x 3 | 2.242 ± 0.016 | 49.9 ± 0.6 | 68.0 ± 0.5 |

- Both species get better with more rollouts and with longer ones, at every step of the grid.
- For sheep, length 2 and 3 give nearly the same efficiency up to about 7 rollouts; length 3 is
  ahead at 20. The sheep population keeps growing with the number of rollouts and has not
  levelled off at 20.
- For wolves, efficiency still rises at 20 rollouts for every length.

## Against the paper

Values read from the paper's text and figures (same vision, ticks and repetitions):

| | Paper, random | Ours, random | Paper, 20 rollouts | Ours, 20 x 3 |
|---|---|---|---|---|
| Sheep efficiency | 0.93 | 0.954 | 2.8 | 2.06 |
| Sheep population (sheep use rollouts) | 161 | 131.9 | 315 | 258.1 |
| Wolf efficiency | 0.79 | 0.843 | 0.98 | 2.24 |
| Sheep population (wolves use rollouts) | 162 | 131.9 | 134 | 49.9 |

- The direction of every effect is the same as in the paper.
- The sizes are not. Sheep gain less than in the paper (2.06 against 2.8). Wolves gain far more:
  in the paper, wolves with 20 rollouts stay just below the random-movement mark of 1 (0.98); here
  they reach 2.24 and cut the sheep population to 50.
- The random baselines differ too (132 sheep against 161), so the two models do not have the same
  rules or parameter values. The library model is a later version (2024) than the paper's (2018).
  **What differs has not been looked into.** Candidates to check: slider defaults (gains,
  thresholds, regrowth time, initial numbers), the reproduction rule, and how wolves catch sheep.
- For the pre-print this means the comparison baseline is the library model as it is today, with
  the numbers above; the paper's numbers cannot serve as the baseline.
