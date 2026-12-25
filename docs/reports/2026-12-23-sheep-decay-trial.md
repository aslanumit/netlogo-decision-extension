# First trial of `sheep-decay` in the simulation (2026-12-23)

A trial to size the experiments of plan Task 8. One seed (400001, used by no data set), random wolves,
vision 5, the model's other settings at their defaults. Sheep chose in three ways: at random, with
the library's micro-simulations (20 rollouts of length 3), and with the trained model (best action).

**Result: in this run the trained sheep survived at least as well as sheep with 20 rollouts and found
food less well. It is one seed: the gap to random sheep is large, the comparison with rollouts needs more
runs.**

The trial was planned for 200 ticks and ended at tick 134, at the author's decision (the laptop was
needed). All numbers cover ticks 0 to 134.

| Sheep | Sheep efficiency | Escape efficiency | Mean sheep, ticks 67-134 | Mean wolves, ticks 67-134 |
|---|---|---|---|---|
| Random | 0.944 | 1.008 | 139.6 | 81.1 |
| 20 rollouts | 2.188 | 1.054 | 292.5 | 52.5 |
| **Trained model** | **1.857** | **1.058** | **332.6** | **22.8** |

Efficiency is the library model's own measure: 1 is what random movement gives at the current densities.

The reference runs (`2026-12-micro-sims-reference.md`, 20 seeds per setting, library model) over the same
ticks; mean and range over the seeds:

| Rollouts x length | Sheep efficiency | Escape efficiency | Mean sheep | Mean wolves |
|---|---|---|---|---|
| 1 (random) | 0.950 (0.931-0.979) | 1.008 (1.003-1.013) | 144 (120-161) | 81 (71-93) |
| 3 x 3 | 1.764 (1.690-1.851) | 1.018 (1.014-1.023) | 174 (155-191) | 114 (107-127) |
| 5 x 3 | 1.891 (1.797-2.022) | 1.021 (1.015-1.026) | 190 (154-219) | 108 (93-120) |
| 10 x 3 | 2.019 (1.901-2.081) | 1.034 (1.028-1.040) | 229 (204-253) | 89 (72-104) |
| 20 x 3 | 2.116 (1.993-2.195) | 1.050 (1.040-1.056) | 278 (257-303) | 60 (44-72) |

- **Food:** the model's efficiency lies between the means of 3 and 5 rollouts. It rose during the run:
  1.66, 1.78 and 2.02 in the three thirds. With 20 rollouts it was 2.02, 2.28 and 2.20.
- **Wolves:** the model's sheep and wolf numbers lie outside the ranges of the 20 seeds with 20 rollouts. The
  wolves fell to 19 at tick 134. Escape efficiency is slightly above that range too. The likely reason is
  that the wolves catch too few sheep to live; this was not looked into.
- **More sheep do not mean better choices everywhere.** Fewer wolves leave more sheep, whatever the
  sheep's food efficiency, and one run cannot separate the model's effect from chance in the dynamics.

## Time

35,933 decisions in 2,981 s without the waiting time: 83 ms per decision (98.6 ms in the 12-tick timing
run). At the end, with 354 sheep, a tick took about 29 s. If a full experiment keeps this many sheep,
it costs more than the budget table in `2026-12-23-sheep-decay-gguf.md` assumes: about 330 sheep
at 83 ms are 7.6 hours per 1,000 ticks.

## How it was run

`python -m tools.microsims.simulate --name sheep-decay-200 --run data/micro-sims/models/sheep-decay
--ticks 200`; output in `data/micro-sims/simulations/sheep-decay-200/` (not in git), with the numbers above
in `summary-tick134.json`. The table ends in the middle of a row, because NetLogo writes it in blocks;
one or two more ticks were run but not written. The script's pause was corrected after this trial (log).

## Open

- More seeds, and how long a run has to be. At tick 134 neither the model's efficiency nor the wolf
  population had settled.
- Requests in parallel, to make the runs affordable (plan Task 8).
