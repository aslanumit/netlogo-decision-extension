# The trained sheep in the simulation: `sheep-patches-seed1` in a 35 x 35 world (2026-12-24)

Random, micro-sims and trained sheep on the same 4 seeds, 300 ticks each, with random wolves. World 35 x 35 (the
user's choice), start with 24 sheep and 24 wolves (the density of the full 51 x 51 world). Micro-sims: 20
rollouts of length 3. Trained: `sheep-patches-seed1` through the extension, 183,111 decisions, 47 ms each, 2.4
hours. Output: `data/micro-sims/simulations/patches-seed1-35/` (not in git).

(Follow-up: `2026-12-24-food-gap.md`. The wolves' decline is the same with 50 rollouts, and the food gap comes from
sheep that bunch up. The guess about hungry sheep below is unlikely.)

**Result: the trained sheep avoid wolves about as well as micro-sims sheep with 20 rollouts and find food about as
well as with 10.** There are more of them, and the wolves nearly disappear.

Means over the 4 seeds (standard deviation between seeds); populations over ticks 150 to 300:

| Sheep | Food efficiency | Sheep | Wolves | Catches per wolf step, against chance (1) |
|---|---|---|---|---|
| Random | 0.96 (0.02) | 65 (5) | 40.7 (2.0) | about 0.8 to 0.9 |
| Micro-sims, 3 rollouts (2) | 1.73 (0.03) | 73 (4) | 56.6 (2.2) | |
| Micro-sims, 5 rollouts (2) | 1.86 (0.02) | 74 (3) | 58.4 (1.2) | 0.73 |
| Micro-sims, 7 rollouts (2) | 1.92 (0.04) | 80 (1) | 56.8 (0.3) | |
| Micro-sims, 10 rollouts (2) | 1.98 (0.03) | 95 (6) | 51.6 (2.7) | 0.59 |
| Micro-sims, 20 rollouts | 2.21 (0.04) | 141 (3) | 26.7 (1.7) | 0.45 |
| **Trained** | **1.96 (0.06)** | **174 (7)** | **5.0 (3.9)** | **0.42** |

(1) An estimate: computed from the escape efficiency as if the sheep were spread at random over the patches.
Lower is better for the sheep. (2) Run afterwards on the same seeds, for scale.

## Food

- The trained sheep are below 20 rollouts in every seed, by 0.20 to 0.30.
- **Crowding does not explain it.** At the same share of grass they eat less than the sheep with 20 rollouts, at
  every level of grass (for example 2.00 against 2.24 with 10 to 15% of the patches green).

## Wolves

- **At equal numbers of sheep, wolves catch the trained sheep as often as those with 20 rollouts** (for example 5.3%
  against 5.0% of a wolf's steps with 130 to 160 sheep). So the larger flock does not show that the trained sheep
  are better at escaping than their 20-rollout counterparts.
- Why the wolves decline so much is not settled. The wolves' balance is delicate: going from 10 to 20 rollouts
  halves them. A likely reason is that a caught sheep feeds a wolf with 70% of its energy, and sheep that find less
  food carry less. The energy of the sheep was not recorded.
- **In seed 4 the wolves died out at tick 186**; in the other seeds 2 to 6 were left at the lowest point. The
  populations in this small world are therefore partly chance.
- The escape efficiency of the whole run (1.06 for both) cannot be compared between arms: it depends on how
  many sheep there are when the wolves act.

## What is open

- **Food in the simulation.** On the validation states the model lands on grass in 95% of the states where only
  that matters. Those states come from worlds driven by micro-sims sheep, with many wolves. The trained sheep live
  with few wolves, more sheep and less grass. Whether the model is worse on the states it reaches itself has not
  been measured.
- One trained model, 4 seeds, one small world.

Scripts: `data/micro-sims/diagnostics/2026-12-24-simulation/` (`compare_arms.py`, `escape.py`; not in git).

## Next steps (the author decides)

1. **Measure the model on the states it reaches itself**: save states from one simulation with trained sheep, score
   them with the offline teacher, and compare the agreement and regret with those on the validation states. If it is
   worse there, retrain with such states (the plan's second pass, the playing half of the author's "option B").
2. **The full 51 x 51 world**, where wolves are less likely to die out by chance: about twice the time per tick.
