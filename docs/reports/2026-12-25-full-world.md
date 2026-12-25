# The trained sheep in the full world (2026-12-25)

`sheep-contest` through the extension in the full 51 x 51 world of the paper, next to random sheep and micro-sims sheep
with 5 to 200 rollouts of length 3. Random wolves, the same 4 seeds (400001 to 400004) for all, 500 ticks, start with 50
sheep and 50 wolves. Run in the night to 2026-12-25; the author had asked to continue with the next logical step.

**Result: the trained sheep find food like sheep with 10 rollouts, and their world looks like one between 20 and 50
rollouts.** This confirms the 35 x 35 world.

![Food, sheep and wolves by the number of rollouts, with the level of the trained sheep](figures/full-contest.png)

Means over the 4 seeds (standard deviation between seeds); populations over ticks 250 to 500:

| Sheep | Food efficiency | Sheep | Wolves | Other sheep on its patch | Eats when it goes to grass |
|---|---|---|---|---|---|
| Random | 0.95 (0.01) | 127 (6) | 88.3 (1.0) | | |
| 5 rollouts | 1.83 (0.03) | 164 (4) | 120.9 (2.5) | | |
| 10 rollouts | 1.93 (0.02) | 191 (10) | 112.0 (4.5) | | about 100% |
| 20 rollouts | 2.11 (0.04) | 262 (11) | 78.6 (6.4) | 0.18 | 98% |
| 50 rollouts | 2.60 (0.05) | 394 (2) | 2.3 (1.5) | 0.28 | 93% |
| 200 rollouts | 2.72 (0.04) | 400 (1) | 0.0 (0.0) | 0.37 | 92% |
| **Trained (`sheep-contest`)** | **1.95 (0.08)** | **356 (11)** | **19.1 (5.7)** | **0.63** | **81%** |

- **Food:** the trained sheep go to grass in reach in 97% of the cases, as often as with 50 rollouts, but another sheep
  eats it first in about a fifth of them (`2026-12-24-food-gap.md`).
- **Wolves:** at equal numbers of sheep, wolves catch trained sheep about as often as those with 20 rollouts (5.2%
  against 4.9% of a wolf's steps with 260 to 320 sheep) and more often than those with 50 (3.2%).
- **The wolves decline with skilled sheep in the full world too.** With 20 rollouts they stay at about 79, with the
  trained sheep at about 19, with 50 rollouts at about 2. They did not die out with the trained sheep in 500 ticks.
- 20 rollouts give nearly the numbers of our reference runs over 2,000 ticks (efficiency 2.06, 258 sheep, 80 wolves), so
  500 ticks are long enough for them. Whether the trained sheep's wolves would still fall after tick 500 is not known.

**Time:** 648,719 decisions at 29.4 ms, 5.3 hours.

One trained model, 4 seeds. The figure is made by `python -m tools.microsims.full_world_figure`. Output:
`data/micro-sims/simulations/full-*` (not in git).

## Left for the author

1. **Confirm the final sheep model.** Recommended: `sheep-contest`. It has the best results on the validation states
   (agreement 71.0%, regret 10.63) and does as well as `sheep-patches-seed1` in the 35 x 35 world.
2. **The test set**, once, for the confirmed model.
3. **The comparison with Gemini** (sends the test states to Google and costs money) **and with the larger local model.**
