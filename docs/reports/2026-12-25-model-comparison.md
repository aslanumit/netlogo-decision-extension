# The trained sheep model next to larger untrained models (2026-12-25)

All models on the same 2,000 test states, each measured once, with the text prompt of our sheep model (plan Tasks 9 and 9b).
The prompts of the untrained models were fixed on 100 validation states (`2026-12-25-gemma-pilot.md`,
`2026-12-25-gemini-pilot.md`).

**Result: the small model trained for this task is far better at it than two much larger general models without
training, and about 9 to 13 times faster. The larger models step on grass and heed the wolves little or not at all.**

| Test set, 2,000 states | Agreement (1) | Regret | Least deadly move (2) | Lands on grass (3) | Time per decision |
|---|---|---|---|---|---|
| **`sheep-contest`, 0.8B, trained** | **70.0%** (67.6 to 72.3) | **11.2** (9.1 to 13.5) | **68.1%** (65.4 to 70.7) | 95.7% (93.2 to 97.7) | 30 ms (4) |
| `gemini-decision-2` | 51.6% (49.9 to 53.2) | 20.4 (17.2 to 23.7) | 45.9% (43.1 to 48.8) | 98.6% (97.6 to 99.6) | 277 ms (5) |
| Gemma 4 12B, 4-bit | 40.9% (38.9 to 42.8) | 24.3 (20.8 to 27.9) | 34.9% (32.3 to 37.6) | 99.7% (98.9 to 100) | 397 ms (6) |
| The 0.8B base model, untrained | 40.6% (38.3 to 42.8) | 25.6 (22.1 to 29.3) | 47.0% (43.4 to 50.8) | 48.6% (42.7 to 54.2) | |
| Rule: grass, then far from wolves | 55.8% | 13.2 | 61.2% | 100% | |
| Rule: far from wolves, then grass | 52.7% | 10.5 | 69.4% | 64.6% | |
| Random | 34.1% | 26.0 | 35.4% | 49.7% | |

95% intervals from resampling the 16 test episodes. (1) With one of the teacher's best moves, without three-way ties. (2) In
the 785 states where the moves' death shares differ by 5 points or more. (3) In the 288 states without a possible death where
only some moves end on grass. (4) Through `llama-server` on the M5 Max, as in NetLogo. (5) Median of single requests over the
network, in the pilot. (6) With MLX on the same Mac.

Paired differences to `sheep-contest`:

| | Agreement, points | Regret |
|---|---|---|
| `gemini-decision-2` | -18.4 (-20.1 to -16.5) | +9.2 (7.2 to 11.7) |
| Gemma 4 12B | -29.0 (-31.7 to -26.4) | +13.1 (10.4 to 16.2) |
| 0.8B base model | -29.4 (-32.4 to -26.4) | +14.4 (11.9 to 17.2) |

- **What the training added:** the untrained 0.8B model answers "left" in every state. Everything the trained one knows about
  this task comes from the training.
- **The larger models understand the food and not the danger.** Gemma takes the least deadly move as often as chance, Gemini
  somewhat more often. A simple rule that puts grass first is better than both.
- **Gemini is better than Gemma** in agreement (51.6% against 40.9%) and regret. On the pilot's 100 states the two could not
  be told apart.
- **Agreement alone misleads:** Gemma and the untrained 0.8B model have the same agreement, but one knows what grass is for and
  the other knows nothing.
- **Thinking** was tried in the pilot with Gemma only: about 90 s per decision, and in 18 of 20 states no answer within 3,000
  tokens. `gemini-decision-2` has no thinking mode.

**What this does and does not show.** It compares a small model trained for one task with general models that got no
training and only one wording of the prompt. It does not show which model is better in general, nor what the larger ones
would do with training, examples in the prompt or another wording.

## Cost and data

- Gemini: 568 input tokens per state; 11.4 cents for the test set at the list price, 0.6 cents for the pilot.
- About 80 of the test states and the 100 validation states of the pilot were sent while Google counted the key as Free
  Tier, whose requests it may use to improve its products. The other 1,924 test answers came over the paid tier. The prompts
  hold simulated sheep only, and no labels were sent.
- Everything else ran on this Mac.

Stored answers: `data/micro-sims/evaluation/*-sheep-test.jsonl` (not in git). Scripts: `evaluate_mlx.py`,
`evaluate_larger.py`, `evaluate_gemini.py` in `tools/microsims/`.
