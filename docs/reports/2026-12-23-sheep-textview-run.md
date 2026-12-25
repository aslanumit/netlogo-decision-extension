# Sheep model with the text view: first run (2026-12-23)

Run `data/micro-sims/models/sheep-textview/`: Qwen3.5-0.8B-Base with fresh LoRA adapters, picture +
rules text + text view, the relabelled sheep sets with best-action labels, 5,000 steps (2 passes,
batch size 2, constant learning rate 1e-4). Settings and file hashes are in its `run.json`. It took
1 h 48 min, about 17 minutes of it lost to a memory problem (below). Peak MLX memory: 24.3 GB.

**Result: the model learned to step on grass, but only a little about wolves.** It names a best
action as often as the better of the two simple rules, and loses more reward than both.

All numbers are on the 2,000 validation states. The test set was not used.

| | Agreement (not three-way ties) | Agreement, a death possible | Regret | Picks left / straight / right |
|---|---|---|---|---|
| Finished model (step 5,000) | 55.2% | 50.7% | 18.56 | 38 / 33 / 28% |
| Grass, then far from wolves | 54.4% | 56.0% | 14.36 | 40 / 21 / 39% |
| Far from wolves, then grass | 52.4% | 60.4% | 10.47 | 42 / 15 / 43% |
| Landing grounds alone (fitted table) | 47.2% | - | 22.95 | - |
| Always left | 40.0% | 43.8% | 27.04 | 100 / 0 / 0% |
| Random | 34.4% | 35.5% | 26.60 | 33 / 33 / 33% |

One standard error of the agreement is about 1.2 points.

## Over the run

"Corrected" removes the model's overall preference for a label: one offset per label and one scale,
fitted on half of the validation episodes and scored on the other half, both ways round.

| Step | Agreement | Corrected | Regret | Corrected | Label loss, corrected | Picks left / straight / right, as is |
|---|---|---|---|---|---|---|
| 1,000 | 45.6% | 47.8% | 22.81 | 22.53 | 1.038 | 74 / 20 / 6% |
| 1,500 | 48.1% | 48.2% | 24.19 | 24.28 | 1.031 | 76 / 2 / 22% |
| 2,500 | 49.5% | 49.5% | 22.22 | 21.83 | 1.021 | 65 / 2 / 33% |
| 3,000 | 38.6% | 50.6% | 26.09 | 22.75 | 1.021 | 0 / 2 / 97% |
| 4,000 | 46.6% | 51.9% | 20.70 | 18.55 | 0.996 | 38 / 52 / 10% |
| 5,000 | 55.2% | 57.4% | 18.56 | 17.51 | 0.952 | 38 / 33 / 28% |

- **It was still improving when it stopped.** The corrected agreement and loss are best at the end,
  and so are the trainer's validation loss (0.978) and training loss (0.995 over the last 500 steps).
- **The preference between labels swings** from checkpoint to checkpoint. The raw result of a single
  checkpoint therefore depends partly on when it was taken. Likely cause, not tested: a constant
  learning rate with 2 examples per step.

## What it learned

| States | Number | Share of a random choice's regret | Finished model | Better simple rule |
|---|---|---|---|---|
| No death possible, some moves end on grass | 278 | 1% | lands on grass in 99.6% | 100% (grass first) |
| Death shares of the moves differ by 5 points or more | 795 | 93% | takes the least deadly move in 49.7%, regret 43.6 | 70.1%, regret 23.1 (wolves first) |

In the second group, always going left takes the least deadly move in 48.7% of the states, though at a
higher regret (62.7). Almost all of the remaining regret is there. The wolves' positions and
directions are in the text, so the information is available; using it takes some arithmetic (where a
wolf can be after its step, against where each move ends).

## The memory problem

Measuring a checkpoint while training made the machine swap up to 23.5 GB, and training
made about 30 steps in 17 minutes. MLX keeps freed memory for reuse, in both processes.
`evaluate_mlx.py` now caps that at 0.5 GB: the same probabilities on 60 states, 142 ms per state instead of
498, a peak of 3.3 GB, and no further swapping. The stall changed the run's speed only.

## Possible next runs (the author's decision)

1. **Longer, with a falling learning rate** (recommended): 4 passes, cosine decay from 1e-4. The run
   was still improving, and the decay is the usual remedy for swings like these. About 3 hours. The
   trainer has the option (`--lr-schedule cosine_decay`); `train.py` has to pass it on.
2. **Make the danger easier to read** in the text view, for example the distance from each move's end to
   the nearest wolf after its step. A change to the prompt. It hands the model part of the
   answer, so it says less about what the model can work out itself.
3. **More weight on dangerous states** in the training set, which is what the regret is about.

The check scripts are in `data/micro-sims/diagnostics/2026-12-23-sheep-textview/`.
