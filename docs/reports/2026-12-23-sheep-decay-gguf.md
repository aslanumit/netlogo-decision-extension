# The sheep model `sheep-decay` in the extension: conversion, parity and time (2026-12-23)

Plan Task 7, Steps 1 to 4. The model was merged, converted to GGUF and run by the extension's
own `llama-server` (b11960).

**Result: the converted model decides like the original, and it runs in the simulation. One decision
takes about 99 ms, which limits how large the simulation experiments can be.**

## Conversion

`export_gguf.py` merged the adapters of 186 layers into the base weights and converted them with
b11960's converter (`bf16`, no quantization):
`~/.netlogo-decision/models/Qwen3.5-0.8B-MicroSims-sheep-decay-BF16.gguf`, 1.56 GB, SHA-256
`f2587f614ba3912d02ff66292399714fc97d7db25fe668d0311b41dc41ed6ef7`. The projector is the base
model's (`mmproj-Qwen3.5-0.8B-Base-BF16.gguf`), because the vision tower is not trained.

## Parity on the 2,000 validation states

`evaluate_gguf.py` sends the extension's request to a server with the extension's flags. The test set
was not used.

| | Measured | Gate |
|---|---|---|
| Same choice | 98.55% (1,971 of 2,000) | at least 95% |
| Mean difference of a label's probability | 0.0057 | at most 0.01 |
| Largest difference | 0.039 | - |

In the 29 states with another choice, the original's two best labels were at most 0.05 apart.

| | Agreement | Agreement, a death possible | Regret |
|---|---|---|---|
| Original (MLX) | 68.5% | 65.4% | 11.23 |
| Converted (llama-server) | 68.6% | 65.5% | 11.17 |

## Time per decision

- The request alone: median 89 ms, 95th percentile 101 ms (validation states, one at a time).
- In NetLogo: 98.6 ms per decision, all included (text, picture, request, moving): 980 decisions in 12
  ticks, headless, sheep under the model, wolves random, vision 5, nothing else running.
- With random sheep the same model takes about 0.1 ms per sheep and tick. The library's rollouts took
  0.94 ms per decision with 20 rollouts of length 3 (log, 2026-12-15).

In those 12 ticks the sheep grew from 50 to 138, against 69 with random sheep and the same seed. That
is one short run: it shows that the model works in the simulation, not how well.

## Compute budget for Task 8

Hours for one run at 98.6 ms per decision. The number of decisions is taken from the reference runs
(20 seeds): with random sheep, and with sheep that use 20 rollouts of length 3.

| Ticks | As many sheep as random sheep | As many sheep as with rollouts |
|---|---|---|
| 200 | 0.7 | 1.4 |
| 500 | 1.8 | 3.5 |
| 1,000 | 3.6 | 7.0 |
| 2,000 | 7.2 | 14.1 |

The draft scale for the main arm (1,000 ticks, 10 runs) would take 36 to 70 hours on this machine.
Several requests at a time could shorten it: with the short prompts of the spike, four server slots
took 44 ms per decision instead of 64. The extension sends one at a time, so that needs a change.

## Open (gate G3, the author's decision)

- The scale of the simulation runs, and whether to add parallel requests first.
- The number of training seeds.
