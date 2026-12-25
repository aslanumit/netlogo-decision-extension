# Sugarscape Decision demo: checks and acceptance run (2026-11-17)

**Demo:** `demo/Sugarscape Decision.nlogox`, with `demo/sugar-map.txt` (a byte copy of the Models
Library file, identical to turtle-brain-llm's `src/sheepbrain/sugarscape/data/sugar-map.txt`).

**Model:** `~/.netlogo-decision/models/Qwen3.5-0.8B-Sugarscape-BF16.gguf`. This is the local copy of
`umitaslan/Qwen3.5-0.8B-Sugarscape-GGUF:BF16`: the turtle-brain-llm run 5 sight model
(`runs/20261030-171023-full-train`, `step_000564`). It passed the parity gate against MLX: argmax
agreement 0.966, and 1.0 on 571 clear states.

**Setup:** NetLogo 7.1.0-alpha1 headless on the M5 Max, with the extension installed in
`/Applications/NetLogo 7.1.0-alpha1/extensions/decision/`.

## Prompt check

`tools/check_sugarscape_prompts.py` runs the demo with the `netlogo` brain, seed 7 and 400 agents.
At the chosen ticks it captures every turtle's `state-text` and `available-labels`, at decision
time: after growback, before anyone moves. It then rebuilds the same world with turtle-brain-llm's
`world_from_state` and compares with `encode_sight` (without `\nAnswer:`) and
`options().available`.

| Tick | Turtles | Mismatches | Turtles whose sight wraps |
|---|---|---|---|
| 0 | 400 | 0 | 93 |
| 1 | 400 | 0 | 81 |
| 5 | 376 | 0 | 64 |
| 20 | 277 | 0 | 48 |

**Negative control:** a copy of the demo with the tie rule changed from `>` to `>=`, so the farthest
square wins a tie instead of the nearest. At tick 5 the check reports mismatches, for example
`turtle 0: ... got 'distance 2', want 'distance 1'`.

```sh
conda run -n sheepbrain python tools/check_sugarscape_prompts.py \
  --netlogo "/Applications/NetLogo 7.1.0-alpha1/netlogo-headless.sh" \
  --model "demo/Sugarscape Decision.nlogox" --ticks 0 1 5 20 --seed 7
```

## Fixtures (`2026-11-sugarscape-demo-experiments.xml`)

- **`blocked`** (brain `llm`, the local GGUF):
  - Setup: a vision-1 turtle at (25, 25), with turtles on its four neighbours.
  - After setup its `available-labels` is `[E]`.
  - After one `go`: `last-labels` `[E]`, `choice` `E`, still at (25, 25). No request is sent for it.
- **`taken`** (brain `netlogo`, seeds 1–10):
  - Setup: two turtles get the same zero-sugar target by hand, then `apply-moves` runs. Turtle 0
    (sugar 3, metabolism 3) dies if it eats there.
  - Outcomes:
    - 5 runs with turtle 0 alive at home and turtle 1 on the target (turtle 1 moved first);
    - 5 runs with turtle 0 dead and turtle 1 still at home (turtle 0 moved first, died, and the
      patch stayed taken).
  - No run had turtle 0 dead and turtle 1 on the target.

## Acceptance: model against NetLogo's rule

`compare-local`: 400 agents, 50 ticks, `random-seed 42`, the same snapshot timing for both brains.

| Brain | Survivors at tick 50 | Sugar per start agent |
|---|---|---|
| `llm` (the Sugarscape model) | 303 | 64.95 |
| `netlogo` (the original rule over the five options) | 255 | 44.20 |

- **Reference:** the turtle-brain-llm run 5 report gives means over 20 seeds of 61.94 sugar and
  301.9 survivors for the model, against 40.20 and 247.7 for NetLogo's rule. This seed is a few
  points above both means, and the gap between the brains (+20.7) is close to the reported +21.7.
- **Time:** 378 s for both runs together, including the llama-server start. Almost all of it is
  the `llm` run, about 7.4 s per tick, with the population falling from 400 to 303.

```sh
"/Applications/NetLogo 7.1.0-alpha1/netlogo-headless.sh" --model "$PWD/demo/Sugarscape Decision.nlogox" \
  --setup-file docs/reports/2026-11-sugarscape-demo-experiments.xml --experiment compare-local \
  --threads 1 --table compare-local.csv
```

The same commands with `--experiment blocked` and `--experiment taken` run the fixtures.
