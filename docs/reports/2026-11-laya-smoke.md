# Laya through the extension: end-to-end smoke and comparison (2026-11-17)

Spec: `docs/superpowers/specs/2026-11-17-laya-decision-models-design.md`. Plan:
`docs/superpowers/plans/2026-11-17-laya-decision-models.md` (task 6). Phase 1: Laya as published, with
no fine-tuning.

## Summary

- **The new path works end to end.** `decision:select-model "ggml-org/Laya-GGUF:BF16"` runs the
  unchanged wolf-sheep code on Laya, headless, through llama.cpp b11960's `/v1/systemone`.
- **Speed:** Laya takes 16.5 ms per pick with a warm server. The untuned Qwen3.5-0.8B base takes
  27.3 ms.
- **Behaviour:** as published, Laya barely uses the state. Sheep picked "right" 99% of the time. The
  untuned Qwen picked "up" 100% of the time. Population outcomes were similar.
- **Against the fine-tuned brain:** in the SheepBrain demo's format, Laya does much worse. Sheep at
  tick 100 average 3.0, against 36.3 for the brain. That format gives Laya the default question and
  bare letter options, so it is a weak setup for Laya.

## Environment

- Apple M5 Max, 36 GB, macOS (Darwin 27.2.0). NetLogo 7.1.0-alpha1, headless, one thread.
- llama.cpp b11960 (`llama-server` 0.8.0-dev, commit 8642541b2), macOS arm64 Metal build, downloaded
  by the extension.
- Models:
  - `ggml-org/Laya-GGUF:BF16`: repo sha `8d62fa9af5c4d00435ee8ceddff7a2d822c8bce5`, 804 MB,
    converted from `convaiinnovations/laya`. GGUF metadata: `modern-bert.decision.type = laya`,
    `max_head_tokens = 192`.
  - `ggml-org/Qwen3.5-0.8B-Base-GGUF:BF16`: repo sha `12458f0e52ed1ac94c072952ff8d7dd4f3388fa7`.
    `llama-server -hf` downloaded this revision during these runs. An older revision,
    `4d656529a7f11288ba2e9c0f98b7d464c7deb850`, had been cached since 2026-11-01.
  - `~/.netlogo-decision/models/Qwen3.5-0.8B-SheepBrain-run1-BF16.gguf`: the fine-tuned sheep brain
    (README, "Using a fine-tuned turtle-brain-llm model").
- The extension was built from the branch (`sbt package`) and put in a `decision/` folder next to the
  demo copies, so NetLogo loaded it instead of the copy installed in the NetLogo app. The Laya runs
  succeeding confirms this, because the old build cannot run Laya.

## Wolf Sheep Decision demo

The demo's defaults: a 17x17 world, 6 sheep, 2 wolves, `sheep-wolves-grass`. Both breeds use the
model.

### Smoke runs (3 ticks)

| Model | Exit | Sheep picks up/right/down/left | Wolf picks |
|---|---|---|---|
| Qwen base (`smoke`) | 0 | [21 0 0 0] | [6 0 0 0] |
| Laya (`smoke-laya`) | 0 | [0 17 0 1] | [4 2 0 0] |

### Time per pick

Experiment `timing`: one sheep, one warm-up pick, then 100 picks of the same state.

| Model | ms per pick |
|---|---|
| Qwen base | 27.3 |
| Laya | 16.5 |

For Laya each pick is one `/v1/systemone` request. The token counts for the length check are cached
after the first pick.

### `laya-vs-qwen` (100 ticks, seeds 1000–1002 for each model)

| Run | Model | Sheep at end | Wolves at end | Mean sheep over ticks | Mean sheep energy at end | Sheep picks up/right/down/left | Wolf picks |
|---|---|---|---|---|---|---|---|
| 1 | Qwen base | 20 | 0 | 10.8 | 33.4 | [1075 0 0 0] | [18 0 0 0] |
| 2 | Qwen base | 28 | 0 | 16.1 | 19.7 | [1594 0 0 0] | [33 0 0 0] |
| 3 | Qwen base | 14 | 0 | 13.4 | 28.9 | [1341 0 0 0] | [62 0 0 0] |
| 4 | Laya | 22 | 0 | 18.6 | 27.4 | [6 1837 6 4] | [17 0 1 0] |
| 5 | Laya | 16 | 0 | 11.1 | 22.5 | [1 1084 14 5] | [28 3 0 2] |
| 6 | Laya | 21 | 0 | 13.0 | 23.4 | [1 1291 3 2] | [56 0 0 4] |

Means over the three seeds:

| Model | Sheep at end | Mean sheep | Energy at end | Sheep picks up/right/down/left | Wolf picks up/right/down/left |
|---|---|---|---|---|---|
| Qwen base | 20.7 | 13.4 | 27.3 | 100% / 0% / 0% / 0% (n = 4010) | 100% / 0% / 0% / 0% (n = 113) |
| Laya | 19.7 | 14.2 | 24.4 | 0% / 99% / 1% / 0% (n = 4254) | 91% / 3% / 1% / 5% (n = 111) |

The six runs took 265 s, including server starts.

**Reading:** neither model uses the state much. Each settles on one heading per breed: Qwen always
"up"; Laya "right" for sheep and mostly "up" for wolves. The wolves die out in every run, so the
outcomes mostly reflect grass regrowth and sheep reproduction, not choices. A hand request to the real
server, with a state that had grass up and down and a wolf to the right, also gave "right" (0.70).
Laya, given bare labels without descriptions under this context, does not link the options to the
state lines.

## Wolf Sheep SheepBrain demo

The experiment `sheepbrain-vs-laya` comes from `docs/reports/2026-11-laya-sheepbrain-experiments.xml`
via `--setup-file`, so the demo stays unchanged. It runs 100 ticks with seeds 1000–1002 for each
model. Only the sheep use the model; the wolves walk randomly. The demo has no pick counters, so
there are no choice shares.

| Run | Model | Last tick | Sheep at end | Wolves at end | Mean sheep over ticks | Mean sheep energy at end |
|---|---|---|---|---|---|---|
| 1 | fine-tuned sheep brain | 100 | 40 | 0 | 28.7 | 13.5 |
| 2 | fine-tuned sheep brain | 100 | 41 | 0 | 30.2 | 12.0 |
| 3 | fine-tuned sheep brain | 100 | 28 | 15 | 25.1 | 10.4 |
| 4 | Laya | 100 | 4 | 0 | 4.8 | 6.8 |
| 5 | Laya | 100 | 5 | 0 | 4.6 | 8.9 |
| 6 | Laya | 37 (all died) | 0 | 0 | 2.9 | 0.0 |

The six runs took 304 s.

**Reading:** with the same seeds, the fine-tuned brain keeps about 12 times as many sheep alive as
Laya at tick 100 (36.3 vs 3.0), and about 7 times as many on average over the run (28.0 vs 4.1). This is not a fair test of Laya. It gets no context, so it gets the default question "Pick the
best option.". Its options are `A`, `B` and `C`, explained only by the `Choose: A=turn left, ...`
line in the state. That is the brain's training format, not Laya's.

## Laya's limits on b11960 (task 5, `spike/laya-budget.sh`)

- **Question:** the server cuts the question at about 185 tokens (with two one-token options). The
  extension's check rejects from 167 tokens.
- **Options:** each option is cut above 48 tokens. The extension rejects from 47.
- **Whole prompt:** it must fit in 512 tokens (the server's batch size). A 600-token state gives
  HTTP 500 "input (614 tokens) is too large to process", which is passed through as a `decision: `
  error. An empty state is answered.

## GUI check for you (not done by me)

1. Install the branch's zip (`sbt packageZip`; README "Install") or put `decision.jar` and
   `minimal-json-0.9.5.jar` in a `decision/` folder next to the demo.
2. Open `demo/Wolf Sheep Decision.nlogox`, set MODEL-NAME to `ggml-org/Laya-GGUF:BF16`, and press
   setup, then go for a few ticks. Expected: the animals move.
3. In the Command Center, `[decision:prompt] of one-of sheep` should show the current context on the
   first line, then that sheep's state lines, with no `Answer:` line.

## Next steps (not in this phase)

- **Option descriptions**, so Laya sees what each label means (for example `"up": "move north, one
  patch"`). The spec lists these as a non-goal for phase 1. A small extension change, e.g. labels as
  `"label: description"` pairs, could be tested next.
- **Phase 2:** fine-tune Laya on the turtle-brain-llm sheep labels (Colab).

## Commands used

Run from a folder with copies of both demos and `decision/{decision.jar,minimal-json-0.9.5.jar}`:

```sh
NL="/Applications/NetLogo 7.1.0-alpha1/netlogo-headless.sh"
"$NL" --model "$PWD/Wolf Sheep Decision.nlogox" --experiment smoke --threads 1 --table smoke-qwen.csv
"$NL" --model "$PWD/Wolf Sheep Decision.nlogox" --setup-file docs/reports/2026-11-laya-wolf-sheep-decision-experiments.xml --experiment smoke-laya --threads 1 --table smoke-laya.csv
"$NL" --model "$PWD/Wolf Sheep Decision.nlogox" --setup-file docs/reports/2026-11-laya-wolf-sheep-decision-experiments.xml --experiment timing --threads 1 --table timing.csv
"$NL" --model "$PWD/Wolf Sheep Decision.nlogox" --experiment laya-vs-qwen --threads 1 --table laya-vs-qwen.csv
"$NL" --model "$PWD/Wolf Sheep SheepBrain.nlogox" --setup-file docs/reports/2026-11-laya-sheepbrain-experiments.xml --experiment sheepbrain-vs-laya --threads 1 --table sheepbrain-vs-laya.csv
```

(Use absolute paths for `--setup-file`.)
