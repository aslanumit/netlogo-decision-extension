# SheepBrainLaya in the Wolf Sheep demo: prompt check and comparison (2026-11-19)

Plan: `docs/superpowers/plans/2026-11-19-sheepbrainlaya-gguf.md` (Task 4). Demo:
`demo/Wolf Sheep SheepBrainLaya.nlogox`, a copy of `demo/Wolf Sheep SheepBrain.nlogox` whose sheep move
by SheepBrainLaya (turtle-brain-llm run 6) through the `decision` extension's native decision path.

## Summary

- **The prompt matches.** On 10 ticks (seed 1000, 79 sheep states), the demo's state texts equal
  turtle-brain-llm's `encode_laya_state`, and the question and option words equal `LAYA_QUESTION` and
  `LAYA_OPTIONS`: 0 mismatches. 10 state lines had a sector with no grass and rendered
  `nearest grass none, grass count 0`, as the sim's encoder does.
- **Sheep forage in Wolf Sheep as SheepBrain does.** Over 100 ticks and seeds 1000-1002, sheep at the
  end average 37.3 (SheepBrain 36.3) and the mean over the run 28.3 (SheepBrain 28.0). Three runs
  per model; there is no test, and this world differs from the sim's, so this is a smoke result.
- **The GGUF** (844,026,208 bytes, SHA-256 `2d63f918...02d4b`, the same as on the mini-pc) was copied to
  the Mac once.

## Environment

- Apple M5 Max, 36 GB, macOS. NetLogo 7.1.0-alpha1, headless, one thread. The `decision` extension is the
  one installed in the NetLogo app (`decision.jar` from 2026-11-17 19:46, built from the sources of
  the last Java commit, 19:46:21).
- llama.cpp b11960 `llama-server` (macOS arm64, started by the extension).
- Model: `SheepBrainLaya-BF16.gguf`, converted on the mini-pc (log entry for Tasks 1-2) and checked
  against PyTorch there (Task 3: argmax agreement 0.998, 1.0 on clear states).

## What the demo sends

| Part | Where | Text |
|---|---|---|
| Question | `setup`: `decision:context sheep-question` | `Which way should the sheep turn to find grass?` |
| State | each sheep, `decision:describe-state sheep-state` | `Sheep state.` / `energy: E` / `left: nearest grass N, grass count C` / `ahead: ...` / `right: ...` |
| Options | `decision:pick sheep-options` | `turn left`, `go straight`, `turn right` |

`turn left` is `lt 45`, `turn right` is `rt 45`, then `fd 1`. There is no `Choose:` line.

## Prompt check

`tools/check_sheepbrainlaya_prompts.py` runs the demo headless with the local GGUF and records, at every
tick, the demo's `sheep-question`, `sheep-options` and each sheep's `sheep-observation` and
`sheep-state`. It renders each observation with `encode_laya_state` and compares. The world is not
rebuilt in Python.

```
{"ticks": 11, "states": 79, "none_lines": 10, "mismatches": 0}
```

(11 table rows: ticks 0 to 10.) Wall time 4 s.

## `sheepbrainlaya` (100 ticks, seeds 1000-1002)

Experiment `sheepbrainlaya` from `docs/reports/2026-11-sheepbrainlaya-experiments.xml`: the settings of
`sheepbrain-vs-laya` with the local GGUF only. Only the sheep use the model; the wolves walk randomly.

| Run | Seed | Last tick | Sheep at end | Wolves at end | Mean sheep over ticks | Mean sheep energy at end |
|---|---|---|---|---|---|---|
| 1 | 1000 | 100 | 42 | 0 | 27.4 | 17.2 |
| 2 | 1001 | 100 | 40 | 0 | 31.1 | 9.4 |
| 3 | 1002 | 100 | 30 | 6 | 26.5 | 14.3 |
| mean | | | 37.3 | | 28.3 | 13.6 |

For comparison, from `2026-11-laya-smoke.md` (same seeds, same demo code except the prompt):

| Model | Sheep at end (runs 1/2/3) | Mean over runs | Mean sheep over ticks |
|---|---|---|---|
| SheepBrain (Qwen3.5-0.8B, LoRA) | 40 / 41 / 28 | 36.3 | 28.0 |
| SheepBrainLaya | 42 / 40 / 30 | 37.3 | 28.3 |
| Laya, untrained (the published Laya given SheepBrain's A/B/C prompt, not this prompt) | 4 / 5 / 0 | 3.0 | 4.1 |

The three runs took 122 s, including server start.

**Reading:** SheepBrainLaya keeps about as many sheep alive as SheepBrain, and about 12 times as many
as the untrained Laya (the published Laya given SheepBrain's A/B/C prompt, not this prompt). There is no gate: Wolf Sheep's world (17x17, wolves, regrowing grass) is not the
sim's, and three seeds cannot separate 37.3 from 36.3. Run 6's own comparison, on 20 seeds in the
sim, is in turtle-brain-llm's `docs/reports/run-6.md` (+0.62 lifespan, 95% CI [-12.33, 13.57]).

## Notes

- `model-file` is a chooser, and a BehaviorSpace constant for a chooser must be one of its choices
  (NetLogo 7.1.0-alpha1, `ChooserConstraint`); otherwise the run fails with no table rows. The
  `~/...` path worked only because it is the chooser's second entry. The experiment file therefore
  uses the chooser's only entry (`umitaslan/SheepBrainLaya-GGUF:BF16`; the recorded runs below used the local file, then a chooser entry),
  and the prompt-check tool runs a temporary copy of the demo with its `--gguf` value added to the
  chooser, so any path string works.
- BehaviorSpace tables print a list's strings without quotes; the tool parses the sheep cell with a
  regular expression, which the state text's lack of brackets allows.
- The Hugging Face repository `umitaslan/SheepBrainLaya-GGUF` was uploaded on 2026-11-19. The recorded
  runs used the local file (then a chooser entry); a rerun now downloads from Hugging Face.

## Commands used

From the extension repo; `NL="/Applications/NetLogo 7.1.0-alpha1/netlogo-headless.sh"`.

```sh
scp mini-pc.opossum-hamlet.ts.net:.netlogo-decision/models/SheepBrainLaya-BF16.gguf ~/.netlogo-decision/models/
shasum -a 256 ~/.netlogo-decision/models/SheepBrainLaya-BF16.gguf
conda run -n sheepbrain python tools/check_sheepbrainlaya_prompts.py --netlogo "$NL" \
  --model "demo/Wolf Sheep SheepBrainLaya.nlogox" \
  --gguf ~/.netlogo-decision/models/SheepBrainLaya-BF16.gguf --ticks 10 --seed 1000
"$NL" --model "$PWD/demo/Wolf Sheep SheepBrainLaya.nlogox" \
  --setup-file "$PWD/docs/reports/2026-11-sheepbrainlaya-experiments.xml" \
  --experiment sheepbrainlaya --threads 1 --table sheepbrainlaya.csv
```
