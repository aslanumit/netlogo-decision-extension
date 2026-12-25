# Snapshot input: end-to-end check (plan Task 3)

Date: 2026-12-15. Spec: `docs/superpowers/specs/2026-12-15-snapshot-input-design.md`.

## Result

The built extension sends a turtle's snapshot to the real `llama-server` (b11960), and the
probabilities it gets back agree with MLX on the same pictures: the same choice in 60 of 60 cases,
mean absolute difference 0.0059. The GUI path was not tested.

## What was run

1. **Tests.** `sbt test`: 174 tests in 18 suites passed; no fake server was left running. New:
   `SnapshotTest` (8, the crop on a synthetic picture), `SnapshotViewTest` (7, real renders in a
   headless workspace), 12 language tests in `tests.txt`, 3 tests each in `LlamaClientTest` and
   `ModelArgsTest`. `google-java-format` reports no changes.
2. **A toy model on the plain layout.** `mlx_vlm.train` on the toy data of the spike, 120 steps at
   batch 4, with a copy of the base model folder whose template writes picture, text, a newline
   and the answer. Merged with `spike/image/fuse.py`, converted with b11960's
   `convert_hf_to_gguf.py --outtype bf16`.
3. **Headless run.** `spike/image/toy-view.nlogox` with `spike/image/toy-view.xml` (seed 7, 60
   ticks), the packaged `decision.jar` in a `decision/` folder next to the model:
   `set-projector`, `select-model` with the `.gguf` file, then per tick `capture-view`, `look 5`,
   `export-look`, `describe-state`, `probabilities` and `pick`. Each tick draws a white arrow with
   a random heading on brown ground and one green patch 2 to 4 patches away, 30 degrees left of,
   straight ahead of, or 30 degrees right of the heading.
4. **Comparison.** `spike/image/check_extension.py` rebuilds each prompt from the extension's own
   `decision:prompt` text, runs MLX (base folder plus adapters) on the exported PNG, and compares
   the three label probabilities.

## Numbers

| Measure | Value |
|---|---|
| Cases | 60 |
| Same choice, extension and MLX | 60 of 60 |
| Mean absolute difference of the probabilities | 0.0059 |
| Largest difference | 0.186 (one case) |
| Correct answers, extension | 40 of 60 |
| Correct answers, MLX | 40 of 60 |

- The 60 exported pictures were looked at for two cases (left and straight): the arrow faces up,
  the green patch is where the case puts it, the disc mask is in place.
- The 20 wrong answers are the toy model's, the same on both sides: 18 of 21 "straight" cases were
  called "left", and 2 of 17 "right" cases. That model was trained on pictures drawn by
  `make_toy.py` (no mask, patches not rotated, another arrow), not on NetLogo renders. It says
  nothing about the model the plan will train; the dataset of Task 5 is made with `export-look`,
  so training and run-time pictures will come from the same code.
- The largest difference (0.186) is above the mean gate of 0.01, in one case; the choice was the
  same. The gate on real data is Task 7.

## Not checked

- **GUI.** With the GUI the render runs on the event thread (`invokeAndWait`), as NetLogo's own
  view export does. Open items: that the on-screen view is not disturbed, that a model running
  with view updates does not deadlock, and that the pictures equal the headless ones.
- **Time per pick through the extension.** The run above took 10.9 s in all, including the
  server start. A proper timing belongs to Task 7 Step 3 on an idle machine.
- A Hugging Face reference with a projector in the repository (`-hf`); only the file path with
  `set-projector` was run.
