# Image + text feasibility spike (plan Task 1)

Date: 2026-12-15. Plan: `docs/superpowers/plans/2026-12-15-micro-sims-decision-models.md`.
Machine: M5 Max, 36 GB. All numbers below were measured in this session.

## Result

The image + text route works end to end on toy data, and every pass criterion of Task 1 is met.

| Question | Answer |
|---|---|
| Does `mlx-vlm` LoRA-train Qwen3.5-0.8B-Base on pictures? | Yes. Loss 1.80 to 0.01 in 60 steps; 0.95 accuracy on held-out pictures |
| Is there a projector for the `-Base` model? | Yes, llama.cpp b11960's converter writes one (207 MB) |
| Do MLX and llama.cpp agree with pictures? | Yes, for the base model and for the fine-tuned one |
| Can headless NetLogo render the view? | Yes, and the extension API has `Workspace.exportView()` |
| Does a training run fit in 36 GB? | Yes at batch 4 (10.9 GB) |

Two findings change the plan's assumptions:

- **A pick with a picture takes about 64 ms**, against the 40 ms the plan assumed. Four parallel
  server slots bring it to 44 ms. The micro-simulations themselves cost 0.3 to 0.9 ms per decision
  (Task 2 timing runs), so the model is 50 to 200 times slower per decision than the rollouts it
  replaces.
- **The stock trainer always applies the model's chat template.** The prompt the extension sends
  must reproduce that template exactly.

## Setup

- Conda env `decision-train`: Python 3.12, mlx 0.32.5, mlx-vlm 0.8.4, transformers 5.27.1,
  pillow 13.0.0, datasets 5.2.0.
- Base model: `Qwen/Qwen3.5-0.8B-Base`, revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`
  (Hugging Face cache).
- llama.cpp b11960: the `llama-server` the extension installed, and the source tarball of the same
  tag for the converter (`spike/dl/llama-src/`, not in git), run in the env `gguf-convert`.
- Scripts: `spike/image/` (`make_toy.py`, `show_prompt.py`, `parity.py`, `fuse.py`,
  `time_picks.py`). Outputs: `data/micro-sims/spike/` (not in git).
- The NetLogo reference runs of Task 2 used 12 CPU threads during all of these measurements, so
  the timings are under CPU load.

## Toy task

`make_toy.py` writes 200 training and 60 validation pictures of 352 × 352 pixels (11 patches of 32
pixels). A white arrow in the centre faces up. One green patch lies 2 to 4 patches away at −30°,
0° or +30° from straight ahead, with ±8° of jitter. The answer is `left`, `straight` or `right`.
The text is the plan's draft prompt with a random energy value.

## Step 2: the prompt the trainer builds

`mlx_vlm.train` reads rows with `messages` and `images` and renders them with the model's chat
template. The Base model ships one. For a row with a user turn (picture, then text) and the
assistant turn `Answer: left`, the training text is:

```
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>You are a sheep. Energy: 32.
The picture shows what you see within 5 patches. You are in the centre, facing up.
Green is grass, brown is bare ground.
Which way do you go?<|im_end|>
<|im_start|>assistant
<think>

</think>

Answer: left<|im_end|>
```

- No BOS token is added.
- The template inserts an empty `<think>` block in the assistant turn, in training and in the
  prefix alike.
- With `--train-on-completions` the loss covers only the tokens after that block: `Answer`, `:`,
  ` left`, `<|im_end|>` and the newline. The label token after `Answer:` is the single token the
  extension reads (` left` 2047, ` straight` 7435, ` right` 1245).
- One picture is 121 image tokens. A whole example is 185 to 189 tokens.

## Step 3: training

Command (stock trainer, no custom code):

```sh
python -m mlx_vlm.train --model <base folder> --data <toy folder> \
  --train-split train --validation-split valid --train-on-completions \
  --batch-size 8 --iters 60 --lora-rank 8 --lora-alpha 16 --learning-rate 1e-4 --seed 0 \
  --adapter-file <out>/weights.safetensors
```

- **Adapters:** 186 linear modules, all in the language model, 5.41M trainable parameters of 853M
  (the vision tower is frozen unless `--train-vision` is given). Rank 8, scale 2.0. This is the
  module set of the retired SheepBrain run.
- **Loss (batch 8, 60 steps):** 0.56 at step 10, 0.070 at 20, 0.025 at 30, 0.010 at 60.
  Validation loss 0.023 at step 30 and 0.046 at step 60; validation token accuracy 0.989.
- **Speed and memory:**

  | Batch | Seconds per step | Peak MLX memory |
  |---|---|---|
  | 4 | 0.72 | 10.9 GB |
  | 8 | 4.0 to 7.4 | 19.5 GB |
  | 16 | not measured; stopped after several minutes without finishing 10 steps | — |

  At batch 8 the machine was swapping (7.3 of 8 GB swap in use; the NetLogo runs held about 7.5 GB
  at the time). Batch 4 is the setting to use; larger effective batches can come from gradient
  accumulation. At batch 4, 20,000 examples for 2 epochs are 10,000 steps, about 2 hours.
- **A problem met:** the first run, started through `conda run`, printed nothing and had not
  finished after 12 minutes; it was stopped. The same command through the env's `python` ran
  normally. The cause was not looked into. Use the env's interpreter directly, with
  `--progress-file`.

## Step 4: projector and server

- `convert_hf_to_gguf.py <base folder> --mmproj --outtype bf16` wrote
  `~/.netlogo-decision/models/mmproj-Qwen3.5-0.8B-Base-BF16.gguf` (207 MB).
- `llama-server -m <Base-BF16.gguf> --mmproj <file>` with the extension's other arguments
  (`-np 1 -c 4096 --no-webui`) started and answered `/completion` requests whose `prompt` is
  `{"prompt_string": ..., "multimodal_data": [<base64 PNG>]}`.
- The picture's place in the text is marked with the server's media marker, read from `/props`
  (`media_marker`; it differs per server start).

## Steps 5 and 6: parity of MLX against llama-server

`parity.py` computes, for 60 validation examples, the probabilities of the three label tokens after
`Answer:` on both sides, renormalized over the labels. The llama-server request is the one
`LlamaClient.labelProbabilities` sends, with the prompt as an object.

| Model | Marker written as | Tokens (MLX / server) | Same choice | Mean abs. difference | Max |
|---|---|---|---|---|---|
| Base | marker only | 185–186 / 185–186 | 60 of 60 | 0.0060 | 0.027 |
| Base | `<|vision_start|>` marker `<|vision_end|>` | 185–186 / 187–188 | 60 of 60 | 0.0117 | 0.031 |
| Fine-tuned (toy) | marker only | 185–186 / 185–186 | 60 of 60 | 0.0015 | 0.096 |

- The server adds the vision start and end tokens itself. The prompt must carry the marker alone;
  writing the tags as well gives two extra tokens.
- The gates used for the published models (same choice in at least 95%, mean difference at most
  0.01) are met with the marker alone.
- The untuned base model gives the same answer for every picture (accuracy 1/3). The fine-tuned
  toy model is right on 57 of 60 on both sides.
- Fine-tuned path: `fuse.py` merges the adapters into the base weights
  (`W + 2.0 · (lora_a · lora_b)ᵀ`, 186 modules, computed in float32, stored as bf16) in the base
  model's Hugging Face layout; `convert_hf_to_gguf.py --outtype bf16` then writes a 1.6 GB GGUF.
  The base model's projector is used unchanged.
- Limits: 60 examples of one toy task; the largest single difference (0.096) is above the mean
  gate, in one example. The gate on real data is Task 7.

## Step 7: time per pick

`time_picks.py`, 200 requests with the fine-tuned toy GGUF, `cache_prompt` false:

| Server slots | Picks per second | Effective ms per pick | Median latency |
|---|---|---|---|
| 1 | 15.6 | 64 | 63 ms |
| 4 | 22.9 | 44 | 173 ms |
| 8 | 23.8 | 42 | 335 ms |

Smaller pictures change little with one slot: 256 pixels (64 image tokens) 58 ms, 160 pixels
(25 image tokens) 55 ms. A text-only pick took about 20 ms in the MVP smoke report, with a shorter
prompt.

These numbers were taken while 12 CPU threads ran NetLogo; they should be repeated on an idle
machine before the budget of Task 8 is fixed.

## Step 8: the view in headless NetLogo

- `org.nlogo.api.Workspace` has `exportView(): BufferedImage`, and `HeadlessWorkspace` implements
  it (read with `javap` from `netlogo-7.1.0-alpha1.jar`). No throwaway extension was built; the
  primitive `export-view` was timed instead.
- `export-view` in a headless BehaviorSpace run wrote a correct 1632 × 1632 picture of the library
  model (51 patches at 32 pixels): patches, sheep and wolves. 200 renders with PNG files took
  13.0 s more than 200 plain ticks, about 65 ms each. One render per tick serves all animals.
- `set-patch-size` must come before `setup`. After `setup` it ended the run at step 0.
- As expected, the library's sheep and wolf shapes do not show heading, and at sizes 1.5 and 2 they
  cover the patches under them. The snapshot style of gate G1 has to deal with both.

## What this means for the plan

1. **Gate G0: the image route can go ahead.**
2. **Prompt format.** The model sees ChatML with an empty think block. The extension joins context,
   properties and state with newlines and ends with `Answer:`, so the same text can be produced
   today by putting the opening of the user turn in the context and the closing plus the assistant
   opening in the state text. Task 3 should instead give the extension a proper way to wrap the
   prompt, so that model code does not carry template text.
   *Later the same day:* the author chose the plain layout instead. A copy of the base model folder
   with a custom template (picture, text, a newline, the answer, `<|endoftext|>`) makes
   `mlx_vlm.train` produce exactly the extension's prompt; 120 steps at batch 4 on the toy task
   gave validation loss 0.0005 and token accuracy 1.0. No template feature is needed in the
   extension.
3. **Training settings.** Batch 4 (with accumulation if a larger batch is wanted), run with the
   env's interpreter. One model is about 2 hours for 20,000 examples and 2 epochs.
4. **Evaluation budget.** At 44 to 64 ms per pick, one 1,000-tick run with about 275 model-driven
   sheep is 3.4 to 4.9 hours. The draft scale of Task 8 (10 such runs for the sheep, plus sweeps)
   is 2 to 3 days of machine time for the sheep alone. Parallel slots help by a factor of 1.5, not
   4.
5. **Speed claim.** In this world the model cannot be presented as faster than the
   micro-simulations; per decision it is far slower. The author's decision (2026-12-15): the speed
   argument is against larger language models, and the plan gains an offline comparison with a
   larger local model (Task 9b).

## Addendum: a larger model on the same toy pictures

`time_mlx_model.py` asks a model without training, in MLX, on 30 validation pictures. The prompt is
the toy text plus "Answer with one word: left, straight or right." Measured under the same CPU
load as above.

| Model | Prompt tokens | One-pass readout | Written answer | Peak memory | Accuracy (readout / written) |
|---|---|---|---|---|---|
| `mlx-community/gemma-4-12B-it-qat-4bit` | 333 | 360 ms | 446 ms (2 tokens) | 11.7 GB | 0.50 / 0.67 |
| Merged 0.8B toy model | 197 | 35 ms | 84 ms (4 tokens) | 2.1 GB | 0.93 / 0.93 |

- The 0.8B model was trained on this toy task and Gemma was not, so the accuracy column is not a
  like-for-like quality comparison; it shows only that the toy task is not trivial for an
  untrained larger model.
- Gemma's picture is 280 tokens against 121 for Qwen3.5 at this size.
- Gemma's thinking mode was off (the template's empty thought channel). With reasoning text the
  time per decision grows with the number of tokens written; not measured here.
- The 0.8B model takes 35 ms in MLX and 64 ms through `llama-server` for the same pick. The paper
  should compare models on one runtime.
