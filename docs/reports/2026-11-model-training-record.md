# How each model was trained: a record of the experiments before the pre-print

Written 2026-11-26. This is a record of the decision models trained between 2026-10-26 and
2026-11-19 in two repositories that are being retired: `turtle-brain-llm` (commit `b8593a1`) and
`traffic-brain` (commit `f788611`). It is documentation only. The pre-print's models will be trained
from scratch with a new pipeline.

**How this record was made.** Every hyperparameter below was read from the runs' saved `config.json`
and `metrics.jsonl` files, the profile configs, the trainers' source, or the repositories' reports
and logs. Nothing was rerun. Results are quoted from the reports. Paths such as `runs/...` refer to
the retired repositories and are given as identifiers.

**Related files here.** The Sugarscape reports are copied in full:
`2026-10-sugarscape-run-4.md`, `2026-10-sugarscape-run-4-interim.md` and
`2026-10-sugarscape-run-5.md`. The published models' cards are in `hf/`.

## 1. Overview

| Model | Base model | Method | Labels | Hardware | Training time | Published |
|---|---|---|---|---|---|---|
| Sheep, run 1 (SheepBrain) | Qwen3.5-0.8B-Base | LoRA, MLX | 20,000 rollout labels, M = 8 | Mac (Metal) | 1.92 h | `umitaslan/Qwen3.5-0.8B-SheepBrain-GGUF` |
| Sheep, run 2 | Qwen3.5-0.8B-Base | LoRA, MLX | same states, M = 32 | Colab G4 | 54 min | no |
| Sheep, run 3 | Qwen3.5-4B-Base | LoRA, MLX | run 2's | Colab G4 | 1.71 h | no |
| Sugarscape, run 4 | Qwen3.5-0.8B-Base | LoRA, MLX | 10,000 rollout labels, M = 4 | Colab G4 | 29 min | no |
| Sugarscape, run 4 (4B) | Qwen3.5-4B-Base | LoRA, MLX | same | Colab G4 | 54 min | no |
| Sugarscape, run 5 rules | Qwen3.5-0.8B-Base | LoRA, MLX | run 4's, text rewritten | Colab G4 | 1.84 h | no |
| Sugarscape, run 5 sight | Qwen3.5-0.8B-Base | LoRA, MLX | run 4's, text rewritten | Colab G4 | 1.16 h | `umitaslan/Qwen3.5-0.8B-Sugarscape-GGUF` |
| Sheep, run 6 (SheepBrainLaya) | Laya (ModernBERT-large, 421M) | full fine-tune, PyTorch | run 1's, text rewritten | Colab A100 40 GB | 171 s | `umitaslan/SheepBrainLaya-GGUF` |
| Traffic, rounds 1–12 | SmolLM2-135M | full fine-tune, PyTorch | up to 2,200 hand picks | Colab T4 | 2–2.5 min per round | no (private repo) |

Two labeling methods were used:

- **Rollout labels** (sheep and Sugarscape): a Python port of the world scores each option of a
  sampled state with Monte Carlo rollouts, and the model is trained on a soft target.
- **Hand picks** (traffic): the author chose the action on a screen showing only what the car
  perceives, and the model is trained on the picked label.

Every configuration was trained once, with seed 0. No run measured how much a result changes when
the training is repeated with another seed.

## 2. The rollout-label method (runs 1–6)

### 2.1 Sampling states

- Episodes of the world's baseline rule are run on the labeling seeds, 1000 upwards. The baseline
  is `greedy` for the sheep and NetLogo's own movement rule for Sugarscape.
- At each snapshot tick, 5 alive agents are drawn at random, and the world is cloned.
  - Sheep: every 10th tick.
  - Sugarscape: ticks 0, 1, 2, 3, 4, 10, 20 and 30.
- Snapshots stop at `max_ticks − k`, so every rollout has its full horizon.
- The split is by episode: an episode whose seed is divisible by 10 is validation, the rest is
  training.

### 2.2 Scoring the options

For one agent in one snapshot, and for each available option:

1. Clone the snapshot and reseed its dynamics.
2. Force the agent's first action to that option. All other agents follow the baseline rule.
3. Run the baseline rule for all agents for the remaining `k − 1` ticks, or until the agent dies.
4. Record the return `G`.
   - Sheep: ticks survived within the horizon plus the energy at its end (0 if dead).
   - Sugarscape: the agent's sugar after `k` ticks (0 if dead).

This is repeated `M` times. Repetition `r` uses the same random seed for every option (common
random numbers). `Q̂` is the mean over the `M` returns, and its sample standard deviation is stored.

### 2.3 Targets and loss

- The target is `softmax(Q̂ / τ)` over the available options, with `τ = 1` in every run.
  Unavailable options get probability 0.
- The loss is the cross-entropy between the target and the model's softmax over the option scores,
  computed in float32.
- For the Qwen models the option scores are the next-token logits of the option tokens (`" A"`,
  `" B"`, ...) at the last token of the prompt. Unavailable options get a logit of −1e9 before the
  softmax, in training and at inference.
- `agreement` in the metrics is the share of validation states where the model's best option is
  the target's best, counted only over "clear" states: those whose top target probability beats
  the second by at least 0.05.

### 2.4 The Qwen LoRA trainer (runs 1–5)

| Setting | Value |
|---|---|
| Framework | MLX 0.32.4, mlx-lm 0.32.2; Metal on the Mac, `mlx[cuda]` on Colab |
| Base weights | bf16, frozen |
| LoRA | rank 8, alpha 16 (scale 2.0), dropout 0 |
| LoRA targets | 12 linear module types in every layer: `linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}`, `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj` |
| Trainable parameters | 5.41M for the 0.8B (24 layers) |
| Optimizer | AdamW, learning rate 1e-4 constant, weight decay 0, bias correction on |
| Batch, epochs | 32, 2 |
| Seed | 0. The batch of step `s` is a function of (seed, `s`) only: a fresh permutation per epoch |
| Tokenization | the prompt text as written, no special tokens, no chat template, right padding |
| Memory | gradient checkpointing (needed: Qwen3.5's fast kernel has no gradient, so training runs in train mode) |
| Metrics | train loss every 10 steps, validation every 100 steps and at the end |
| Checkpoints | every 200 steps and at the end, with optimizer state; the final step was used in every run |

Option token ids: `" A"` 357, `" B"` 417, `" C"` 351, `" D"` 414, `" E"` 458. The 0.8B and 4B
tokenizers are identical.

### 2.5 Evaluation

- Whole episodes on seeds 0–19, the same seeds for every brain, so differences are paired by seed.
- Intervals are 95% t-intervals over the 20 seeds. They cover variation between evaluation seeds
  only.
- Every brain acts by argmax. Exact ties are broken with the world's random stream.

### 2.6 Colab round trip

A script on the Mac bundled the code at `HEAD`, opened one Colab session with the `colab` CLI,
installed pinned packages, checked that the VM would feed the trainer the same tokens and the same
first 20 batches as the Mac (a hash comparison), ran the job in the background, polled it,
downloaded the outputs and stopped the session. Labeling always ran on the Mac.

## 3. Sheep models

### 3.1 The world and the prompt

- 25 × 25 torus, 30 sheep, no reproduction, 500 ticks. Initial energy 8, 1 energy per tick, 4 per
  grass eaten. Grass regrows after 100 ticks (calibrated once so that greedy and random land in a
  target range).
- Each tick a sheep turns left 45°, goes straight or turns right 45°, then moves forward 1.
- A sheep perceives grass within distance 3, in three sectors (left, ahead, right), as the distance
  to the nearest grass and a count, plus its own energy.
- The measure is the mean lifespan of the 30 sheep.
- The `greedy` baseline heads for the sector with the nearest grass.

The prompt (run 1's first validation state):

```
Sheep state.
energy: 8
left: nearest grass 1, grass count 3
ahead: nearest grass 1, grass count 4
right: nearest grass 2, grass count 2
Choose: A=turn left, B=go straight, C=turn right.
Answer:
```

### 3.2 Run 1: SheepBrain (published)

- **Question:** does a LoRA-tuned Qwen3.5-0.8B-Base beat the greedy forager on survival?
- **Base model:** `Qwen/Qwen3.5-0.8B-Base` at revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.
- **Labels:** `runs/20261027-174428-full-label`.
  - 20,000 states from 84 episodes (seeds 1000–1083): 17,840 training, 2,160 validation.
  - Horizon `k = 30`, `M = 8` repetitions, `τ = 1`.
  - Labeling took 140 s on 18 workers.
  - The targets are sharp: the median top probability is 0.993, and 94% of states are clear.
  - The targets' best options split 0.36 / 0.32 / 0.32 over A / B / C.
- **Training:** `runs/20261027-180707-full-train`, on the Mac (M5 Max, Metal).
  - 1,116 steps at 6.20 s per step, 1.92 h, peak memory 16.8 GB.
  - Validation loss 1.0964 at step 100 and 1.0846 at the end. For scale: uniform is 1.0986, and
    the targets' entropy (the floor) is 0.2035.
  - Agreement at the end: 0.403 on 2,028 clear states.
- **Evaluation** (Mac):

  | Brain | Mean lifespan (95% CI) |
  |---|---|
  | greedy | 236.9 [224.7, 249.1] |
  | fine-tuned | 226.7 [216.8, 236.7] |
  | lookup table of the labels | 216.2 [207.1, 225.3] |
  | random | 166.0 [156.5, 175.5] |
  | untrained 0.8B | 23.5 [22.9, 24.1] |

  Fine-tuned − greedy: −10.2 [−28.3, 7.9]. The untrained model answers A in every state, so its
  sheep turn in place and starve.
- **Tried and dropped:** 4-bit weights gave no gain in step time or memory.

### 3.3 Run 2: more rollouts per label

- **Change from run 1:** labels with `M = 32`, on the same 20,000 states
  (`runs/20261027-224614-full-label`, 645 s). Nothing else changed in the recipe.
- **Training:** `runs/20261027-200432-full-train`, on a Colab G4 (RTX PRO 6000 Blackwell, 96 GB).
  - 1,116 steps at 2.93 s per step, 3,265 s of training, peak memory 20.9 GB, 7.83 compute units.
  - Validation loss 1.0841, agreement 0.393 on 2,073 clear states.
- **Evaluation** (Mac): fine-tuned 216.7 [206.1, 227.3]; fine-tuned − greedy −20.2 [−38.9, −1.5].
  The lookup table improved to 231.1 with the less noisy labels; the LLM did not.
- **Caveat in the log:** one training run per configuration, and the training platform also
  changed from Metal to CUDA, so the −10.0 against run 1 may be retraining variation.
- **Follow-up check:** two records with the same observation share the best action no more often
  than chance. The log concludes that in this world the observation does not determine the best
  action, so greedy is near the ceiling for any policy that sees only the observation.

### 3.4 Run 3: the 4B model

- **Change from run 2:** the base model, `Qwen/Qwen3.5-4B-Base` at revision
  `1001bb4d826a52d1f399e183466143f4da7b741b`. Labels and recipe are run 2's.
- **Training:** `runs/20261028-125853-full-train`, Colab G4.
  - 1,116 steps at 5.53 s per step, 6,166 s, peak memory 51.2 GB.
  - Validation loss 1.0798, agreement 0.414.
- **Evaluation** (Colab G4):
  - 4B fine-tuned 225.35 [217.84, 232.85]; 4B untrained 202.78 [195.21, 210.35].
  - Fine-tuned − untrained: +22.6 [12.0, 33.2].
  - 4B − 0.8B, both fine-tuned: +9.0 [−3.5, 21.4].
  - 4B fine-tuned − greedy: −11.6 [−26.7, 3.6].
  - The same 0.8B checkpoint evaluated on Colab and on the Mac: −0.3 [−11.2, 10.6].
- **Cost:** 31.5 compute units. The first 4B evaluation died with a CUDA out-of-memory error whose
  root cause was not found.

### 3.5 Run 6: SheepBrainLaya (published)

- **Question:** does Laya, fine-tuned on run 1's data, forage as well as run 1's model?
- **Base model:** `convaiinnovations/laya` at revision
  `e333cb7c823cd1787276228260f56d02fbf5180b`, the root English checkpoint. Laya is a ModernBERT-large
  encoder with a decision head that scores one `[MASK]` marker per option. It has 421M parameters
  and is not a causal language model.
- **Prompt:** Laya takes a question, the options and a state as separate inputs.
  - Question: `Which way should the sheep turn to find grass?`
  - Options: `turn left`, `go straight`, `turn right`
  - State: run 1's text without its `Choose:` and `Answer:` lines.
- **Labels:** run 1's states and targets with the text rewritten
  (`runs/20261117-233018-full-label`).
- **Training:** `runs/20261119-075129-full-train`, PyTorch 2.14.1 (CUDA 13.0), transformers 5.23.0,
  on a Colab A100 40 GB.

  | Setting | Value |
  |---|---|
  | What is trained | all 421M parameters |
  | Loss | the same soft cross-entropy, over the option scores |
  | Optimizer | AdamW, weight decay 0.01 |
  | Learning rates | encoder 2.5e-5, head 1e-4, cosine decay to 1e-6 over all steps |
  | Gradient clipping | norm 1.0 |
  | Precision | fp32 weights, bf16 autocast |
  | Batch, epochs, seed | 32, 2 (1,116 steps), 0, with run 1's batch order |
  | Checkpoints | the final step only |

  - 0.15 s per step, 171 s of training, peak memory 8.8 GB.
  - Validation loss 1.0784, agreement 0.413 on 2,028 clear states.
  - The saved config sets Laya's calibration temperatures to 1.0.
- **Evaluation** (A100; run 1's numbers are from the Mac):
  - SheepBrainLaya 227.33 [218.12, 236.54]; untrained Laya 27.90 [26.99, 28.81].
  - SheepBrainLaya − SheepBrain: +0.62 [−12.33, 13.57].
  - SheepBrainLaya − greedy: −9.58 [−24.17, 5.01].
  - The two fine-tuned models pick the same option in 69.6% of the validation states. SheepBrain
    leans left (0.544), SheepBrainLaya leans right (0.463).
- **Cost:** 8.29 compute units, of which 4.87 went to failed sessions.
- **A repeat with the same seed** gave byte-identical metrics. It shows that the CUDA training is
  deterministic; it does not measure retraining variation.

## 4. Sugarscape models

The copied run 4 and run 5 reports hold the full results. This section records the training.

### 4.1 The world and the decision

- NetLogo's Sugarscape 1 Immediate Growback, ported to Python and checked against headless
  NetLogo. 50 × 50 wrapping map, 400 agents, 50 ticks.
- Every agent chooses from the same snapshot of the world, then the agents move one at a time in
  random order. An agent whose target was taken stays.
- Five options. A–D are the best unoccupied square the agent sees to the north, east, south and
  west (the nearest if several tie). E is stay. A direction with no free square is unavailable.
- The measure is sugar per start agent at tick 50, with dead agents counted as 0.

### 4.2 Labels (all Sugarscape runs)

- `runs/20261028-230609-full-label`: 10,000 states, 9,000 training and 1,000 validation.
- Horizon `k = 20`, `M = 4`, `τ = 1`. The return is the agent's sugar after 20 ticks.
- `M = 4` was chosen because the labels are reliable here: in the preparation spike, on states
  where the options do not all tie, two halves of the repetitions agreed on the best option 98–99%
  of the time.
- 196 of the 1,000 validation states are clear by the trainer's 0.05 margin.
- For run 5 the same states and targets were kept and only the text was rewritten. For the sight
  prompt, each state was rebuilt by replaying its episode, and all 10,000 rebuilt views matched.

### 4.3 The three prompts

Compact (run 4), 77 tokens on average:

```
Sugarscape agent. sugar 24, metabolism 4, vision 6.
A=north: sugar 2, distance 1
B=east: sugar 2, distance 1
C=south: sugar 4, distance 6
D=west: sugar 2, distance 1
E=stay: sugar 2
Answer:
```

Rules (run 5), 269 tokens: a fixed paragraph describing the world's rules and the moves, followed
by the compact text.

Sight (run 5, the published model), 130 tokens on average: the compact text with one line per
direction listing every square the agent sees, nearest first, as its sugar or `taken`:

```
Sugarscape agent. sugar 24, metabolism 4, vision 6.
north squares: 2, 2, 2, 2, 2, taken
east squares: 2, 2, 2, 2, 2, 2
south squares: 3, 3, 3, 3, 3, 4
west squares: 2, 2, 2, 2, 2, 2
A=north: sugar 2, distance 1
B=east: sugar 2, distance 1
C=south: sugar 4, distance 6
D=west: sugar 2, distance 1
E=stay: sugar 2
Answer:
```

### 4.4 Training runs

All use the recipe of section 2.4 with five option tokens and option masking: 2 epochs, 564 steps,
on a Colab G4. For scale, uniform over the available options gives a validation loss of 1.5732,
and the targets' entropy is 1.2415.

| Run | Base | Prompt | s/step | Peak memory | Final val loss | Agreement (196 clear) |
|---|---|---|---|---|---|---|
| `20261028-203001-full-train` | 0.8B | compact | 3.11 | 24.8 GB | 1.5064 | 0.454 |
| `20261029-073644-full-train` | 4B | compact | 5.71 | 55.4 GB | 1.5088 | 0.439 |
| `20261030-144755-full-train` | 0.8B | rules | 11.73 | 66.3 GB | 1.5045 | 0.449 |
| `20261030-171023-full-train` | 0.8B | sight | 7.40 | 43.3 GB | 1.4884 | 0.495 |

In all four runs the lowest validation loss came at step 500, and the final step was used anyway.

### 4.5 Results in brief

- **Run 4** (LLM evaluations on the Colab G4):
  - 0.8B fine-tuned 60.20 [59.17, 61.23]; 4B fine-tuned 59.79 [58.75, 60.83].
  - NetLogo's rule 40.20; random 33.12; 0.8B untrained 39.52; 4B untrained 25.32.
  - 0.8B fine-tuned − NetLogo's rule: +20.00 [19.31, 20.69].
  - 4B − 0.8B, both fine-tuned: −0.41 [−0.68, −0.13].
  - Cost: 87.64 compute units, against 52–60 projected. The overrun was in the 4B evaluations.
- **Run 5** (all evaluations on the Mac):
  - Untrained, both longer prompts hurt: rules −12.50, sight −21.57 against compact.
  - Fine-tuned: rules +0.10 [−0.10, 0.30]; sight +1.73 [1.40, 2.06], which is 2.9%.
  - The report notes that whether the +1.73 survives a retraining was not tested.

## 5. Traffic model (SmolLM2-135M, hand picks)

### 5.1 Setup

- **Task:** drive the red car in NetLogo's Traffic Basic. The other cars follow the model's
  built-in rule.
- **Rule of the project:** every decision and every label uses only what that one car perceives.
- **Base model:** `HuggingFaceTB/SmolLM2-135M` at revision
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. No other size was tried.
- **Perception:** the car's own speed and the speed limit, and, if a car is within 5 patches
  ahead, that car's gap, its speed and the closing speed.
- **Actions:** `faster`, `keep`, `slower`. With a leading space each is one token (ids 5331, 1446
  and 14020).
- **Prompt:** built only in the NetLogo model and read back from the extension, so training and
  inference text cannot differ. No BOS token, in training or at inference. Example:

  ```
  speed 0.979, limit 1.000
  ahead: car at gap 1.25, speed 0.774, closing 0.205
  Choose: faster, keep or slower.
  Answer:
  ```

- **Decision points:** the brain is asked only at tick 0, when what is in sight changes, when the
  gap band changes, when the speed of the car ahead changes by 0.3 or more, on reaching a speed
  bound, when the headway `gap − speed` first drops below 0.5, or 20 ticks after the last decision.
  Between decision points the car repeats its action.

### 5.2 Collecting the labels

- The author picked the action on a web page that showed only the car's perceived window.
- 2,200 picks from 124 episodes, made on 2026-11-04 to 2026-11-07. An earlier 421 picks were
  archived and not used, because the first page did not show speeds clearly.
- The page and the protocol changed during the run:

  | Picks | Cars | Who drives | Page changes |
  |---|---|---|---|
  | 1–202 | 20 | the author | animated window, undo |
  | 203–402 | 30 | the author | |
  | 403–1000 | 30 | the brain (the author's pick is only the label) | settled screens are answered automatically; close screens always shown from pick 601 |
  | 1001–1400 | 30 | the brain | a patch ruler on the screen; majority settling |
  | 1401–2200 | 30 | the brain | finer gap groups, spot-checks (1 settled screen in 20), blind screens (1 in 5 without the brain's probabilities) |

- **Re-label review:** 376 of the first 1,000 picks (those near a car, made before the ruler) were
  answered again. 144 labels changed, 135 of them toward `faster`.
- **Labels as trained:** faster 1,139, keep 586, slower 475.

### 5.3 Training recipe

| Setting | Value |
|---|---|
| Framework | PyTorch 2.14.1 (CUDA 13.0), transformers 5.21.0 |
| What is trained | all weights, in float32, restarted from the base model every round |
| Loss | cross-entropy over the three label tokens' logits at the last prompt token, against the picked label (hard target) |
| Optimizer | AdamW, learning rate 2e-5 constant, weight decay 0 |
| Batch, epochs, seed | 16, 4, 0 |
| Validation | every 5th episode held out, so the validation set changes from round to round |
| Hardware | Colab T4 |

A round trained on all picks so far, converted the checkpoint to GGUF, ran the parity check and
evaluated the brain in NetLogo. At 1,800–2,200 picks a round took 11–12 minutes, of which training
was 126–152 s.

### 5.4 Rounds

Evaluation: the brain against the built-in car on seeds 1–20, 20 cars, 400 ticks. A crash is a gap
of 0.25 or less. The built-in car scores 0 crashes at mean speed 0.293 on these seeds.

| Round | Picks | Train / val | Val accuracy (base model) | Crashes / mean speed |
|---|---|---|---|---|
| 0 | 0 | – | – | 20 / 0.574 |
| 1 | 100 | 88 / 12 | 0.750 (0.750) | 20 / 0.577 |
| 2 | 200 | 172 / 28 | 0.857 (0.714) | 20 / 0.567 |
| 3 | 400 | 323 / 77 | 0.857 (0.597) | 2 / 0.239 |
| 4 | 600 | 485 / 115 | 0.826 (0.557) | 0 / 0.221 |
| 5 | 800 | 638 / 162 | 0.790 (0.586) | 0 / 0.234 |
| 6 | 1,000 | 801 / 199 | 0.809 (0.583) | 0 / 0.240 |
| 7 | 1,200 | 951 / 249 | 0.831 (0.570) | 0 / 0.233 |
| 8 | 1,400 | 1,107 / 293 | 0.850 (0.560) | 0 / 0.236 |
| 9 | 1,400, relabeled | 1,107 / 293 | 0.846 (0.587) | 0 / 0.236 |
| 10 | 1,800 | 1,423 / 377 | 0.844 (0.554) | 1 / 0.282 |
| 11, final | 2,200 | 1,751 / 449 | 0.811 (0.506) | 0 / 0.247 |
| 12, rejected | 2,200 + 2,011 simulated | 3,762 / 449 | 0.826 (0.506) | 2 / 0.280 |

Mean speeds of rounds with crashes are inflated by the crash episodes.

### 5.5 The final model and the larger test

- **Round 11** is the final model, by the author's decision. Its training loss was 0.275 and its
  validation loss 0.429.
- On seeds 21–120 it crashed 6 times against the built-in car's 0, at mean speed 0.254 on its 94
  crash-free seeds against 0.284. Five of the six crashes came in the first 16 ticks, at a high
  starting speed.
- It does not beat the built-in car.
- An every-car setting (all cars on the same weights) was added to the demo model and run on 6
  seeds only.

### 5.6 Simulated examples (round 12, rejected)

Round 11 drove 98 episodes at 30 cars. The 7 episodes that crashed were dropped, and the other 91
gave 2,011 rows with the model's own choice as the label. Round 12 trained on the 2,200 picks plus
these rows. On 120 seeds it crashed 18 times against round 11's 6 (paired exact test, p = 0.002),
so it was rejected.

## 6. From checkpoint to GGUF

Every model was served through llama.cpp release b11960 and checked against the framework it was
trained in before use.

| Model | Steps | Output | Parity check |
|---|---|---|---|
| SheepBrain (run 1) | merge the LoRA adapters into the base weights (`W + 2.0 · (A·B)ᵀ`, 186 modules), then `convert_hf_to_gguf.py --outtype bf16` | 1.6 GB | 500 validation states against MLX: same choice in 98%, in all 371 clear states; mean \|Δp\| 0.005 |
| Sugarscape sight (run 5) | the same | 1.55 GB | all 1,000 validation states, 114 with masked options: same choice in 96.6%, in all 571 clear states; mean \|Δp\| 0.004 |
| SheepBrainLaya (run 6) | convert the checkpoint folder directly, `--outtype bf16` | 844 MB | all 2,160 validation states against PyTorch fp32: same choice in 99.8%, in all 1,163 clear states; mean \|Δp\| 0.0003 |
| Traffic rounds | convert the saved checkpoint directly, `--outtype f32` | 540 MB | every round, on up to 200 validation prompts; round 11: 200 of 200, mean \|Δp\| 0.0001 |

Gates used: for the turtle-brain-llm models, same choice in at least 95% of states and 99% of
clear states, and mean |Δp| at most 0.01. For traffic, 98% of clear states and mean |Δp| at most
0.02. A state is clear when the reference's top probability beats the second by 0.05.

Three findings from the traffic conversions:

- **f16 erased the fine-tune.** One training step at learning rate 2e-5 moves weights by about the
  size of f16's rounding error. An f16 GGUF failed parity with mean |Δp| 0.27; f32 of the same
  checkpoint passed at 0.0002.
- **Metal on the Mac failed parity for a trained round** (same choice in 66.7% of 12 prompts, mean
  |Δp| 0.27) while the base model passed. Inference was moved to the CPU. The cause was not found.
- **BOS matters.** With a BOS token on one side only, mean |Δp| was 0.021 instead of 0.0003.

## 7. Limits that apply to every result above

- **One training run per configuration.** Run 1 against run 2 moved the 0.8B sheep model by −10.0
  lifespan, which is the size of several reported differences.
- **Intervals cover evaluation seeds only.**
- **Small test worlds:** one 25 × 25 sheep world, one Sugarscape map at 50 ticks, one traffic
  setting at 20 cars.
- **Platforms were mixed within some comparisons** (Metal against CUDA). The same checkpoint gave
  per-seed differences across platforms, with a mean near 0.
- **Not tested:** hard against soft targets, the temperature `τ`, a learning-rate schedule for the
  LoRA runs, model sizes other than 135M for traffic, and labels from states visited by the trained
  model for the rollout method.
- **Some reported numbers came from scratch scripts** that were never committed, so they cannot be
  regenerated from the repositories.
