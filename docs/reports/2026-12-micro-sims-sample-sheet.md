# Sample sheet for gate G1 (plan Task 4)

> **Note of 2026-12-16.** This report describes the sample sheet of gate G1. The prompt has since
> gained a text view of the surroundings, and the teacher uses 400 rollouts. The sample sheet file
> was not rebuilt; current examples are in `data/micro-sims/datasets/examples.html`. See "Current
> state" in the plan.

Date: 2026-12-15. Plan: `docs/superpowers/plans/2026-12-15-micro-sims-decision-models.md`.

The sheet itself is `data/micro-sims/sample-sheet.html` (2.4 MB, not in git): 50 examples per
species with the snapshot, the text, the teacher's values per action and the label, plus the
config and the reliability tables. This file records how it was made and what is to be decided.

## What was built

- **Model.** `demo/micro-sims/Wolf Sheep Predation - Decision.nlogox`: the library's Micro-Sims
  model with a brain chooser per species (`random`, `micro-sims`, `decision model`), an
  `animal-shapes` chooser, a temperature for model picks and a collection mode. Changes are marked
  `--- decision` in the code. The cognitive model and `actions.nls` are the library's files,
  unchanged; the teacher calls the cognitive model through LevelSpace with the first action
  forced.
- **Config.** `experiments/micro-sims/config.yaml` holds every setting that shapes the data.
- **Pipeline.** `tools/microsims/`: `collect.py` (BehaviorSpace file from the config, headless
  run), `reliability.py`, `sample_sheet.py`, with `pipeline.py` and `labels.py` behind them.
- **Collected for the sheet** (set `sample`, 4 episodes of 200 ticks per species, 1% of the
  animals per tick from tick 50, 200 rollouts per action): 1,199 sheep examples in 109 s and 414
  wolf examples in 27 s. These are the numbers of the second collection, with the library shapes
  (see "Snapshot style" below); the first one, with arrows, gave the same picture.

## Teacher reliability

Two disjoint sets of K rollouts per action each name a best action. "Clear" examples are those in
which, on all 200 rollouts, the best action is ahead of the second by more than 3 standard errors.

| K per action | Sheep, all | Sheep, clear (568 of 1,199) | Wolves, all | Wolves, clear (85 of 414) |
|---|---|---|---|---|
| 10 | 0.706 | 0.827 | 0.783 | 0.682 |
| 30 | 0.779 | 0.940 | 0.855 | 0.906 |
| 50 | 0.807 | 0.977 | 0.882 | 0.976 |
| 100 | 0.852 | 0.991 | 0.923 | 1.000 |

The plan's rule (the smallest K with at least 95% on clear examples) gives 50 for both species
(in the first collection: 30 for sheep, 50 for wolves). The config uses **50**. At 50 rollouts per action, labelling costs little: the
sample set used 200.

What the examples look like:

| | Sheep | Wolves |
|---|---|---|
| A death in at least one of the 600 rollouts | 60% | 7% |
| Exact tie for the best action | 9% | 46% |
| Best action left / straight / right (without ties) | 33% / 22% / 36% | 19% / 13% / 22% |
| Median gap between the best and the second action | 3.70 | 0.26 |

- Nearly half of the wolf examples are exact three-way ties: no sheep can be reached within three
  steps, so every action costs the same.
- Check on the teacher: on clear examples, the share of episode animals whose own choice equals
  the teacher's best action rises with their number of rollouts, from 0.37 (1 rollout, random) to
  0.76 (20 rollouts) for sheep and from 0.41 to 0.70 for wolves (85 clear wolf examples in all).

## Labels under the draft rule

Label drawn from softmax(Q / 1.0), Q from 50 rollouts per action:

| | Sheep | Wolves |
|---|---|---|
| Labels left / straight / right | 35% / 27% / 38% | 35% / 30% / 35% |
| Examples whose top target is at least 0.9 | 52% | 26% |
| Examples whose top target is below 0.5 | 17% | 56% |
| Mean entropy of the targets (the loss floor) | 0.41 nats | 0.77 nats |

## To decide at gate G1

1. **Snapshot style.** Decided on 2026-12-15: the library's sheep and wolf shapes as they are
   (sizes 1.5 and 2), not the arrows of the first draft. Known costs: the shapes do not rotate, so
   the picture does not show the other animals' headings, which the teacher's rollouts use; all
   shapes tilt together with the viewer's heading, because the crop turns the whole view; the
   animal itself is not marked (it is one more animal at the centre); the larger shapes overlap
   more. Black beyond the vision radius.
   **Orientation**, also decided on 2026-12-15: north-up. The snapshot is not turned; it looks
   like the model's view, and the animal's heading is given in the text in whole degrees
   (`decision:set-snapshot-orientation "north-up"`, new in the extension). The first two sheets
   were heading-up. Known cost: "left" and "right" are no longer fixed sides of the picture;
   the model has to combine the heading number with the picture. Whether a 0.8B model learns
   that as well as the heading-up layout has not been measured: the spike's toy task was
   heading-up. The pilot before gate G3 is the first check.
   **Highlight**, decided on 2026-12-15: a red arrow of size 1 on top of the animal in its own
   snapshot, pointing along its heading (`highlight-self` in the model, `snapshot.highlight` in
   the config). The animal keeps its own look underneath. The arrow is a turtle of a new breed
   `markers` that the animal hatches, and removes again, while it takes its snapshot; the breed
   is declared last, so the arrow is drawn above all animals. (A first version replaced the
   animal by the arrow.) There is one render per deciding animal instead of one per tick (about
   3 ms each in the spike's measurement under load). Hatching draws no random numbers: the
   episodes are the same as without the highlight, only the `who` numbers of animals born later
   differ.
2. **Text.** One template per species in the config (`prompt.sheep`, `prompt.wolf`). Besides the
   heading and its convention, it now states the rules: what a step is and costs, what eating
   gives, when the animal dies and when it gives birth. The numbers are filled in from the
   model's sliders (defaults: grass 5, regrowth 30, wolves gain 70% of the sheep's energy, birth
   above 70 at a cost of 7). The rules are those of the main model; the teacher's 3-step
   rollouts do not model births or regrowth. Length with Qwen3.5's tokenizer, including
   `Answer:`: 270 text tokens for sheep and 246 for wolves, against 77 for the short draft; the
   picture adds 121. The text also says what a patch is (a square of the world's grid, grass or
   bare ground; the animal is on the patch its centre is in) and that the picture is 11 patches
   wide and high. The effect on the time per pick has not been measured.
3. **Teacher.** 50 rollouts per action, length 3, vision 5, death penalty -1000, discount 0.8.
4. **Label rule.** Sampling from softmax(Q / tau) with tau = 1 energy unit. With a death penalty
   of -1000, any state with a risk of death is close to an argmax label; tau only shapes the
   states without that risk.
5. **Episodes.** Animals driven by 1, 3, 10 and 20 rollouts, the other species random, examples
   from tick 50 on.
6. **The intelligence knob.** A temperature on the model's probabilities (`pick-temperature` in
   the model).

## Limits and open items

- The model's new widgets were placed by coordinates and have not been seen in the GUI.
- `demo/` is packed into the extension zip. `demo/micro-sims/` now holds library files under
  CC BY-NC-SA 3.0 and a `decision/` folder with jars that the pipeline copies there; what the zip
  should contain has to be settled before the next `sbt packageZip`.
- Collection draws on the model's random numbers, so a run with collection is not the same
  trajectory as one without.
