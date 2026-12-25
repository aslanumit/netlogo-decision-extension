# Relabelled sheep sets for review (2026-12-22)

> **Note (2026-12-22):** accepted by the author and in force since the same day. "Current" below means
> the sets from before; they are now in `data/micro-sims/previous/2026-12-22-before-relabel/`.
> Later that day the sheep's label rule was changed to the best action, so the label numbers below
> no longer describe the sets in force.

A proposal, not in force. The same 9,000 sheep states as the current sets, with two changes from
`2026-12-22-training-data-review.md`:

1. **Teacher values from 100,000 rollouts per action** instead of 400, from the offline teacher
   (`tools/microsims/teacher.py`).
2. **The text view lists the grass within 3.75 patches** instead of 3. The sheep's third step can
   end on a patch whose centre is up to 3.71 away.

Everything else is as before: the same states and pictures, one label per state drawn from
softmax(Q / 1.0), at most 6 other animals per kind, one decimal. No model was trained, and
`data/micro-sims/datasets/` is unchanged (SHA-256 of the three sheep files compared).

To look at: `data/micro-sims/datasets-relabel/review.html` (48 training examples with picture, new
text, new and old Q, new and old label), and `report.md` in the same folder (the usual gate G2
table). The settings are in `experiments/micro-sims/proposal-relabel.yaml`.

## What changes

| | Train, current | Train, relabelled | Validation, current | Validation, relabelled |
|---|---|---|---|---|
| States | 5,000 | the same | 2,000 | the same |
| Label is a best action (1) | 81.2% | 85.1% | 81.8% | 85.8% |
| Mean regret of the label (1) | 0.53 | 0.12 | 0.48 | 0.11 |
| Standard error of Q, median over states (2) | 4.5 | 0.29 | 4.8 | 0.31 |
| Grass patches listed, mean | 5.7 | 9.2 | 5.6 | 9.0 |
| Labels left / straight / right | 37 / 26 / 37% | 37 / 26 / 37% | 38 / 25 / 37% | 39 / 24 / 37% |

(1) Both columns are judged by the new values; the first row leaves out three-way ties.
(2) The largest of the state's three actions.

- **Labels:** 5.6% of the training labels change (validation 5.7%), and the best action changes in
  6.6% (6.0%). Each label uses the same random draw as before, so a label changes only where the
  target moved.
- **Prompt text:** only the grass list differs; it grows in 92% of the training states. The text
  goes from 491 to 526 tokens at the median and from 695 to 823 at most (without the picture).
- **About 15% of the labels are still not a best action.** That is the label rule (a draw from the
  target), not noise. `labels.rule: argmax` would remove it; that decision is open.
- **The scale for judging a model moves slightly,** because the validation values change too. The
  rule "grass, then far from wolves" has 54.4% agreement and regret 14.36 (now 54.4% / 14.83);
  "far from wolves, then grass" 52.4% / 10.47 (now 52.1% / 10.97); always left 40.0% / 27.04 (now
  39.6% / 27.52). Results measured on the two versions are not comparable to the decimal.

These changes make the training data cleaner. Whether a model learns more from it is not known: no
run has tested it.

## Is the offline teacher the same teacher?

Compared with the 400 rollouts that NetLogo stored in the rows, in standard errors of the
difference (if both draw from the same distribution: mean 0, standard deviation 1):

| Rows | States | Rollouts per action | Mean | SD | Share of rollouts with a death, NetLogo / offline |
|---|---|---|---|---|---|
| Sheep, validation | 3,155 | 10,000 | -0.003 | 1.000 | 8.07% / 8.05% |
| Wolves, validation | 3,680 | 10,000 | -0.001 | 0.987 | 8.85% / 8.85% |
| Sheep, training | 7,791 | 20,000 | -0.007 | 1.020 | 7.78% / 7.77% |
| Wolves, training | 9,145 | 20,000 | +0.003 | 1.021 | 8.54% / 8.54% |

**Outliers.** Among the 30,577 training means, 14 were more than 4 standard errors apart (up to 22.6)
or differed where the offline reward never varies. Each was tested against the distribution of
400-rollout means:

- 9 of them, in 7 states of 16,936 (4 sheep, 3 wolves), come from the stored positions. The rows
  hold the other animals' positions rounded to 3 decimals, and here an animal is close enough to a
  patch border for that to matter. With positions moved within the rounding, NetLogo's value is an
  ordinary one (p from 0.04 to 0.55).
- The other 5 are ordinary tails of skewed distributions (p from 0.0002 to 0.009).

Three of the four sheep states are in the training set, none in validation or test. Their new
labels are right for the rounded positions, not for the exact ones.

The tests (`tools/tests/test_microsims_teacher.py`) repeat the comparison on 80 stored training
states, check cases with known values, and check that the comparison fails if a rule is changed
(grass worth 6 instead of 5).

## Limits

- **The text view also uses the rounded position.** In 10 of the 7,000 training and validation
  states a "where each move ends" line names the wrong patch. This was so before and is not
  changed here. Storing the positions in full at the next collection would remove both effects.
- **Wolves are not relabelled** (sheep first). The offline teacher works for them.
- Building the three sets takes about 2.5 minutes. A second build gave identical files.
- The comparison script first printed the change statistics for the test set as well. Nothing was
  chosen from them, and the stored script no longer computes them.

## To put it in force

Move the keys of `proposal-relabel.yaml` (except `datasets_dir`) into `config.yaml`, then rebuild
the data sets and the training files. Without a proposal, `dataset.py` rebuilds the sets in place,
so the current ones should be copied first if they are to be kept, and it needs `--species sheep`
as long as the wolves are to stay as they are.
