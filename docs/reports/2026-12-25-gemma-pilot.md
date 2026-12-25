# Pilot: Gemma 4 12B without training on the sheep's task (2026-12-25)

`mlx-community/gemma-4-12B-it-qat-4bit` with MLX on the M5 Max (plan Task 9b, first step). It gets the prompt of our sheep
model unchanged (rules and text view) and one more line, in its own chat format:

> Answer with one word only: left, straight or right.

Purpose: does the prompt work, and how long does each way of answering take? Validation states only; no test state was
used.

**Result: the prompt works. Gemma steps on grass and ignores the wolves. Thinking before each answer is not practical.**

| Every 20th validation state (100) | Agreement | Regret | Lands on grass where only some moves do (36) | Least deadly move where danger differs (34) | Time per decision |
|---|---|---|---|---|---|
| Gemma, probabilities of the labels | 49% | 18.5 | 100% | 35% | 364 ms |
| Gemma, writes one word | 49% | 18.5 | | | 466 ms |
| `sheep-contest` | 74% | 6.2 | 86% | 75% | about 30 ms |
| Grass, then far from wolves | 55% | 9.5 | 100% | 62% | |
| Random | 34% | 19.5 | | 35% (1) | |

(1) On all validation states. With 100 states, one standard error of the agreement is about 5 points.

- It answers with one of the three labels every time (they hold all of the probability of its first word).
- **With thinking** (20 states, at most 3,000 tokens): 89 s per decision, and in 18 of 20 states the limit was
  reached before an answer. It restates the whole prompt first. Two answers are too few to say how good it would be.

Script: `python -m tools.microsims.evaluate_larger`, run with the training Python.

## Proposal for the comparison (the author decides)

1. **Test set, 2,000 states, once:** Gemma by the probabilities of the labels (about 12 minutes), and our own 0.8B base
   model without training (about 2 minutes), with the prompts of this pilot.
2. **Thinking:** report the pilot's time as the finding. A run on 100 validation states with a limit of 8,000 tokens would
   take up to about 7 hours and could be done in a night.
3. **Gemini:** a pilot on 100 validation states with the same text first (gate G4), which shows the cost.
