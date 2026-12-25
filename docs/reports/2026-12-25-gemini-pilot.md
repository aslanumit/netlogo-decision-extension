# Pilot: `gemini-decision-2` on the sheep's task (2026-12-25)

Google's decision model (released 2026-12-15) through its Decisions API, without any training for this task (plan Task 9,
first step; the author chose version 2 over `gemini-decision-1`). One request per state: the prompt of our sheep model unchanged as
the input, one choice question ("Which way do you go: left, straight or right?") with the options left, straight and
right and no further description. The answer holds a probability per option.

Purpose: does it work, and what do time and cost look like? 100 validation states (every 20th, the same as in
`2026-12-25-gemma-pilot.md`); no test state was sent.

**Result: it works. Without training, it is about as good as Gemma 4 12B: it steps on grass and hardly heeds the wolves.**

| 100 validation states | Agreement | Regret | Lands on grass where only some moves do (36) | Least deadly move where danger differs (34) | Time per decision |
|---|---|---|---|---|---|
| `gemini-decision-2` | 51% | 17.9 | 94% | 41% | 277 ms (1) |
| Gemma 4 12B | 49% | 18.5 | 100% | 35% | 364 ms |
| `sheep-contest` | 74% | 6.2 | 86% | 75% | about 30 ms |
| Grass, then far from wolves | 55% | 9.5 | 100% | 62% | |
| Random | 34% | 19.5 | | | |

(1) Median of single requests one after the other, with the network; between 0.20 and 0.48 s.

- One standard error of the agreement is about 5 points, so Gemini and Gemma cannot be told apart here.
- **Cost:** 562 input tokens per state, 0.56 cents for the 100 states; about 11 cents for the 2,000 test states.
- Only the prompts were sent. **The key was meant to be of a paid project, but Google counted it as Free Tier** (seen later the
  same day in a limit error of the test run). According to its pricing page, Google uses requests of the free tier to
  improve its products. The prompts hold simulated sheep only and no labels. The model has no thinking mode.

Script: `python -m tools.microsims.evaluate_gemini`. The key is read from `GEMINI_API_KEY` or the macOS keychain (service
`gemini-api-key`) and is never printed or written to a file.
