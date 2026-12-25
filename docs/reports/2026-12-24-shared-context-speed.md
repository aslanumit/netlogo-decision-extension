# Faster decisions: the shared context is read once (2026-12-24)

Question: can the model answer faster, so that simulations take less time? Measured with `sheep-patches-seed1` (0.8B,
16-bit) through `llama-server` b11960 on an M5 Max, on real sheep prompts (about 490 tokens; the first 250, the
rules, are the same for every sheep).

**Result: reading the rules once saves about a third. Several sheep at once and smaller files do not help here.**

| Setup | Time per decision | Same choice as before |
|---|---|---|
| Before: whole prompt, one at a time | 43 to 47 ms | |
| 8-bit file (0.83 GB) | 46 ms | 99.4% |
| 4-bit file (0.54 GB) | 49 ms | 91.0% |
| 4 at once / 8 at once (`-ub` 2048 / 4096) | 45 / 46 ms | 100% |
| **Rules read once** | **31 ms** | **100% of 240** (largest difference of a probability 0.001) |
| Rules read once, 8 at once / 16 at once | 29 / 28 ms | 100% |

- **Why not batching:** `llama-bench` reads 13,800 tokens per second with one prompt of 512 and 14,200 with 2,048 at a
  time. One prompt already keeps the GPU busy. On an NVIDIA GPU this may differ; not measured. A primitive for many
  turtles at once was discussed and left for then.
- The model is loaded once (0.5 s when the file is in memory) and stays in memory until the last workspace
  releases it. The time per decision is reading.

## In the extension

No new primitive: `decision:context` already holds the shared text. How it works and how results stay independent of
what the server read before is in the README ("Limits") and in CLAUDE.md ("Request path").

Checked on all 2,000 validation states: the same choice as with the old requests in 100%, largest difference of a
probability 0.002, 32 ms per request (46 before). In NetLogo with the real model:

- 32 ms per decision instead of 47 (4,543 decisions).
- 54 ticks of the trained sheep are identical, tick by tick, to the earlier run on the same seed.
- Two parallel runs on one server give the same tables as the two runs one after the other (25 ticks, temperature
  0.3).
- The Decision model sends the rules as the context; the whole prompt is unchanged (`text_parity.py`: all
  6,835 validation rows and 2,457 live decisions equal), so trained models still fit.

Scripts: `data/micro-sims/diagnostics/2026-12-24-simulation/` (`speed.py`, `shared_rules.py`, `batch_rules.py`,
`prompt_cache.py`; not in git).
