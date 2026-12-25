# Readout spike report (Task 1)

Date: 2026-11-01. Result: **gate passed.**

## Setup

- llama.cpp release `b11960`, asset `llama-b11960-bin-macos-arm64.tar.gz` (SHA-256 matched the pinned value). macOS ran the downloaded binary without complaint.
- Server: `llama-server -hf ggml-org/Qwen3.5-0.8B-Base-GGUF:BF16 --host 127.0.0.1 --port 8089 -np 1 -c 4096 --no-webui`.
- The `-hf` download (1.56 GB) went to the Hugging Face cache (`~/.cache/huggingface/hub`), not to a llama.cpp-specific cache.
- Reproduce: start the server, then run `spike/readout.sh [port]`. Prompts are in `spike/prompts/`.

## Step 4: label tokens (`/tokenize`, `add_special: false`, `parse_special: false`)

| Text | Ids | Tokens |
|---|---|---|
| `" A"` | 357 | 1 |
| `" B"` | 417 | 1 |
| `" C"` | 351 | 1 |
| `" D"` | 414 | 1 |
| `" E"` | 458 | 1 |
| `" left"` | 2047 | 1 |
| `" right"` | 1245 | 1 |
| `" turn-left"` | 2404, 7699 | 2 |

## Step 5: raw (R) vs bias (B) readout

All labels were in R's top 50 and in B's list for every prompt. Labels A–C for the sheep prompt, A–E for the others.

| Prompt | Max \|p_R − p_B\| | Argmax agree |
|---|---|---|
| `props` | 5.2e-07 | yes (A) |
| `sheep1` | 1.09e-06 | yes (A) |
| `sugar1_rules` | 8.3e-07 | yes (E) |
| `sugar1` | 2.9e-07 | yes (D) |
| `sugar2` | 6.7e-07 | yes (B) |

Max over all prompts: **1.09e-06** (tolerance 1e-4). The B request from the plan worked unchanged.

## Step 6: determinism and timing

- B repeated 5 times per prompt with `cache_prompt: false`: bit-identical on every prompt.
- `cache_prompt: true` (3 repeats) gave values identical to `false` on every prompt. The extension uses `false`.
- Server-side time per B call (`timings.prompt_ms + predicted_ms`, median of 5):
  - shortest prompt (`props`, 71 tokens): 30.3 ms;
  - longest (`sugar1_rules`, 266 tokens): 40.9 ms.
- Wall time per call in `readout.sh` was 547–680 ms, mostly httpie/jq process startup, not server latency.

## Pinned JSON

All requests: `POST`, `Content-Type: application/json`.

### 1. `POST /tokenize`

```json
{"content": " A", "add_special": false, "parse_special": false}
```

Response: `{"tokens": [357]}`. Read `tokens`; a label is valid only if its length is 1. The tokenized text is a space plus the label.

### 2. `POST /completion` (readout B; `<k>` = number of labels)

```json
{"prompt": "<prompt ending in Answer:>", "n_predict": 1, "n_probs": <k>, "post_sampling_probs": true,
 "samplers": ["temperature"], "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
 "logit_bias": [[<id1>, 100.0], [<id2>, 100.0]],
 "cache_prompt": false}
```

- Read `completion_probabilities[0].top_probs[]`, whose entries are `{id, token, bytes, prob}`.
- For each label id, find the entry by `id` and take `prob`. A missing label is an error.
- `p_i = prob_i / sum(prob)`.
- `top_probs` is sorted by probability, not label order, so match by `id`.
- Everything else in the response (`content`, `timings`, …) is ignored.

Example response (sheep1):

```json
{"content":" A","completion_probabilities":[{"id":357,"token":" A","prob":0.3837779,"top_probs":[{"id":357,"prob":0.3837779},{"id":351,"prob":0.3121164},{"id":417,"prob":0.3041057}]}]}
```

### 3. Raw cross-check (R; not used by the extension)

```json
{"prompt": "...", "n_predict": 1, "n_probs": 50, "post_sampling_probs": false, "cache_prompt": false}
```

Read `completion_probabilities[0].top_logprobs[]`, take `exp(logprob)` over the label ids and renormalize.
