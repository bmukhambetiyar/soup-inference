# soup-inference

Inference server for **Qwen3-8B on Kaggle 2×NVIDIA T4** (Soup DevOps contest, cohort 2).
Goal: more useful answers per minute (goodput) than the organisers' baseline in scenarios S1–S4, without losing quality.

## Repository layout

| Path | What it is |
|---|---|
| `serve.sh` | Starts the server with one command. `MODE=tp2` (baseline layout) or `MODE=pp2`; extra vLLM flags via `EXTRA_ARGS` |
| `notebook/run_on_kaggle.ipynb` | Kaggle notebook: clones this repo, starts the server, runs quality check + load test + score, saves results |
| `kit/` | The organisers' kit, unchanged: load generator, quality check, scoring, baseline |
| `results/<run>/` | Evidence for every experiment: `run.json`, `quality.json`, `score.txt`, `gpu.csv`, `meta.json` |

## How to run

In a Kaggle notebook with **GPU T4 x2** and **Internet On**:

```bash
git clone https://github.com/bmukhambetiyar/soup-inference.git && cd soup-inference
MODE=tp2 bash serve.sh          # http://localhost:8000, model name qwen3-8b
```

Or open `notebook/run_on_kaggle.ipynb` and run the cells top to bottom.

## Weights

Original `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218` (same as the baseline), served in fp16.
Any quantised weights used later will be listed here with their source or preparation script.

## Baseline (published, median of 3 Kaggle sessions)

| Scenario | Weight | Goodput, req/min | TTFT p50 | TPOT p50 | E2E p50 |
|---|---|---|---|---|---|
| S1 Chat, 32 clients | 35% | 54.5 | 0.54 s | 129 ms | 33.5 s |
| S2 Batch, 64 long docs | 25% | 3.3 | 145 s | 1145 ms | 205 s |
| S3 Single user | 20% | 2.2 | 0.21 s | 48 ms | 24.7 s |
| S4 Burst 0→64→0 | 20% | 55.0 | 0.44 s | 147 ms | 39.4 s |

Quality: 75.3% on the public set (pass mark for us: ≥ 72.3%).

## Hypotheses

| # | Hypothesis | Expectation | Result | Numbers (S1 / S2 / S3 / S4 good/min · quality · score) |
|---|---|---|---|---|
| H0 | Reproduce the baseline (`MODE=tp2`, engine defaults) in my own Kaggle session | ≈ published numbers, score ≈ 0 ± 20 | Confirmed: baseline reproduced within 3% (S3 +9%, within the session noise the organisers mention). Startup 645 s, of which ~315 s is installing vLLM | S1 54.0 / S2 3.2 / S3 2.4 / S4 54.0 · quality 75.7% · score +0.3 |
| H1 | Pipeline parallel instead of tensor parallel (`MODE=pp2`), fp16 | Fewer PCIe exchanges (1 vs ~72 per generation step). S2: noticeably better, 64 documents keep the pipeline full, so both GPUs are busy; S1: about the same, maybe better: while GPU1 finishes one group of requests, GPU0 already starts the next, but each word may come slower (TPOT limit 200 ms, baseline 130 ms, ~70 ms margin); S3: noticeably worse, with one request only one GPU works at any moment while the other waits; S4: little better, similar to S1, with a drop at the beginning and the end when there are few users | Rejected: worse in every scenario (x0.68–0.82). TPOT grew ~35–45% (S1 130→178 ms, S3 44→62 ms): in PP each token passes GPU0 then GPU1 one after the other, so every single request gets slower. The load is closed-loop (fixed number of clients waiting for answers), so slower answers mean fewer answers per minute; the pipeline's extra throughput cannot be used. TP's all-reduces on 2×T4 turned out cheaper than expected | S1 38.0 / S2 2.3 / S3 1.8 / S4 37.5 · quality 75.7% · score +0.0 |
| H2 | Tune vLLM limits (`--max-num-seqs`, `--max-model-len`, `--gpu-memory-utilization`, chunked prefill) | Defaults are made for other GPUs; better batching | _pending_ | |
| H3 | INT4 weights + data parallel: one full copy per GPU behind a router | No GPU-to-GPU traffic, faster decode, more KV cache | _pending_ | |
| H4 | Router keeps each dialog on the same GPU | Prefix cache hits in S1 | _pending_ | |

## What did not work

- **H1, pipeline parallel (`pp2`):** slower than tensor parallel in all four scenarios. Lesson: in this contest the load is closed-loop, so per-request latency limits goodput; trading latency for throughput does not pay off.

## Third-party code and licences

- vLLM — Apache-2.0
- Qwen3-8B weights — Apache-2.0
- `kit/` — provided by the contest organisers
