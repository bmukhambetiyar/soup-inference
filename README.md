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
| H1 | Pipeline parallel instead of tensor parallel (`MODE=pp2`), fp16 | Fewer PCIe exchanges (1 vs ~72 per generation step). S2: noticeably better, 64 documents keep the pipeline full, so both GPUs are busy; S1: about the same, maybe better: while GPU1 finishes one group of requests, GPU0 already starts the next, but each word may come slower (TPOT limit 200 ms, baseline 130 ms, ~70 ms margin); S3: noticeably worse, with one request only one GPU works at any moment while the other waits; S4: little better, similar to S1, with a drop at the beginning and the end when there are few users | Rejected: worse in every scenario (×0.68–0.82), same in 2 sessions. In PP the two GPUs work on each answer one after the other, so every answer is slower. Clients wait for their answers, so slower answers = fewer answers per minute. Only the S3 prediction was right | S1 38.0 / S2 2.3 / S3 1.8 / S4 37.5 · quality 75.7% · score +0.0 |
| H2 | Compressed weights: official `Qwen/Qwen3-8B-AWQ` (4-bit, ~3× smaller), same layout as baseline (`MODE=tp2`) | Noticeably faster in all four scenarios: the GPU reads ~3× fewer bytes for every token, so each answer is faster (less than 3×, because the numbers must be unpacked and fast 4-bit kernels are not available on T4). S2 also gets more free memory, so more documents fit at once. Quality: worse than baseline, but just above the 72.3% threshold | _pending_ | |
| H3 | Speculative decoding: small `Qwen/Qwen3-0.6B` guesses 3 words, fp16 Qwen3-8B checks them in one step (`MODE=tp2`, `DRAFT_REPO=Qwen/Qwen3-0.6B`) | SD only wins where the GPU is idle (waiting for memory) and the small model guesses right often. S3: biggest gain, one user, GPU mostly waits; S1: smaller gain, 32 clients already keep the GPU partly busy; S4: like S1 or less, at the peak (64 clients) the GPU is busier; S2: no gain or worse, GPU is busy with reading long documents (SD does not speed this up) and the small model takes memory that was already 95% full. Quality: same as baseline, the big model approves every word | _pending_ | |
| H4 | Speculative decoding with a 1-layer EAGLE-3 draft (`RedHatAI/Qwen3-8B-speculator.eagle3`) and the number of guesses K chosen by load (`SPEC_PER_BS=auto`: table from `tools/spec_table.py`, K=3 at low load down to K=0 at 37+ requests) | The EAGLE-3 draft is much smaller than Qwen3-0.6B, so it takes much less memory. S3 (GPU idle): much better than baseline; S1, S2, S4 (GPU busy): good, K goes down or to 0 there, so not worse than baseline. Quality: same as baseline | _pending_ | |
| H5 | Same as H4, only the K table changes. New step model in `tools/spec_table.py`: the KV cache of each request is read once per step, whatever K is, so extra guesses cost less than H4 assumed. Table `[[1,16,3],[17,42,2],[43,64,1],[65,512,0]]`: SD stays on at every load we have | S2: no change (SD speeds up writing words, not reading the documents, and S2 mostly reads); S1: goes up (K 1 → 2); S3: stays the same (K is 3 in both); S4: not sure | _pending_ | |
| H6 | Router keeps each dialog on the same GPU | Prefix cache hits in S1 | _pending_ | |
| H7 | Tune vLLM limits (`--max-num-batched-tokens`, `--max-num-seqs`, `--gpu-memory-utilization`) | Defaults are made for other GPUs; better batching | _pending_ | |

## Key findings

1. **Speed of each answer is what counts.** In S1, S3 and S4 no request broke a speed limit. The score only depends on how many answers finish in time, and the clients wait for each answer. Faster answers → more points.
2. **S2 is limited by memory and reading speed.** The GPU memory for long documents fills up, so only ~16 of 64 documents are processed at once; the rest wait.
3. **GPU utilisation (nvidia-smi) does not show speed.** It was ~100 % for both TP and PP, though PP was 30 % slower.
4. **Startup is ~10 min, half of it is installing vLLM.** Pre-installed packages would save the most time.
5. **Quality check has ~±1 % noise.** The same model gave 2 different answers out of 300.

**Next:** compress the model weights (quantization). It should make every answer faster and free memory for S2.

## What did not work

- **H1, pipeline parallel (`pp2`):** about 30 % slower than the baseline in all four scenarios, because each answer became slower.

## Third-party code and licences

- vLLM — Apache-2.0
- Qwen3-8B weights — Apache-2.0
- `kit/` — provided by the contest organisers
