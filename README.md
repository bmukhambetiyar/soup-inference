# soup-inference

Inference server for **Qwen3-8B on Kaggle 2×NVIDIA T4** (Soup DevOps contest, cohort 2).
Goal: more useful answers per minute (goodput) than the organisers' baseline in scenarios S1–S4, without losing quality.

## Repository layout

| Path | What it is |
|---|---|
| `serve.sh` | Starts the server with one command. `MODE=tp2` or `pp2`, model and draft via env vars, extra vLLM flags via `EXTRA_ARGS`, `GATE_K` for the gate |
| `server/gate.py` | Long-prompt gate: small proxy in front of vLLM (H6) |
| `tools/spec_table.py` | Step-time model that picks the number of guesses K for each load (H4, H5) |
| `notebook/prepare_dataset.ipynb` | One-off notebook: vLLM wheels (and weights, not used, see finding 9) for a faster start |
| `notebook/run_on_kaggle.ipynb` | Kaggle notebook: clones this repo, starts the server, runs quality check + load test + score, saves results |
| `kit/` | The organisers' kit, unchanged: load generator, quality check, scoring, baseline |
| `results/<run>/` | Evidence for every experiment: `run.json`, `quality.json`, `score.txt`, `gpu.csv`, `meta.json` |

## How to run

In a Kaggle notebook with **GPU T4 x2** and **Internet On**:

```bash
git clone https://github.com/bmukhambetiyar/soup-inference.git && cd soup-inference
MODE=tp2 bash serve.sh          # baseline layout, http://localhost:8000, model name qwen3-8b

# best config (H6)
MODE=tp2 DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3 DRAFT_REVISION=08610ffa01dd9f16731fe8f627b85905b6aa51c4 \
SPEC_METHOD=eagle3 SPEC_PER_BS=auto GATE_K=2 \
EXTRA_ARGS='--max-model-len 8192 --compilation-config {"max_cudagraph_capture_size":128} --kv-cache-memory 3530349056' \
bash serve.sh
```

Or open `notebook/run_on_kaggle.ipynb` and run the cells top to bottom.

## Weights

- **Main model:** original `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218` (same as the baseline), served in fp16. Apache-2.0.
- **Speculative decoding draft (H4–H6):** [`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4`, Apache-2.0, public. Trained by Red Hat with the [speculators](https://github.com/vllm-project/speculators) library on ShareGPT_Vicuna_unfiltered and ultrachat_200k (model card); the library's data config uses the `train_sft` split of ultrachat_200k, not the `test_sft` file the load generator uses. Qwen3-8B verifies every guessed word (standard lossless verification), so answers are Qwen3-8B answers; quality equals the baseline.
- **Main model, 8-bit (H7):** [`JunHowie/Qwen3-8B-GPTQ-Int8`](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8), revision `e131f54dea2ba1f99bbee218f75548ed00646cb9`, Apache-2.0, public. GPTQ 8-bit, group size 128, made from `Qwen/Qwen3-8B` with gptqmodel 4.0.0 (`quantize_config.json`). The model card does not name the calibration data. Quality on the 1000-task hidden set: 76.0%, same as fp16.
- **Tested, not used:** `Qwen/Qwen3-8B-AWQ` (H2, quality margin too small), `Qwen/Qwen3-0.6B` as draft (H3).

## Baseline (published, median of 3 Kaggle sessions)

| Scenario | Weight | Goodput, req/min | TTFT p50 | TPOT p50 | E2E p50 |
|---|---|---|---|---|---|
| S1 Chat, 32 clients | 35% | 54.5 | 0.54 s | 129 ms | 33.5 s |
| S2 Batch, 64 long docs | 25% | 3.3 | 145 s | 1145 ms | 205 s |
| S3 Single user | 20% | 2.2 | 0.21 s | 48 ms | 24.7 s |
| S4 Burst 0→64→0 | 20% | 55.0 | 0.44 s | 147 ms | 39.4 s |

Quality: 75.3% on the public set (pass mark for us: ≥ 72.3%).

## Best result so far

**H8: score +81.7** (S1 ×1.53, S2 ×1.27, S3 ×4.55, S4 ×1.53), quality 74.3% on 300 tasks (75.3–75.7% in other runs of the same weights; 76.0% on the 1000-task hidden set), errors 0, both GPUs ~95% busy.
GPTQ-Int8 Qwen3-8B, tensor parallel over 2 GPUs, EAGLE-3 speculative decoding with K chosen by load, long-prompt gate with shortest-first order.

## Hypotheses

| # | Hypothesis | Expectation | Result | Numbers (S1 / S2 / S3 / S4 good/min · quality · score) |
|---|---|---|---|---|
| H0 | Reproduce the baseline (`MODE=tp2`, engine defaults) in my own Kaggle session | ≈ published numbers, score ≈ 0 ± 20 | Confirmed: baseline reproduced within 3% (S3 +9%, within the session noise the organisers mention). Startup 645 s, of which ~315 s is installing vLLM | S1 54.0 / S2 3.2 / S3 2.4 / S4 54.0 · quality 75.7% · score +0.3. Second session: S1 52.5 / S2 3.4 / S3 2.2 / S4 54.0 · 75.0% · +0.0, startup 840 s |
| H1 | Pipeline parallel instead of tensor parallel (`MODE=pp2`), fp16 | Fewer PCIe exchanges (1 vs ~72 per generation step). S2: noticeably better, 64 documents keep the pipeline full, so both GPUs are busy; S1: about the same, maybe better: while GPU1 finishes one group of requests, GPU0 already starts the next, but each word may come slower (TPOT limit 200 ms, baseline 130 ms, ~70 ms margin); S3: noticeably worse, with one request only one GPU works at any moment while the other waits; S4: little better, similar to S1, with a drop at the beginning and the end when there are few users | Rejected: worse in every scenario (×0.68–0.82), same in 2 sessions. In PP the two GPUs work on each answer one after the other, so every answer is slower. Clients wait for their answers, so slower answers = fewer answers per minute. Only the S3 prediction was right | S1 38.0 / S2 2.3 / S3 1.8 / S4 37.5 · quality 75.7% · score +0.0 |
| H2 | Compressed weights: official `Qwen/Qwen3-8B-AWQ` (4-bit, ~3× smaller), same layout as baseline (`MODE=tp2`) | Noticeably faster in all four scenarios: the GPU reads ~3× fewer bytes for every token, so each answer is faster (less than 3×, because the numbers must be unpacked and fast 4-bit kernels are not available on T4). S2 also gets more free memory, so more documents fit at once. Quality: worse than baseline, but just above the 72.3% threshold | Rejected for the final solution. Faster where answers are written (S3 ×3.00, S1 ×1.16, S4 ×1.25), but S2 got worse (×0.42): 35 long documents shared the same prefill speed and all finished late. Quality margin too small: 72.33% on 300 tasks (pass mark 72.3%); on the 1000-task hidden set 73.9% vs 76.0% for fp16 in the same session (−2.1 pp, margin 0.9 pp). The quality prediction was right | S1 63.25 / S2 1.4 / S3 6.6 / S4 68.5 · quality 72.33% · score +10.7 |
| H3 | Speculative decoding: small `Qwen/Qwen3-0.6B` guesses 3 words, fp16 Qwen3-8B checks them in one step (`MODE=tp2`, `DRAFT_REPO=Qwen/Qwen3-0.6B`) | SD only wins where the GPU is idle (waiting for memory) and the small model guesses right often. S3: biggest gain, one user, GPU mostly waits; S1: smaller gain, 32 clients already keep the GPU partly busy; S4: like S1 or less, at the peak (64 clients) the GPU is busier; S2: no gain or worse, GPU is busy with reading long documents (SD does not speed this up) and the small model takes memory that was already 95% full. Quality: same as baseline, the big model approves every word | Partly confirmed. S3 ×2.45 and quality unchanged, as predicted. S1 and S4 much worse (×0.54, ×0.46), not "smaller gain": the small model took KV cache memory (18,432 tokens instead of 58,368), so requests waited in a queue and 65 of 207 S1 answers broke the 5 s TTFT limit. With 30 requests the GPU is busy, so the guesses did not make words faster (TPOT 133 vs 129 ms). Draft accepted ~55% of guesses, 2.7 words per step. Needed `--max-model-len 8192` to start at all | S1 29.5 / S2 2.9 / S3 5.4 / S4 25.5 · quality 75.7% · score +0.0 |
| H4 | Speculative decoding with a 1-layer EAGLE-3 draft (`RedHatAI/Qwen3-8B-speculator.eagle3`) and the number of guesses K chosen by load (`SPEC_PER_BS=auto`: table from `tools/spec_table.py`, K=3 at low load down to K=0 at 37+ requests) | The EAGLE-3 draft is much smaller than Qwen3-0.6B, so it takes much less memory. S3 (GPU idle): much better than baseline; S1, S2, S4 (GPU busy): good, K goes down or to 0 there, so not worse than baseline. Quality: same as baseline | Confirmed, better than expected: all four scenarios beat the baseline. First start failed: only 0.21 GiB left for KV cache. The EAGLE-3 weights took ~1 GiB per GPU; the real cost was CUDA graphs (3.2 GiB). Fixed with `max_cudagraph_capture_size: 128` (no decode step here is bigger than ~72 words) and `--kv-cache-memory` (vLLM's own suggestion): KV cache 46,528 tokens. No request broke a speed limit in S1, S3, S4. The memory part of the prediction was wrong; the load part was right. The step model was too pessimistic: S1 got ×1.49 where it promised ×1.02 | S1 81.0 / S2 3.7 / S3 6.6 / S4 67.0 · quality 75.7% · score +53.2 |
| H5 | Same as H4, only the K table changes. New step model in `tools/spec_table.py`: the KV cache of each request is read once per step, whatever K is, so extra guesses cost less than H4 assumed. Table `[[1,16,3],[17,42,2],[43,64,1],[65,512,0]]`: SD stays on at every load we have | S2: no change (SD speeds up writing words, not reading the documents, and S2 mostly reads); S1: goes up (K 1 → 2); S3: stays the same (K is 3 in both); S4: not sure | Confirmed. S2, S1 and S3 went as predicted; S4 ×1.22 → ×1.50, because SD no longer switches off at the peak (TPOT 140 → 101 ms). Clean Kaggle session: server ready in 630 s | S1 84.25 / S2 3.5 / S3 6.4 / S4 82.5 · quality 75.3% · score +58.7 |
| H6 | Long-prompt gate in front of vLLM (`server/gate.py`, `GATE_K=2`): at most 2 prompts longer than 10,000 characters inside vLLM at a time, the rest wait in order. Short prompts pass at once. Same request, same answer, only the moment changes | S2 better: an answer is no longer written while 10 other documents are being read, so it does not stretch to ~50 s. S1, S3, S4 unchanged (the gate never holds them) | Confirmed. S2 answer time after reading 50 s → 6 s (TPOT 853 → 100 ms), 40 of 64 documents in the 207 s limit instead of 35. The gate held exactly the 64 S2 documents and none of the 911 other requests. Clean session: ready in 720 s | S1 86.5 / S2 4.0 / S3 6.6 / S4 83.5 · quality 75.7% · score +67.0 |
| H7 | 8-bit weights (`JunHowie/Qwen3-8B-GPTQ-Int8`) instead of fp16, on top of H6 | Quality: slightly worse | Quality prediction not confirmed: no quality loss. 75.7% on 300 tasks (fp16: 75.7%), 76.0% on the 1000-task hidden set (fp16 in an earlier session: 76.0%). S3 ×3.00 → ×4.55 (TPOT 18 → 11 ms): with one user each step mostly reads the weights, and Int8 halves them. S1/S2/S4 unchanged: with 30+ requests reading the weights is no longer the main part of a step. KV cache 70,848 tokens (5 GiB set by hand). CPU mean 66%, p95 80%: not the limit. Ready in 330 s (vLLM already installed in that session) | S1 83.25 / S2 3.9 / S3 10.0 / S4 84.0 · quality 75.7% (hidden 76.0%) · score +78.2 |
| H8 | Long-prompt gate lets in the **shortest** waiting prompt first instead of the first one that came (`GATE_ORDER=sjf`, shortest-job-first). Idea seen in a public competitor repo (san777bit/soup-DevOps, H22); written here ourselves | (no prediction written before the run) | Confirmed. S2 ×1.18 → ×1.27: 42 of 64 documents inside the 207 s limit instead of 39; S1, S3, S4 unchanged. Quality 74.3% on 300 tasks vs 75.7% in H7 with the same model: run-to-run noise (4 CRUXEval tasks; the gate never holds the short quality requests). Ready in 120 s (same session, vLLM installed) | S1 83.5 / S2 4.2 / S3 10.0 / S4 84.0 · quality 74.3% · score +81.7 |
| H9 | Router keeps each dialog on the same GPU | Prefix cache hits in S1 | Dropped: only makes sense with two copies of the model (data parallel). With one tensor-parallel copy the prefix cache is already shared | |
| H10 | Tune vLLM limits (`--max-num-batched-tokens`, `--max-num-seqs`, memory) | Defaults are made for other GPUs; better batching | Partly done inside H3–H4: `--max-model-len 8192`, CUDA graphs up to 128 tokens, `--kv-cache-memory` | |

## Key findings

1. **Speed of each answer is what counts.** Clients wait for each answer, so faster answers = more answers per minute. In S1, S3 and S4 almost no request broke a speed limit; requests only failed when they had to wait in a queue (H3).
2. **Speculative decoding pays off where the GPU waits for memory.** With one user (S3) every step mostly reads the weights, so checking 3 guessed words costs almost nothing: ×3. With 30+ requests the GPU is busy, so fewer guesses (K) are better. A simple step-time model picks K for each load (`tools/spec_table.py`).
3. **Memory decides whether a speed-up survives load.** A separate draft model and CUDA graphs ate the KV cache, requests queued and S1/S4 collapsed (H3, first H4 start). Capping CUDA graphs and setting `--kv-cache-memory` gave the memory back.
4. **The step model was too pessimistic, and the reason was useful.** Reading each request's KV cache happens once per step, whatever K is. Splitting the per-request cost into two parts predicted that SD helps even at the S4 peak, and it did (H5).
5. **In S2 the problem was the order, not the speed.** vLLM already reads documents one by one, but every answer was written in steps shared with the next documents' reading. Letting only 2 long prompts in at a time made answers 8× faster (H6).
6. **GPU utilisation (nvidia-smi) does not show speed.** It was ~100 % for both TP and PP, though PP was 30 % slower.
7. **Startup is 10–12 min in a clean session, mostly pip.** The 15-minute limit leaves little margin; offline wheels are prepared in `notebook/prepare_dataset.ipynb`.
8. **Quality check has ~±1 % noise.** The same model gave 74.7–76.0% between runs.

9. **Packages from an attached Kaggle input install fast; model weights from it load very slowly.** Offline pip install from wheels: ~110 s instead of ~5 min. Loading the Int8 weights from the same input: 1202 s (vs 8 s from local disk after a ~1 min HuggingFace download), because the input is read over the network in small pieces. So `serve.sh` takes packages from the input and models from HuggingFace.

**Next:** repeat the best config in clean sessions to see the spread; publish the notebooks.

## What did not work

- **H1, pipeline parallel:** ~30 % slower in all four scenarios; the two GPUs work on each answer one after the other.
- **H2, 4-bit AWQ:** fast, but S2 ×0.42 and only 0.9 pp above the quality pass mark on 1000 tasks.
- **H3, Qwen3-0.6B as draft:** S3 ×2.45, but the draft's KV cache left 1/3 of the memory, so S1/S4 queued (×0.54, ×0.46).
- **First H4 start:** crashed, 0.21 GiB left for KV cache; 3.2 GiB per GPU went to CUDA graphs.
- **Our first K table (H4):** switched SD off above 36 requests where it still helps; fixed in H5.

## Third-party code and licences

- vLLM — Apache-2.0
- aiohttp (used by `server/gate.py`) — Apache-2.0
- Qwen3-8B weights — Apache-2.0
- RedHatAI/Qwen3-8B-speculator.eagle3 (EAGLE-3 draft) — Apache-2.0
- `kit/` — provided by the contest organisers
