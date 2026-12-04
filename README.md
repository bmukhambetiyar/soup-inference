# soup-inference

Inference server for **Qwen3-8B on Kaggle 2×NVIDIA T4** (Soup DevOps contest, cohort 2), plus the bonus model **Qwen3-30B-A3B**.
Goal: more useful answers per minute (goodput) than the organisers' baseline in scenarios S1–S4, without losing quality.

## Result

Goodput = answers per minute that met the time limits. In brackets: how many times faster than the baseline.

| | Baseline 8B | **Ours, Qwen3-8B (H14, 3 runs)** | Baseline 30B | Ours, Qwen3-30B-A3B (B2 / B3, bonus) |
|---|---|---|---|---|
| S1 chat, 32 clients | 54.5 | **81.75–90.25** (×1.50–1.66) | 73.75 | 90.75 / 89.75 (×1.23 / ×1.22) |
| S2 64 long documents | 3.3 | **4.1–4.3** (×1.24–1.30) | 2.7 | 4.4 (×1.63) |
| S3 single user | 2.2 | **9.8–10.0** (×4.45–4.55) | 11.0 | 13.8 (×1.25) |
| S4 burst 0→64→0 | 55.0 | **82.5–89.0** (×1.50–1.62) | 82.5 | 96.5 / 95.0 (×1.17 / ×1.15) |
| Quality, 300 tasks | 75.3% | 75.0% (74.3–75.7% across all Int8 runs) | — | 78.7% / 77.7% |
| Quality, 1000 hidden tasks | — | 76.0% (same weights, H7) | — | 79.4% |
| Errors | | 0 | | 0 |
| Contest score | | **+86.1 / +89.2 / +78.6** | | **+31.2 / +30.3** |

Both GPUs ~94–95% busy. Ready to serve 570–705 s after the start cell in a fresh session, offline install included (5 fresh sessions; limit 15 min); 120–420 s when vLLM is already installed in the session.

## Submission

| What | Link |
|---|---|
| Main solution, Qwen3-8B (Kaggle notebook) | [www.kaggle.com/code/bibarysmukhambetiyar/qwen3-8b-2xt4-eagle3-server](https://www.kaggle.com/code/bibarysmukhambetiyar/qwen3-8b-2xt4-eagle3-server) |
| Bonus, Qwen3-30B-A3B (Kaggle notebook) | [www.kaggle.com/code/bibarysmukhambetiyar/qwen3-30b-a3b-2xt4-eagle3-server](https://www.kaggle.com/code/bibarysmukhambetiyar/qwen3-30b-a3b-2xt4-eagle3-server) |
| vLLM wheels for an offline install (Kaggle notebook, attached as input to both) | [www.kaggle.com/code/bibarysmukhambetiyar/vllm-0-34-offline-wheels](https://www.kaggle.com/code/bibarysmukhambetiyar/vllm-0-34-offline-wheels) |
| Code (this repo) | https://github.com/bmukhambetiyar/soup-inference |

The server starts with cells 1–4 of the notebook (`bash serve.sh` with the chosen preset) and listens on `http://localhost:8000`. The cells after that run the organisers' kit (quality check, load generator, score); they are not needed to start the server, but they give the load generator log for the leaderboard. The last cell leaves the server running. Everything the start downloads is public: this repo, the wheels notebook, the model weights on HuggingFace. No weights are prepared by us.

## How it works

```
loadgen ──► :8000 server/gate.py ──► :8001 vLLM 0.34, Qwen3-8B GPTQ-Int8, tensor parallel over GPU0 + GPU1
            long-prompt gate                 EAGLE-3 speculative decoding, number of guesses K chosen by load
            (≤2 long prompts inside,
             shortest first)
```

1. **Tensor parallel over both T4** (H0, H1). Pipeline parallel was ~30% slower: its two GPUs work on each answer one after the other.
2. **8-bit weights** (H7): `JunHowie/Qwen3-8B-GPTQ-Int8`. Every step reads half as many bytes; quality equals fp16 (76.0% on 1000 tasks). 4-bit AWQ was too close to the quality pass mark (H2).
3. **Speculative decoding with an EAGLE-3 head** (H4, H5). A 1-layer draft guesses up to 3 words, Qwen3-8B checks them all in one step and keeps only the words it would have written itself, so answers do not change. How many words to guess depends on how many requests are running: `tools/spec_table.py` turns a simple step-time model into the table `[[1,16,3],[17,42,2],[43,64,1],[65,512,0]]` (`SPEC_PER_BS=auto`).
4. **Memory for the KV cache** (H3, H4): CUDA graphs only up to 128 tokens per step (no decode step here is bigger) and `--kv-cache-memory` set by hand. Without this the draft and the graphs left almost no KV cache.
5. **Long-prompt gate** (H6, H8): a ~120-line proxy. At most 2 prompts longer than 10,000 characters are inside vLLM at a time; the waiting ones go in shortest first. The S2 answers are then written in seconds instead of being stretched by the next documents' reading, and more documents finish inside the 207 s limit. Chat and single-user requests are never held.
6. **Fast start** (H11, H12): vLLM is installed from wheels in an attached Kaggle notebook output; model weights come from HuggingFace (faster than reading them from the input).
7. **Bigger steps** (H14): up to 8192 tokens per step instead of vLLM's default 2048. With speculative decoding the draft slots took part of the 2048 budget (vLLM warns about it). Runs: +79.4 / +81.7 without, +86.1 / +89.2 / +78.6 with (the third is the saved Kaggle version).

## Repository layout

| Path | What it is |
|---|---|
| `serve.sh` | Starts the server with one command. Model, draft, K table, gate and extra vLLM flags via env vars; installs vLLM offline if wheels are attached |
| `server/gate.py` | Long-prompt gate: small proxy in front of vLLM (H6, H8) |
| `tools/spec_table.py` | Step-time model that picks the number of guesses K for each load (H4, H5) |
| `tools/api_check.py` | Checks the API the spec requires: `/health`, `/v1/models`, `/v1/completions` and `/v1/chat/completions`, streaming and not, with `ignore_eos` and `include_usage` (notebook cell 5) |
| `notebook/run_on_kaggle.ipynb` | Kaggle notebook: clones this repo, starts the server (`PRESET = "8b"` or `"30b"`), runs quality check + load test + score, saves results and a zip |
| `notebook/run_on_kaggle_30b.ipynb` | The same notebook with `PRESET = "30b"` (bonus) |
| `notebook/prepare_dataset.ipynb` | One-off notebook: downloads the vLLM wheels; its output is attached to the main notebook as an input. Published on Kaggle as [vllm-0-34-offline-wheels](https://www.kaggle.com/code/bibarysmukhambetiyar/vllm-0-34-offline-wheels) |
| `kit/` | The organisers' kit, unchanged: load generator, quality check, scoring, baselines. The notebook uses the Kaggle dataset `devops-contest-inference-2xt4` instead when it is attached as an input, and falls back to this copy |
| `results/<run>/` | Evidence for every experiment: `run.json`, `quality.json`, `score.txt`, `gpu.csv`, `cpu.csv`, `meta.json` (settings and startup time) |

## How to run

**Kaggle notebook** (GPU T4 x2, Internet On): open `notebook/run_on_kaggle.ipynb`, attach the wheels notebook [vllm-0-34-offline-wheels](https://www.kaggle.com/code/bibarysmukhambetiyar/vllm-0-34-offline-wheels) as an input (Add Input → Notebooks; optional, makes the start ~3 min faster), set `PRESET = "8b"` (main) or `"30b"` (bonus) in the second cell, Run All.

**By hand**, the main solution:

```bash
git clone https://github.com/bmukhambetiyar/soup-inference.git && cd soup-inference
MODEL_REPO=JunHowie/Qwen3-8B-GPTQ-Int8 MODEL_REVISION=e131f54dea2ba1f99bbee218f75548ed00646cb9 \
DRAFT_REPO=RedHatAI/Qwen3-8B-speculator.eagle3 DRAFT_REVISION=08610ffa01dd9f16731fe8f627b85905b6aa51c4 \
SPEC_METHOD=eagle3 SPEC_PER_BS=auto GATE_K=2 GATE_ORDER=sjf \
EXTRA_ARGS='--max-model-len 8192 --compilation-config {"max_cudagraph_capture_size":128} --kv-cache-memory 5368709120 --max-num-batched-tokens 8192' \
bash serve.sh                    # http://localhost:8000, model name qwen3-8b
```

`MODE=tp2 bash serve.sh` with no other variables starts the baseline layout (fp16 Qwen3-8B, no draft, no gate).

## Weights

- **Main model (H7–H14):** [`JunHowie/Qwen3-8B-GPTQ-Int8`](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8), revision `e131f54dea2ba1f99bbee218f75548ed00646cb9`, Apache-2.0, public. GPTQ 8-bit, group size 128, made from `Qwen/Qwen3-8B` with gptqmodel 4.0.0 (`quantize_config.json`). The model card does not name the calibration data. Quality on the 1000-task hidden set: 76.0%, same as fp16.
- **fp16 model (H0–H6):** original `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218` (same as the baseline). Apache-2.0.
- **EAGLE-3 draft for 8B (H4–H14):** [`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4`, Apache-2.0, public. Trained by Red Hat with the [speculators](https://github.com/vllm-project/speculators) library on ShareGPT_Vicuna_unfiltered and ultrachat_200k, thinking off (model card); the library's data config uses the `train_sft` split of ultrachat_200k, not the `test_sft` file the load generator uses. Qwen3-8B verifies every guessed word (standard lossless verification), so answers are Qwen3-8B answers.
- **Bonus model:** official [`Qwen/Qwen3-30B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4), revision `9b534e4318b7ebc3c961a839f13eb18b1833f441` (same as the 30B baseline), Apache-2.0.
- **EAGLE-3 draft for 30B:** [`RedHatAI/Qwen3-30B-A3B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-30B-A3B-speculator.eagle3), revision `6afc5aa2477b923467fb9a8d906782b984a9a6ba`, Apache-2.0, public. Trained with speculators on Magpie-Pro-300K-Filtered and ultrachat_200k (model card), with thinking on, while the contest turns thinking off; this probably lowers how often its guesses are accepted (~56%).
- **Tested, not used:** `Qwen/Qwen3-8B-AWQ` (H2, quality margin too small), `Qwen/Qwen3-0.6B` as draft (H3).

## Baseline (published, median of 3 Kaggle sessions)

| Scenario | Weight | Goodput, req/min | TTFT p50 | TPOT p50 | E2E p50 |
|---|---|---|---|---|---|
| S1 Chat, 32 clients | 35% | 54.5 | 0.54 s | 129 ms | 33.5 s |
| S2 Batch, 64 long docs | 25% | 3.3 | 145 s | 1145 ms | 205 s |
| S3 Single user | 20% | 2.2 | 0.21 s | 48 ms | 24.7 s |
| S4 Burst 0→64→0 | 20% | 55.0 | 0.44 s | 147 ms | 39.4 s |

Quality: 75.3% on the public set (pass mark for us: ≥ 72.3%).

## Hypotheses

| # | Hypothesis | Expectation (written before the run) | Result | Numbers (S1 / S2 / S3 / S4 good/min · quality · score) |
|---|---|---|---|---|
| H0 | Reproduce the baseline (`MODE=tp2`, engine defaults) in my own Kaggle session | ≈ published numbers, score ≈ 0 ± 20 | Confirmed: baseline reproduced within 3% (S3 +9%, within the session noise the organisers mention). Startup 645 s, of which ~315 s is installing vLLM | S1 54.0 / S2 3.2 / S3 2.4 / S4 54.0 · quality 75.7% · score +0.3. Second session: S1 52.5 / S2 3.4 / S3 2.2 / S4 54.0 · 75.0% · +0.0, startup 840 s |
| H1 | Pipeline parallel instead of tensor parallel (`MODE=pp2`), fp16 | Fewer PCIe exchanges (1 vs ~72 per generation step). S2: noticeably better, 64 documents keep the pipeline full, so both GPUs are busy; S1: about the same, maybe better: while GPU1 finishes one group of requests, GPU0 already starts the next, but each word may come slower (TPOT limit 200 ms, baseline 130 ms, ~70 ms margin); S3: noticeably worse, with one request only one GPU works at any moment while the other waits; S4: little better, similar to S1, with a drop at the beginning and the end when there are few users | Rejected: worse in every scenario (×0.68–0.82), same in 2 sessions. In PP the two GPUs work on each answer one after the other, so every answer is slower. Clients wait for their answers, so slower answers = fewer answers per minute. Only the S3 prediction was right | S1 38.0 / S2 2.3 / S3 1.8 / S4 37.5 · quality 75.7% · score +0.0 |
| H2 | Compressed weights: official `Qwen/Qwen3-8B-AWQ` (4-bit, ~3× smaller), same layout as baseline (`MODE=tp2`) | Noticeably faster in all four scenarios: the GPU reads ~3× fewer bytes for every token, so each answer is faster (less than 3×, because the numbers must be unpacked and fast 4-bit kernels are not available on T4). S2 also gets more free memory, so more documents fit at once. Quality: worse than baseline, but just above the 72.3% threshold | Rejected for the final solution. Faster where answers are written (S3 ×3.00, S1 ×1.16, S4 ×1.25), but S2 got worse (×0.42): 35 long documents shared the same prefill speed and all finished late. Quality margin too small: 72.33% on 300 tasks (pass mark 72.3%); on the 1000-task hidden set 73.9% vs 76.0% for fp16 in the same session (−2.1 pp, margin 0.9 pp). The quality prediction was right | S1 63.25 / S2 1.4 / S3 6.6 / S4 68.5 · quality 72.33% · score +10.7 |
| H3 | Speculative decoding: small `Qwen/Qwen3-0.6B` guesses 3 words, fp16 Qwen3-8B checks them in one step (`MODE=tp2`, `DRAFT_REPO=Qwen/Qwen3-0.6B`) | SD only wins where the GPU is idle (waiting for memory) and the small model guesses right often. S3: biggest gain, one user, GPU mostly waits; S1: smaller gain, 32 clients already keep the GPU partly busy; S4: like S1 or less, at the peak (64 clients) the GPU is busier; S2: no gain or worse, GPU is busy with reading long documents (SD does not speed this up) and the small model takes memory that was already 95% full. Quality: same as baseline, the big model approves every word | Partly confirmed. S3 ×2.45 and quality unchanged, as predicted. S1 and S4 much worse (×0.54, ×0.46), not "smaller gain": the small model took KV cache memory (18,432 tokens instead of 58,368), so requests waited in a queue and 65 of 207 S1 answers broke the 5 s TTFT limit. With 30 requests the GPU is busy, so the guesses did not make words faster (TPOT 133 vs 129 ms). Draft accepted ~55% of guesses, 2.7 words per step. Needed `--max-model-len 8192` to start at all | S1 29.5 / S2 2.9 / S3 5.4 / S4 25.5 · quality 75.7% · score +0.0 |
| H4 | Speculative decoding with a 1-layer EAGLE-3 draft (`RedHatAI/Qwen3-8B-speculator.eagle3`) and the number of guesses K chosen by load (`SPEC_PER_BS=auto`: table from `tools/spec_table.py`, K=3 at low load down to K=0 at 37+ requests) | The EAGLE-3 draft is much smaller than Qwen3-0.6B, so it takes much less memory. S3 (GPU idle): much better than baseline; S1, S2, S4 (GPU busy): good, K goes down or to 0 there, so not worse than baseline. Quality: same as baseline | Confirmed, better than expected: all four scenarios beat the baseline. First start failed: only 0.21 GiB left for KV cache. The EAGLE-3 weights took ~1 GiB per GPU; the real cost was CUDA graphs (3.2 GiB). Fixed with `max_cudagraph_capture_size: 128` (no decode step here is bigger than ~72 words) and `--kv-cache-memory` (vLLM's own suggestion): KV cache 46,528 tokens. No request broke a speed limit in S1, S3, S4. The memory part of the prediction was wrong; the load part was right. The step model was too pessimistic: S1 got ×1.49 where it promised ×1.02 | S1 81.0 / S2 3.7 / S3 6.6 / S4 67.0 · quality 75.7% · score +53.2 |
| H5 | Same as H4, only the K table changes. New step model in `tools/spec_table.py`: the KV cache of each request is read once per step, whatever K is, so extra guesses cost less than H4 assumed. Table `[[1,16,3],[17,42,2],[43,64,1],[65,512,0]]`: SD stays on at every load we have | S2: no change (SD speeds up writing words, not reading the documents, and S2 mostly reads); S1: goes up (K 1 → 2); S3: stays the same (K is 3 in both); S4: not sure | Confirmed. S2, S1 and S3 went as predicted; S4 ×1.22 → ×1.50, because SD no longer switches off at the peak (TPOT 140 → 101 ms). Clean Kaggle session: server ready in 630 s | S1 84.25 / S2 3.5 / S3 6.4 / S4 82.5 · quality 75.3% · score +58.7 |
| H6 | Long-prompt gate in front of vLLM (`server/gate.py`, `GATE_K=2`): at most 2 prompts longer than 10,000 characters inside vLLM at a time, the rest wait in order. Short prompts pass at once. Same request, same answer, only the moment changes | S2 better: an answer is no longer written while 10 other documents are being read, so it does not stretch to ~50 s. S1, S3, S4 unchanged (the gate never holds them) | Confirmed. S2 answer time after reading 50 s → 6 s (TPOT 853 → 100 ms), 40 of 64 documents in the 207 s limit instead of 35. The gate held exactly the 64 S2 documents and none of the 911 other requests. Clean session: ready in 720 s | S1 86.5 / S2 4.0 / S3 6.6 / S4 83.5 · quality 75.7% · score +67.0 |
| H7 | 8-bit weights (`JunHowie/Qwen3-8B-GPTQ-Int8`) instead of fp16, on top of H6 | Quality: slightly worse | Quality prediction not confirmed: no quality loss. 75.7% on 300 tasks (fp16: 75.7%), 76.0% on the 1000-task hidden set (fp16 in an earlier session: 76.0%). S3 ×3.00 → ×4.55 (TPOT 18 → 11 ms): with one user each step mostly reads the weights, and Int8 halves them. S1/S2/S4 unchanged: with 30+ requests reading the weights is no longer the main part of a step. KV cache 70,848 tokens (5 GiB set by hand). CPU mean 66%, p95 80%: not the limit. Ready in 330 s (vLLM already installed in that session) | S1 83.25 / S2 3.9 / S3 10.0 / S4 84.0 · quality 75.7% (hidden 76.0%) · score +78.2 |
| H8 | Long-prompt gate lets in the **shortest** waiting prompt first instead of the first one that came (`GATE_ORDER=sjf`, shortest-job-first). Idea seen in a public competitor repo (san777bit/soup-DevOps, H22); written here ourselves | (no prediction written before the run) | Confirmed. S2 ×1.18 → ×1.27: 42 of 64 documents inside the 207 s limit instead of 39; S1, S3, S4 unchanged. Quality 74.3% on 300 tasks vs 75.7% in H7 with the same model: run-to-run noise (4 CRUXEval tasks; the gate never holds the short quality requests). Ready in 120 s (same session, vLLM installed) | S1 83.5 / S2 4.2 / S3 10.0 / S4 84.0 · quality 74.3% · score +81.7; run 2 (fresh session): S1 82.25 / S2 4.2 / S3 9.8 / S4 82.5 · quality 75.7% · score +79.4 |
| H9 | Router keeps each dialog on the same GPU | Prefix cache hits in S1 | Dropped: only makes sense with two copies of the model (data parallel). With one tensor-parallel copy the prefix cache is already shared | |
| H10 | Tune vLLM limits (`--max-num-batched-tokens`, `--max-num-seqs`, memory) | Defaults are made for other GPUs; better batching | Partly done inside H3–H4: `--max-model-len 8192`, CUDA graphs up to 128 tokens, `--kv-cache-memory` | |
| H11 | Install vLLM from wheels in an attached Kaggle input instead of PyPI (`notebook/prepare_dataset.ipynb`, found by `serve.sh` under `/kaggle/input`) | Faster and more predictable start | Confirmed: offline install ~110 s instead of ~5 min. Kaggle mounts a notebook output at `/kaggle/input/notebooks/<user>/<notebook>/`, two levels deeper than our first search looked; fixed with a deeper search | (startup only) |
| H12 | Also load the model weights from that input | No HuggingFace download, even faster start | Rejected: loading the Int8 weights took 1202 s (20 min), ~20 s per layer, because the input is read over the network piece by piece. From local disk after a ~1 min HuggingFace download: 8 s. `serve.sh` now takes models from HuggingFace unless `OFFLINE_MODELS=1` | (startup only) |
| H13 | Always 3 guesses (fixed K=3, no K table), everything else as H8. The K table was fitted on fp16; a public run on the same Int8 model found fixed K=3 better | S1: no change in answer speed; S2: may change, maybe up; S3: no change (K is already 3 there); S4: may go up | Not confirmed: goodput almost unchanged, score +78.5 vs +81.7 for H8. S1 ×1.52 (H8 ×1.53), S2 ×1.27 (same), S3 ×4.36 (×4.55), S4 ×1.47 (×1.53). S3 has K=3 in both runs, so its −4% shows the run-to-run noise; the S4 difference is about the same size. Under load the 3rd guess was rarely accepted (per-position acceptance ~0.55 / 0.30 / 0.13, at worst 0.05; with few requests ~0.75 / 0.55 / 0.40), so it brings little. Prediction: S1 and S3 right, S2 and S4 wrong (no change). Kept the K table. Quality 75.0%. A first attempt in another session hung at the start of a scenario with no error in the notebook; the repeat ran cleanly | S1 83.0 / S2 4.2 / S3 9.6 / S4 81.0 · quality 75.0% · score +78.5 |
| H14 | Up to 8192 tokens per step (`--max-num-batched-tokens 8192`, default 2048), everything else as H8. vLLM warns in the H8 log that 2048 "may lead to suboptimal performance" with speculative decoding; a long S2 document is then read in several steps | S2: goodput may go up (not sure); S1, S3, S4: no prediction | Score +86.1 vs +81.7 for H8: S1 ×1.53 → ×1.59, S2 ×1.27 → ×1.30 (43 of 64 documents in time instead of 42), S3 ×4.55 (same), S4 ×1.53 → ×1.56. Each change is within the ~4% run-to-run noise, so we repeated it in a fresh session: +89.2 (S1 ×1.66, S2 ×1.30, S3 ×4.45, S4 ×1.62). Then H8 again in a fresh session: +79.4 (S1 ×1.51, S2 ×1.27, S3 ×4.45, S4 ×1.50). Two runs each: H8 +79.4 / +81.7, H14 +86.1 / +89.2, no overlap; it looked like about +7 points, mostly S1 and S4. A third H14 run (the saved Kaggle version, fresh session, same settings, no errors in the log) gave +78.6 (S1 ×1.50, S2 ×1.24, S3 ×4.55, S4 ×1.50), inside the H8 range. So partly confirmed: mean +84.6 vs +80.6, but the spread between runs (±5 points) is as large as the gain, and three runs are not enough to call it. H14 is never worse than H8, so we keep it. Fewer, larger steps mean less fixed cost per step (weights read, scheduling), and with speculative decoding the draft slots no longer squeeze the 2048-token budget. S2 gained only one document: reading the same documents is the same amount of work The vLLM warning is gone, no errors. Ready in 630 s from a fresh session | run 1: S1 86.75 / S2 4.3 / S3 10.0 / S4 86.0 · quality 75.0% · score +86.1; run 2: S1 90.25 / S2 4.3 / S3 9.8 / S4 89.0 · quality 75.0% · score +89.2; run 3 (saved version): S1 81.75 / S2 4.1 / S3 10.0 / S4 82.5 · quality 75.0% · score +78.6 |

## Bonus: Qwen3-30B-A3B

Same server and gate, `PRESET = "30b"` in the notebook (B3 is the submitted configuration): official GPTQ-Int4 weights, tensor parallel, EAGLE-3 head for 30B, served as `qwen3-30b-a3b`, scored against `kit/baseline_30b.json` (S1 73.75 / S2 2.7 / S3 11.0 / S4 82.5).
The kit's 30B baseline has no quality number yet; our runs use the same weights as the baseline and lossless speculative decoding, so their quality is a fair stand-in for the baseline's. B1 quality on the public 300 tasks: 79.3% (gsm8k 91%, cruxeval 82%, triviaqa 65%); a public run of the same weights without speculative decoding reported 78.3–80.3%. Start: ready 420 s after the start cell, KV cache 5.9 GiB per GPU.

| # | Hypothesis | Expectation (written before the run) | Result | Numbers (S1 / S2 / S3 / S4 good/min · quality · score) |
|---|---|---|---|---|
| B1 | The 8B recipe on 30B: EAGLE-3 with a fixed K=2, gate K=2 shortest first | Pass +20 | Confirmed, barely: +20.7. S2 ×1.63 (the gate helps even more than on 8B). S1/S4 almost at the baseline (×1.02, ×1.04): with 30+ requests checking 2 guesses is expensive for a mixture-of-experts model, since every guessed word can wake other experts. S3 only ×1.29: the 30B baseline is already fast (TPOT 10 ms, ~3B active parameters) | S1 75.5 / S2 4.4 / S3 14.2 / S4 85.5 · quality 79.3% (300 tasks) · score +20.7 |
| B2 | K by load for 30B: 3 guesses at ≤8 requests, 2 at 9–16, 1 above (`[[1,8,3],[9,16,2],[17,512,1]]`) | S1/S4 up, S2/S3 as B1 | Confirmed: +31.2. S1 ×1.02 → ×1.23, S4 ×1.04 → ×1.17, S2 the same (×1.63), S3 ×1.29 → ×1.25 (within noise). Under load the 2nd guess was almost never accepted (per-position acceptance 0.69 / 0.08), so checking it only cost time; one guess is enough there. With one user 3 guesses: acceptance 0.70 / 0.44 / 0.29, 2.44 words per step. GPUs 94% / 95%, CPU mean 70%, p95 81%. Ready in 285 s | S1 90.75 / S2 4.4 / S3 13.8 / S4 96.5 · quality 78.7% (300), 79.4% (1000-task hidden) · score +31.2 |
| B3 | B2 plus `--max-num-batched-tokens 8192` from H14, so the bonus runs the same final server as the main solution | Still above +20; maybe a small gain in S1/S4 as on 8B | Confirmed for the bonus: +30.3, about the same as B2 (+31.2). S1 ×1.22 (B2 ×1.23), S2 ×1.63 (same), S3 ×1.25 (same), S4 ×1.15 (×1.17). No gain on 30B, unlike 8B: B2 already runs only 1 guess per request under load, so the 2048 budget was not squeezed. KV cache 5.31 GiB per GPU instead of 5.9 (larger steps need more scratch memory). Quality 77.7% (300 tasks). This is the bonus configuration we submit | S1 89.75 / S2 4.4 / S3 13.8 / S4 95.0 · quality 77.7% · score +30.3 |

## Key findings

1. **Speed of each answer is what counts.** Clients wait for each answer, so faster answers = more answers per minute. In S1, S3 and S4 almost no request broke a speed limit; requests only failed when they had to wait in a queue (H3).
2. **Speculative decoding pays off where the GPU waits for memory.** With one user (S3) every step mostly reads the weights, so checking 3 guessed words costs almost nothing. With 30+ requests the GPU is busy, so fewer guesses (K) are better. A simple step-time model picks K for each load (`tools/spec_table.py`).
3. **Memory decides whether a speed-up survives load.** A separate draft model and CUDA graphs ate the KV cache, requests queued and S1/S4 collapsed (H3, first H4 start). Capping CUDA graphs and setting `--kv-cache-memory` gave the memory back.
4. **The step model was too pessimistic, and the reason was useful.** Reading each request's KV cache happens once per step, whatever K is. Splitting the per-request cost into two parts predicted that SD helps even at the S4 peak, and it did (H5).
5. **In S2 the problem was the order, not the speed.** vLLM already reads documents one by one, but every answer was written in steps shared with the next documents' reading. Letting only 2 long prompts in at a time made answers 8× faster (H6); letting the shortest in first put 3 more documents inside the deadline (H8).
6. **8-bit weights help only where reading the weights dominates.** Int8 gave S3 ×3.0 → ×4.55 and nothing in S1/S2/S4 (H7). The CPU is not the limit either (mean 66%, p95 80%).
7. **GPU utilisation (nvidia-smi) does not show speed.** It was ~100 % for both TP and PP, though PP was 30 % slower.
8. **Quality has ~±1 pp run-to-run noise.** The same 8B weights gave 74.3–75.7% on 300 tasks and 76.0% on 1000. With speculative decoding and varying batch sizes the numbers round slightly differently, and close calls can flip.
9. **Packages from an attached Kaggle input install fast; model weights from it load very slowly** (H11, H12).
10. **One run is not enough to compare close configs.** The same settings gave +79.4 and +81.7 (H8), and +86.1, +89.2 and +78.6 (H14): up to 10 points apart, ~10% in S1. Two runs of H14 looked like a clear win; the third fell inside the H8 range. A difference of a few points needs more runs than our GPU quota allowed.

## What did not work

- **H1, pipeline parallel:** ~30 % slower in all four scenarios; the two GPUs work on each answer one after the other.
- **H2, 4-bit AWQ:** fast, but S2 ×0.42 and only 0.9 pp above the quality pass mark on 1000 tasks.
- **H3, Qwen3-0.6B as draft:** S3 ×2.45, but the draft's KV cache left 1/3 of the memory, so S1/S4 queued (×0.54, ×0.46).
- **First H4 start:** crashed, 0.21 GiB left for KV cache; 3.2 GiB per GPU went to CUDA graphs.
- **Our first K table (H4):** switched SD off above 36 requests where it still helps; fixed in H5.
- **H12, weights from the Kaggle input:** 20 minutes to load, over the 15-minute start limit.
- **Our own bug:** `serve.sh` runs with `set -euo pipefail`, and the search for attached wheels (`ls … | head`) failed when nothing was attached, so the script exited silently with an empty log. Fixed with `|| true`, then replaced by `find`.

## Known limitations

- **Long chat prompts wait at the gate.** The gate treats any prompt longer than 10,000 characters as a long document and lets at most 2 of them into vLLM at once. In the public scenarios only the 64 S2 documents crossed that line (gate counter: 64 long, 983 short). If the final S1/S4 dialogs are longer (the spec says up to ~3000 tokens, about 12,000 characters), some of them will queue behind each other and their TTFT grows. We did not change the threshold without data to tune it on.
- **Start time depends on the wheels input.** With the wheels notebook attached the server was ready in 570–705 s in fresh sessions; without it vLLM installs from PyPI, which adds several minutes and comes close to the 15-minute limit.
- **The API endpoints the kit does not call** (`/v1/completions`, `/v1/models`, `/health`) are passed through the gate to vLLM unchanged; the notebook's cell 5 checks all of them, streaming and non-streaming, with `ignore_eos` and `include_usage`. On the final 8B server all 6 checks passed (`/health` 200, `/v1/models` lists `qwen3-8b`, `/v1/completions` and `/v1/chat/completions` return exactly `max_tokens` tokens in `usage`, both streamed in 17–18 chunks and not streamed).

## Third-party code and licences

| Component | Used for | Licence |
|---|---|---|
| [vLLM 0.34](https://github.com/vllm-project/vllm) | inference engine | Apache-2.0 |
| [aiohttp](https://github.com/aio-libs/aiohttp) | `server/gate.py` | Apache-2.0 |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | weight download in `serve.sh` | Apache-2.0 |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen/Qwen3-30B-A3B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4) | models | Apache-2.0 |
| [JunHowie/Qwen3-8B-GPTQ-Int8](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8) | 8-bit main model | Apache-2.0 |
| [RedHatAI/Qwen3-8B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), [RedHatAI/Qwen3-30B-A3B-speculator.eagle3](https://huggingface.co/RedHatAI/Qwen3-30B-A3B-speculator.eagle3) | EAGLE-3 drafts | Apache-2.0 |
| `kit/` | load generator, quality check, scoring | provided by the contest organisers |

The shortest-first order in the gate (H8) is an idea we saw in the public repo [san777bit/soup-DevOps](https://github.com/san777bit/soup-DevOps); the code is our own.
