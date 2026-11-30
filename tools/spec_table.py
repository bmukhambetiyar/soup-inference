#!/usr/bin/env python3
"""Print the vLLM `num_speculative_tokens_per_batch_size` table: how many words (K) to guess at each load (B).

Model of one decode step, in ms:
    step(B, K)    = W + c_kv*B + c_tok*B*(K+1)
    speedup(B, K) = L[K] * step(B, 0) / step(B, K)
W     = reading the weights (same for any B)
c_kv  = per request, paid once per step (reading its KV cache), does not grow with K
c_tok = per word checked in the step, grows with K
L[K]  = words per step with K guesses ("Mean acceptance length" in server.log)
For each B pick the K with the biggest speedup (K=0 if none beats 1.0),
but never more words per step than --max-step-tokens (the CUDA graph limit).

Defaults are fitted on our runs: fp16 tp2 baseline (B=1: 48 ms, B=30: 129 ms) and the
H4 S1 run (B=31, K=1: ~163 ms), L from the EAGLE-3 draft in H4.
H4 used the older one-part model: --c-kv 0 --c-tok 2.79 --L 1:1.69,2:2.24,3:2.69 --max-step-tokens 0.
"""
import argparse, json

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--W", type=float, default=45.2)
ap.add_argument("--c-kv", type=float, default=1.78)
ap.add_argument("--c-tok", type=float, default=1.01)
ap.add_argument("--L", default="1:1.8,2:2.25,3:2.55", help="K:accepted_length pairs")
ap.add_argument("--max-step-tokens", type=int, default=128, help="0 = no limit")
ap.add_argument("--max-bs", type=int, default=512)
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
L = {0: 1.0, **{int(k): float(v) for k, v in (p.split(":") for p in a.L.split(","))}}


def step(B, K):
    return a.W + a.c_kv * B + a.c_tok * B * (K + 1)


def speedup(B, K):
    return L[K] * step(B, 0) / step(B, K)


best = []
for B in range(1, a.max_bs + 1):
    ok = [K for K in L if not a.max_step_tokens or B * (K + 1) <= a.max_step_tokens or K == 0]
    best.append(max(ok, key=lambda K: speedup(B, K)))
    if a.verbose and B <= 64:
        print(f"B={B:3d}  " + "  ".join(f"K={k}:{speedup(B, k):.2f}" for k in L if k) + f"  -> K={best[-1]}")

table = []
for B, K in enumerate(best, start=1):
    if table and table[-1][2] == K:
        table[-1][1] = B
    else:
        table.append([B, B, K])
print(json.dumps(table, separators=(",", ":")))
