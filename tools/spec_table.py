#!/usr/bin/env python3
"""Print the vLLM `num_speculative_tokens_per_batch_size` table: how many words (K) to guess at each load (B).

Model of one decode step (measured on the fp16 tp2 baseline, see README):
    step_time(B, K) = W + c * B * (K + 1)
    speedup(B, K)   = L[K] * (W + c*B) / (W + c*B*(K+1))
W = time to read the weights (same for any B), c = extra time per request,
L[K] = words per step with K guesses ("Mean acceptance length" in server.log).
For each B pick the K with the biggest speedup; K = 0 (no guessing) if no K beats 1.0.
"""
import argparse, json

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--W", type=float, default=45.2, help="ms, weight reading per step")
ap.add_argument("--c", type=float, default=2.79, help="ms, extra work per request per step")
ap.add_argument("--L", default="1:1.69,2:2.24,3:2.69", help="K:accepted_length pairs")
ap.add_argument("--max-bs", type=int, default=512)
ap.add_argument("--verbose", action="store_true", help="also print the speedup for every B")
a = ap.parse_args()
L = {int(k): float(v) for k, v in (p.split(":") for p in a.L.split(","))}


def speedup(B, K):
    return L[K] * (a.W + a.c * B) / (a.W + a.c * B * (K + 1))


best = []
for B in range(1, a.max_bs + 1):
    K, s = max(((K, speedup(B, K)) for K in L), key=lambda x: x[1])
    best.append(K if s > 1.0 else 0)
    if a.verbose and B <= 64:
        print(f"B={B:3d}  " + "  ".join(f"K={k}:{speedup(B, k):.2f}" for k in L) + f"  -> K={best[-1]}")

table = []  # merge runs of equal K into [from, to, K]
for B, K in enumerate(best, start=1):
    if table and table[-1][2] == K:
        table[-1][1] = B
    else:
        table.append([B, B, K])
print(json.dumps(table, separators=(",", ":")))
