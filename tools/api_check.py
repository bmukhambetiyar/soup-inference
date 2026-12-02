#!/usr/bin/env python3
"""API check (spec section 1): GET /health, GET /v1/models, POST /v1/completions and /v1/chat/completions,
streaming and non-streaming, with max_tokens, temperature, ignore_eos and stream_options.include_usage.
Prints PASS or FAIL per check and never exits with an error, so a notebook Run All goes on.

Usage: python tools/api_check.py --model qwen3-8b [--url http://localhost:8000] [--out api_check.json]
"""
import argparse
import json, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-8b")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--out", default="")
a = ap.parse_args()
SERVED_NAME, BASE, N = a.model, a.url, 32
def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.read().decode()
def stream_usage(text):
    chunks = [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    usage = [c["usage"] for c in chunks if c.get("usage")]
    return len(chunks), (usage[-1]["completion_tokens"] if usage else None)
common = dict(model=SERVED_NAME, max_tokens=N, temperature=0, ignore_eos=True)
msg = [{"role": "user", "content": "Say hello."}]
stream = dict(stream=True, stream_options={"include_usage": True})
def c_health():
    s, t = call("/health"); return s == 200, s
def c_models():
    s, t = call("/v1/models"); ids = [m["id"] for m in json.loads(t)["data"]]; return s == 200 and SERVED_NAME in ids, ids
def c_compl():
    s, t = call("/v1/completions", dict(common, prompt="The capital of France is"))
    u = json.loads(t)["usage"]["completion_tokens"]; return s == 200 and u == N, f"usage {u}"
def c_compl_stream():
    s, t = call("/v1/completions", dict(common, prompt="The capital of France is", **stream))
    n, u = stream_usage(t); return s == 200 and u == N and n > 2, f"{n} chunks, usage {u}"
def c_chat():
    s, t = call("/v1/chat/completions", dict(common, messages=msg))
    u = json.loads(t)["usage"]["completion_tokens"]; return s == 200 and u == N, f"usage {u}"
def c_chat_stream():
    s, t = call("/v1/chat/completions", dict(common, messages=msg, **stream))
    n, u = stream_usage(t); return s == 200 and u == N and n > 2, f"{n} chunks, usage {u}"
results = []
for name, fn in [("GET /health", c_health), ("GET /v1/models", c_models), ("POST /v1/completions", c_compl),
                 ("POST /v1/completions stream", c_compl_stream), ("POST /v1/chat/completions", c_chat),
                 ("POST /v1/chat/completions stream", c_chat_stream)]:
    try:
        ok, info = fn()
    except Exception as e:
        ok, info = False, repr(e)[:200]
    results.append({"check": name, "ok": ok, "info": str(info)})
    print(("PASS " if ok else "FAIL ") + name.ljust(36), info)
if a.out:
    json.dump(results, open(a.out, "w"), indent=1)
