#!/usr/bin/env python3
"""Long-prompt gate in front of vLLM (OpenAI-compatible pass-through proxy).

Why: when many long documents arrive at once (S2), vLLM reads them one after another, but every decode
step of an already-read document is shared with the prefill of the next ones, so the short answers stretch
to ~50 s and almost all finish late. The gate lets at most GATE_K long requests into vLLM at a time (FIFO);
the rest wait here. Short requests (chat, single user) are never held.

A request is "long" if its prompt text is longer than GATE_CHARS characters (~4 chars per token).
Nothing about the request is changed: same body, same answer; only the moment it reaches vLLM.
"""
import asyncio, json, os
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector, ClientConnectorError

UPSTREAM = os.environ.get("GATE_UPSTREAM", "http://127.0.0.1:8001")
GATE_K = int(os.environ.get("GATE_K", "2"))
GATE_CHARS = int(os.environ.get("GATE_CHARS", "10000"))
PORT = int(os.environ.get("PORT", "8000"))

gate = asyncio.Semaphore(GATE_K)
stats = {"long": 0, "short": 0, "waiting": 0}


def prompt_chars(body: bytes) -> int:
    try:
        j = json.loads(body)
    except Exception:
        return 0
    if "messages" in j:
        total = 0
        for m in j["messages"]:
            c = m.get("content", "")
            total += len(c) if isinstance(c, str) else sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
        return total
    p = j.get("prompt", "")
    return len(p) if isinstance(p, str) else sum(len(x) for x in p if isinstance(x, str))


async def forward(request: web.Request, body: bytes) -> web.StreamResponse:
    sess: ClientSession = request.app["sess"]
    headers = {k: v for k, v in request.headers.items() if k.lower() in ("content-type", "authorization", "accept")}
    try:
        up_ctx = await sess.request(request.method, UPSTREAM + request.path_qs, data=body, headers=headers)
    except ClientConnectorError:  # vLLM is still starting: answer "not ready" quietly
        return web.Response(status=503, text="upstream not ready", headers={"Retry-After": "5"})
    async with up_ctx as up:
        resp = web.StreamResponse(status=up.status)
        for k in ("Content-Type", "Retry-After"):
            if k in up.headers:
                resp.headers[k] = up.headers[k]
        await resp.prepare(request)
        async for chunk in up.content.iter_any():  # pass tokens on as soon as they arrive
            await resp.write(chunk)
        await resp.write_eof()
        return resp


async def handle(request: web.Request) -> web.StreamResponse:
    body = await request.read()
    if request.method == "POST" and prompt_chars(body) > GATE_CHARS:
        stats["long"] += 1
        stats["waiting"] += 1
        async with gate:
            stats["waiting"] -= 1
            return await forward(request, body)
    stats["short"] += 1
    return await forward(request, body)


async def gate_stats(request):
    return web.json_response({**stats, "gate_k": GATE_K, "gate_chars": GATE_CHARS})


async def on_start(app):
    app["sess"] = ClientSession(connector=TCPConnector(limit=0), timeout=ClientTimeout(total=None))


async def on_stop(app):
    await app["sess"].close()


app = web.Application(client_max_size=64 * 1024 * 1024)
app.on_startup.append(on_start)
app.on_cleanup.append(on_stop)
app.router.add_get("/gate/stats", gate_stats)
app.router.add_route("*", "/{tail:.*}", handle)

if __name__ == "__main__":
    print(f"[gate] :{PORT} -> {UPSTREAM}, K={GATE_K}, long = prompt > {GATE_CHARS} chars", flush=True)
    web.run_app(app, host="0.0.0.0", port=PORT, access_log=None, print=None)
