#!/usr/bin/env python3
"""Long-prompt gate in front of vLLM (OpenAI-compatible pass-through proxy).

Why: when many long documents arrive at once (S2), vLLM reads them one after another, but every decode
step of an already-read document is shared with the prefill of the next ones, so the short answers stretch
to ~50 s and almost all finish late. The gate lets at most GATE_K long requests into vLLM at a time;
the rest wait here. Short requests (chat, single user) are never held.

Order of the waiting long requests (GATE_ORDER):
  fifo - first come, first served;
  sjf  - shortest prompt first. Every S2 answer has the same 207 s deadline, and a short document is read
         faster, so serving short ones first gets more documents inside the deadline.
         (Classic shortest-job-first scheduling; we saw it used in a public competitor repo, written here ourselves.)

A request is "long" if its prompt text is longer than GATE_CHARS characters (~4 chars per token).
Nothing about the request is changed: same body, same answer; only the moment it reaches vLLM.
"""
import asyncio, heapq, itertools, json, os
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector, ClientConnectorError

UPSTREAM = os.environ.get("GATE_UPSTREAM", "http://127.0.0.1:8001")
GATE_K = int(os.environ.get("GATE_K", "2"))
GATE_CHARS = int(os.environ.get("GATE_CHARS", "10000"))
GATE_ORDER = os.environ.get("GATE_ORDER", "fifo")
PORT = int(os.environ.get("PORT", "8000"))


class Gate:
    """At most `slots` holders at once; waiters are woken smallest key first."""

    def __init__(self, slots: int):
        self.free, self.heap, self.seq = slots, [], itertools.count()

    async def acquire(self, key: float):
        if self.free > 0 and not self.heap:
            self.free -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self.heap, (key, next(self.seq), fut))
        try:
            await fut                      # the slot is handed over by release()
        except asyncio.CancelledError:     # client went away while waiting
            if fut.done() and not fut.cancelled():
                self.release()             # we were given a slot just before cancelling: pass it on
            raise

    def release(self):
        while self.heap:
            _, _, fut = heapq.heappop(self.heap)
            if not fut.done():
                fut.set_result(None)
                return
        self.free += 1


gate = Gate(GATE_K)
seq = itertools.count()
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
        try:
            await resp.prepare(request)
            async for chunk in up.content.iter_any():  # pass tokens on as soon as they arrive
                await resp.write(chunk)
            await resp.write_eof()
        except ConnectionResetError:  # the client went away (e.g. its timeout); vLLM stops when we close
            pass
        return resp


async def handle(request: web.Request) -> web.StreamResponse:
    body = await request.read()
    n = prompt_chars(body) if request.method == "POST" else 0
    if n > GATE_CHARS:
        stats["long"] += 1
        stats["waiting"] += 1
        try:
            await gate.acquire(n if GATE_ORDER == "sjf" else next(seq))
        finally:
            stats["waiting"] -= 1
        try:
            return await forward(request, body)
        finally:
            gate.release()
    stats["short"] += 1
    return await forward(request, body)


async def gate_stats(request):
    return web.json_response({**stats, "gate_k": GATE_K, "gate_chars": GATE_CHARS, "gate_order": GATE_ORDER})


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
    print(f"[gate] :{PORT} -> {UPSTREAM}, K={GATE_K}, order={GATE_ORDER}, long = prompt > {GATE_CHARS} chars", flush=True)
    web.run_app(app, host="0.0.0.0", port=PORT, access_log=None, print=None)
