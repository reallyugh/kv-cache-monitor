#!/usr/bin/env python3
"""kvmon - KV-cache / prompt-cache monitoring proxy for llama-server.

Point your agent / client at  http://127.0.0.1:8081  instead of :8080.
Every request is transparently forwarded to UPSTREAM; for chat/completion
calls kvmon records, per request:

  - prompt tokens (total context fed in)
  - cached tokens  = prefix reused from the KV cache (system-prompt caching!)
  - prefix hit %   = cached / prompt
  - TPOT (ms/tok)  = time per output token   (timings.predicted_per_token_ms)
  - decode tok/s, prefill tok/s
  - KV high-water  = tokens resident in the KV cache after the call

It also exposes its own endpoints:
  GET /kvmon/stats   -> JSON: rolling aggregates + recent requests
  GET /kvmon/reset   -> clears counters

Streaming is preserved (bytes are tee'd to the client live, then parsed).

Usage:
  python3 kvmon.py                  # defaults: listen :8081 -> upstream :8080
  KVMON_NCTX=8192 python3 kvmon.py  # set ctx for KV-utilization %
"""
import json, os, time, threading, urllib.request, urllib.error
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("KVMON_UPSTREAM", "http://127.0.0.1:8080")
LISTEN_HOST = os.environ.get("KVMON_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("KVMON_PORT", "8081"))
# Context window used for KV-utilisation %. Auto-discovered from the upstream
# server's /props (default_generation_settings.n_ctx) and refreshed periodically,
# so it self-corrects when llama-server is restarted with a different --ctx-size.
# Set KVMON_NCTX to pin a fixed value and disable auto-discovery.
_NCTX_OVERRIDE = os.environ.get("KVMON_NCTX")
_NCTX_FALLBACK = 8192
_n_ctx = int(_NCTX_OVERRIDE) if _NCTX_OVERRIDE else 0  # 0 = not yet discovered


def get_nctx():
    """Current context size for % math (override > discovered > fallback)."""
    return _n_ctx or _NCTX_FALLBACK


def _discover_nctx():
    """Fetch n_ctx from upstream /props. No-op if KVMON_NCTX pins a value."""
    global _n_ctx
    if _NCTX_OVERRIDE:
        return
    try:
        with urllib.request.urlopen(UPSTREAM + "/props", timeout=2) as r:
            d = json.load(r)
        n = (d.get("default_generation_settings") or {}).get("n_ctx")
        if n and int(n) != _n_ctx:
            _n_ctx = int(n)
            print(f"kvmon: discovered upstream n_ctx={_n_ctx}", flush=True)
    except Exception:
        pass


def _nctx_refresher():
    while True:
        time.sleep(60)
        _discover_nctx()
# When set, dump the tools[] of the next request carrying tools to this file
# (name + approx token cost), then stop. Diagnostic for context-bloat analysis.
CAPTURE = os.environ.get("KVMON_CAPTURE")
_captured = False


def _dump_tools(tools):
    global _captured
    if _captured or not CAPTURE:
        return
    rows = []
    for t in tools:
        fn = (t.get("function") or {}) if isinstance(t, dict) else {}
        name = fn.get("name", "?")
        chars = len(json.dumps(t))
        rows.append((chars, name))
    rows.sort(reverse=True)
    total = sum(c for c, _ in rows)
    with open(CAPTURE, "w") as f:
        f.write(f"tools: {len(rows)}   approx tokens: ~{total // 4} "
                f"({total} chars)\n\n")
        f.write(f"{'~tokens':>8}  {'chars':>6}  tool\n")
        for c, n in rows:
            f.write(f"{c // 4:>8}  {c:>6}  {n}\n")
    _captured = True

_lock = threading.Lock()
_history = deque(maxlen=1000)
_agg = {"reqs": 0, "prompt_tokens": 0, "cached_tokens": 0,
        "gen_tokens": 0, "tpot_ms_sum": 0.0, "tpot_n": 0, "kv_max": 0,
        "ttft_ms_sum": 0.0, "ttft_n": 0, "started": time.time()}


def _record(obj, ttft_ms=None):
    """Pull metrics out of a llama-server response object.

    ttft_ms is the proxy-observed wall-clock time to the first content token
    (None for non-streaming responses). prefill_ms below is the server-side
    prompt-evaluation time, which is the dominant component of TTFT.
    """
    t = obj.get("timings") or {}
    usage = obj.get("usage") or {}
    cache_n = t.get("cache_n")
    prompt_n = t.get("prompt_n")
    if cache_n is None and usage:
        cd = usage.get("prompt_tokens_details") or {}
        cache_n = cd.get("cached_tokens")
        if cache_n is not None:
            prompt_n = (usage.get("prompt_tokens") or 0) - cache_n
    if cache_n is None and prompt_n is None:
        return None
    cache_n = cache_n or 0
    prompt_n = prompt_n or 0
    total_prompt = cache_n + prompt_n
    gen_n = t.get("predicted_n") or usage.get("completion_tokens") or 0
    tpot = t.get("predicted_per_token_ms")
    dps = t.get("predicted_per_second")
    pps = t.get("prompt_per_second")
    prefill_ms = t.get("prompt_ms")
    hit = (cache_n / total_prompt * 100.0) if total_prompt else 0.0
    kv_now = total_prompt + gen_n
    rec = {
        "ts": time.time(),
        "prompt": total_prompt,
        "cached": cache_n,
        "hit_pct": round(hit, 1),
        "gen": gen_n,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms else None,
        "prefill_ms": round(prefill_ms, 1) if prefill_ms else None,
        "tpot_ms": round(tpot, 2) if tpot else None,
        "decode_tps": round(dps, 1) if dps else None,
        "prefill_tps": round(pps, 1) if pps else None,
        "kv_tokens": kv_now,
        "kv_pct": round(kv_now / get_nctx() * 100, 1),
    }
    with _lock:
        _history.append(rec)
        _agg["reqs"] += 1
        _agg["prompt_tokens"] += total_prompt
        _agg["cached_tokens"] += cache_n
        _agg["gen_tokens"] += gen_n
        if tpot:
            _agg["tpot_ms_sum"] += tpot
            _agg["tpot_n"] += 1
        if ttft_ms:
            _agg["ttft_ms_sum"] += ttft_ms
            _agg["ttft_n"] += 1
        _agg["kv_max"] = max(_agg["kv_max"], kv_now)
    return rec


def _parse(raw, ctype, ttft_ms=None):
    text = raw.decode("utf-8", "replace")
    objs = []
    if "text/event-stream" in (ctype or "") or text.lstrip().startswith("data:"):
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                p = line[5:].strip()
                if p and p != "[DONE]":
                    try:
                        objs.append(json.loads(p))
                    except Exception:
                        pass
    else:
        try:
            objs.append(json.loads(text))
        except Exception:
            return None
    for o in reversed(objs):
        if isinstance(o, dict) and (o.get("timings") or o.get("usage")):
            return _record(o, ttft_ms)
    return None


def _fmt(rec):
    ttft = f"{rec['ttft_ms']:>6.0f}ms" if rec.get("ttft_ms") else "   n/a"
    tpot = f"{rec['tpot_ms']:>6.2f}ms" if rec["tpot_ms"] else "   n/a"
    dps = f"{rec['decode_tps']:>5.1f}" if rec["decode_tps"] else "  n/a"
    bar_len = 20
    filled = int(round(rec["hit_pct"] / 100 * bar_len))
    bar = "#" * filled + "-" * (bar_len - filled)
    return (f"prompt={rec['prompt']:>5}  cached={rec['cached']:>5}  "
            f"hit[{bar}]{rec['hit_pct']:>5.1f}%  gen={rec['gen']:>4}  "
            f"TTFT={ttft}  TPOT={tpot}  {dps} tok/s  KV={rec['kv_tokens']:>5}"
            f"({rec['kv_pct']:>4.1f}%)")


def _stats():
    with _lock:
        a = dict(_agg)
        recent = list(_history)[-25:]
    pt, ct = a["prompt_tokens"], a["cached_tokens"]
    return {
        "upstream": UPSTREAM,
        "n_ctx": get_nctx(),
        "uptime_s": round(time.time() - a["started"], 1),
        "requests": a["reqs"],
        "prompt_tokens_total": pt,
        "cached_tokens_total": ct,
        "overall_hit_pct": round(ct / pt * 100, 1) if pt else 0.0,
        "gen_tokens_total": a["gen_tokens"],
        "avg_ttft_ms": round(a["ttft_ms_sum"] / a["ttft_n"], 1) if a["ttft_n"] else None,
        "avg_tpot_ms": round(a["tpot_ms_sum"] / a["tpot_n"], 2) if a["tpot_n"] else None,
        "kv_high_water_tokens": a["kv_max"],
        "kv_high_water_pct": round(a["kv_max"] / get_nctx() * 100, 1),
        "recent": recent,
    }


def _prometheus():
    """Expose kvmon metrics in Prometheus text exposition format."""
    with _lock:
        a = dict(_agg)
        last = _history[-1] if _history else None
    pt, ct = a["prompt_tokens"], a["cached_tokens"]
    avg_tpot = (a["tpot_ms_sum"] / a["tpot_n"]) if a["tpot_n"] else 0.0
    avg_ttft = (a["ttft_ms_sum"] / a["ttft_n"]) if a["ttft_n"] else 0.0
    lines = [
        "# HELP kvmon_requests_total Monitored chat/completion requests.",
        "# TYPE kvmon_requests_total counter",
        f"kvmon_requests_total {a['reqs']}",
        "# HELP kvmon_prompt_tokens_total Total prompt tokens (cached + evaluated).",
        "# TYPE kvmon_prompt_tokens_total counter",
        f"kvmon_prompt_tokens_total {pt}",
        "# HELP kvmon_cached_tokens_total Prompt tokens served from the KV prefix cache.",
        "# TYPE kvmon_cached_tokens_total counter",
        f"kvmon_cached_tokens_total {ct}",
        "# HELP kvmon_gen_tokens_total Total generated (decoded) tokens.",
        "# TYPE kvmon_gen_tokens_total counter",
        f"kvmon_gen_tokens_total {a['gen_tokens']}",
        "# HELP kvmon_prefix_hit_ratio Overall cached/prompt ratio (0-1).",
        "# TYPE kvmon_prefix_hit_ratio gauge",
        f"kvmon_prefix_hit_ratio {ct / pt if pt else 0.0}",
        "# HELP kvmon_avg_tpot_ms Average time per output token (ms).",
        "# TYPE kvmon_avg_tpot_ms gauge",
        f"kvmon_avg_tpot_ms {avg_tpot}",
        "# HELP kvmon_avg_ttft_ms Average time to first token (ms, proxy-observed).",
        "# TYPE kvmon_avg_ttft_ms gauge",
        f"kvmon_avg_ttft_ms {avg_ttft}",
        "# HELP kvmon_kv_high_water_tokens Peak KV cache occupancy (tokens).",
        "# TYPE kvmon_kv_high_water_tokens gauge",
        f"kvmon_kv_high_water_tokens {a['kv_max']}",
    ]
    if last:
        lines += [
            "# HELP kvmon_last_prefix_hit_ratio Prefix hit ratio of the last request (0-1).",
            "# TYPE kvmon_last_prefix_hit_ratio gauge",
            f"kvmon_last_prefix_hit_ratio {last['hit_pct'] / 100.0}",
            "# HELP kvmon_last_tpot_ms TPOT of the last request (ms).",
            "# TYPE kvmon_last_tpot_ms gauge",
            f"kvmon_last_tpot_ms {last['tpot_ms'] or 0.0}",
            "# HELP kvmon_last_ttft_ms TTFT of the last request (ms).",
            "# TYPE kvmon_last_ttft_ms gauge",
            f"kvmon_last_ttft_ms {last.get('ttft_ms') or 0.0}",
            "# HELP kvmon_last_kv_tokens KV occupancy after the last request (tokens).",
            "# TYPE kvmon_last_kv_tokens gauge",
            f"kvmon_last_kv_tokens {last['kv_tokens']}",
        ]
    return ("\n".join(lines) + "\n").encode()


HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host"}
MONITOR_SUFFIXES = ("/chat/completions", "/completions", "/completion")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        if self.path == "/kvmon/stats":
            return self._json(200, _stats())
        if self.path == "/kvmon/metrics":
            body = _prometheus()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            return self.wfile.write(body)
        if self.path == "/kvmon/reset":
            with _lock:
                _history.clear()
                _agg.update(reqs=0, prompt_tokens=0, cached_tokens=0,
                            gen_tokens=0, tpot_ms_sum=0.0, tpot_n=0,
                            ttft_ms_sum=0.0, ttft_n=0,
                            kv_max=0, started=time.time())
            return self._json(200, {"reset": True})

        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length else b""
        monitor = self.command == "POST" and any(
            self.path.endswith(s) for s in MONITOR_SUFFIXES)
        if monitor and body:
            try:
                o = json.loads(body)
                o.setdefault("cache_prompt", True)   # enable prefix reuse
                o["timings_per_token"] = True         # ensure timings returned
                if o.get("tools"):
                    _dump_tools(o["tools"])
                body = json.dumps(o).encode()
            except Exception:
                pass

        req = urllib.request.Request(
            UPSTREAM + self.path,
            data=body if self.command == "POST" else None,
            method=self.command)
        for k, v in self.headers.items():
            if k.lower() in HOP:
                continue
            req.add_header(k, v)
        if body:
            req.add_header("Content-Length", str(len(body)))
        # Force the upstream to close at end-of-response so our read loop sees
        # EOF instead of blocking on a kept-alive socket (the streaming deadlock
        # that surfaced as ERR_INCOMPLETE_CHUNKED_ENCODING in clients).
        req.add_header("Connection", "close")
        t0 = time.time()  # for TTFT (time to first content token)
        try:
            resp = urllib.request.urlopen(req)
        except urllib.error.HTTPError as e:
            resp = e
        except Exception as e:
            return self._json(502, {"kvmon_error": str(e)})

        self.send_response(getattr(resp, "status", 200))
        ctype = None
        for k, v in resp.headers.items():
            if k.lower() in HOP:
                continue
            if k.lower() == "content-type":
                ctype = v
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()

        # Stream line-by-line so each SSE event is flushed to the client live
        # (read(4096) would block until the buffer filled, stalling tokens and
        # deadlocking at end-of-stream). Iterating the response uses readline().
        buf = bytearray()
        ttft_ms = None
        for chunk in resp:
            # first chunk carrying a content delta = first token reached client
            if monitor and ttft_ms is None and b'"content"' in chunk:
                ttft_ms = (time.time() - t0) * 1000.0
            buf += chunk
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except Exception:
                break
        if monitor:
            rec = _parse(bytes(buf), ctype, ttft_ms)
            if rec:
                print(time.strftime("%H:%M:%S "), _fmt(rec), flush=True)

    do_GET = do_POST = _handle


def main():
    _discover_nctx()  # initial sync discovery before serving
    src = "pinned" if _NCTX_OVERRIDE else ("discovered" if _n_ctx else "fallback")
    threading.Thread(target=_nctx_refresher, daemon=True).start()
    print(f"kvmon: listening on http://{LISTEN_HOST}:{LISTEN_PORT} "
          f"-> {UPSTREAM}  (n_ctx={get_nctx()}, {src})", flush=True)
    print(f"kvmon: point your client at http://{LISTEN_HOST}:{LISTEN_PORT}; "
          f"stats at /kvmon/stats", flush=True)
    ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
