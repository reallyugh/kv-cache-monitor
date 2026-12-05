#!/usr/bin/env python3
"""Synthetic llama.cpp benchmark helpers (standard library only)."""
import json
import os
import statistics
import time
import urllib.request

def request(base, path, payload, timeout=300):
    headers = {"Content-Type": "application/json"}
    if os.getenv("LLAMA_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLAMA_API_KEY"]
    req = urllib.request.Request(base.rstrip("/") + path,
                                 data=json.dumps(payload).encode(), headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)

def tokenize(base, text):
    with request(base, "/tokenize", {"content": text, "add_special": False}) as r:
        return json.load(r)["tokens"]

def complete(base, tokens, output, cache=True, slot=None):
    payload = {"prompt": tokens, "n_predict": output, "temperature": 0,
               "stream": True, "cache_prompt": cache, "ignore_eos": True,
               "timings_per_token": True}
    if slot is not None:
        payload["id_slot"] = slot
    start = time.perf_counter()
    first = None
    last = None
    timings = {}
    done = False
    with request(base, "/completion", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            obj = json.loads(raw)
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            if obj.get("content"):
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
            if obj.get("timings"):
                timings = obj["timings"]
            if obj.get("stop") is True:
                done = True
    end = time.perf_counter()
    if not done or not timings or first is None or not timings.get("predicted_n"):
        raise RuntimeError("Incomplete response or missing server timing metrics")
    cached, evaluated = timings.get("cache_n"), timings.get("prompt_n")
    total = cached + evaluated if cached is not None and evaluated is not None else None
    return {"ttft_ms": (first-start)*1000, "elapsed_s": end-start,
            "tpot_ms": timings.get("predicted_per_token_ms"),
            "output_tokens": timings["predicted_n"],
            "cached_tokens": cached, "evaluated_tokens": evaluated,
            "hit_pct": 100*cached/total if total else None,
            "prefill_ms": timings.get("prompt_ms"),
            "prompt_tokens_requested": len(tokens)}

def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    pos = (len(values)-1)*p
    lo = int(pos)
    hi = min(lo+1, len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(pos-lo)

import argparse
import concurrent.futures
import threading

def main():
    p = argparse.ArgumentParser(description="Closed-loop concurrent request waves")
    p.add_argument("--base", default="http://127.0.0.1:8080")
    p.add_argument("--concurrency", default="1,2,4,8,16")
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--waves", type=int, default=5)
    p.add_argument("--batch-size", type=int, required=True, help="Actual server --batch-size; metadata only")
    p.add_argument("--ubatch-size", type=int, required=True, help="Actual server --ubatch-size; metadata only")
    p.add_argument("--parallel", type=int, required=True, help="Actual server --parallel; metadata only")
    p.add_argument("--run-label", required=True, help="Model, quantization, hardware and build identifier")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    levels = [int(x) for x in a.concurrency.split(",")]
    if min(levels+[a.prompt_tokens,a.output_tokens,a.waves,a.batch_size,a.ubatch_size,a.parallel]) < 1:
        p.error("all numeric parameters must be positive")
    # Use raw token IDs to control prompt length. Cache disabled on every call.
    pool = tokenize(a.base, "The quick brown fox jumps over the lazy dog. "*(a.prompt_tokens+1))
    tokens = pool[:a.prompt_tokens]
    if len(tokens) != a.prompt_tokens:
        raise RuntimeError("Tokenizer did not supply enough tokens")
    complete(a.base, tokens, a.output_tokens, cache=False)  # untimed warmup
    groups = []
    for n in levels:
        rows = []
        elapsed = 0
        for wave in range(a.waves):
            gate = threading.Barrier(n+1)
            def worker():
                gate.wait(timeout=30)
                return complete(a.base, tokens, a.output_tokens, cache=False)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                futures = [ex.submit(worker) for _ in range(n)]
                start = time.perf_counter()
                gate.wait(timeout=30)
                for f in futures:
                    try:
                        rows.append({"wave": wave, **f.result()})
                    except Exception as e:
                        rows.append({"wave": wave, "error_type": type(e).__name__})
                elapsed += time.perf_counter()-start
        ok = [r for r in rows if "error_type" not in r]
        valid = [r for r in ok if r["tpot_ms"] is not None]
        groups.append({"concurrency": n, "successful": len(ok),
                       "failed": len(rows)-len(ok), "wall_s": elapsed,
                       "aggregate_output_tps": sum(r["output_tokens"] for r in ok)/elapsed,
                       "ttft_p50_ms": percentile([r["ttft_ms"] for r in ok], .5),
                       "ttft_p95_ms": percentile([r["ttft_ms"] for r in ok], .95),
                       "tpot_p50_ms": percentile([r["tpot_ms"] for r in valid], .5),
                       "tpot_p95_ms": percentile([r["tpot_ms"] for r in valid], .95),
                       "tpot_samples": len(valid), "rows": rows})
    eligible = [g for g in groups if not g["failed"] and g["tpot_samples"] == g["successful"] and g["tpot_p95_ms"] is not None]
    for g in groups:
        g["pareto_candidate_within_run"] = g in eligible and not any(
            h["aggregate_output_tps"] >= g["aggregate_output_tps"] and
            h["tpot_p95_ms"] <= g["tpot_p95_ms"] and
            (h["aggregate_output_tps"] > g["aggregate_output_tps"] or h["tpot_p95_ms"] < g["tpot_p95_ms"])
            for h in eligible)
    metadata = {k:v for k,v in vars(a).items() if k not in ("base","output")}
    with open(a.output, "w") as f:
        json.dump({"metadata": metadata, "groups": groups}, f, indent=2)
if __name__ == "__main__":
    main()
