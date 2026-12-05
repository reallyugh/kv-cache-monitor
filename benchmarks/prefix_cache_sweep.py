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
import random

def main():
    p = argparse.ArgumentParser(description="Controlled token-prefix reuse sweep")
    p.add_argument("--base", default="http://127.0.0.1:8080")
    p.add_argument("--prompt-tokens", type=int, default=4096)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--targets", default="0,80,90,95")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--tolerance-pp", type=float, default=2.0)
    p.add_argument("--run-label", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    targets = [float(x) for x in a.targets.split(",")]
    if not targets or any(not 0<=t<=100 for t in targets) or min(a.prompt_tokens,a.output_tokens,a.reps)<1 or a.tolerance_pp<0:
        p.error("invalid sweep parameters")
    # Dedicated server, one slot, no concurrent external traffic. Raw token IDs
    # avoid text tokenization boundary shifts. Obtain safe ordinary text IDs.
    alphabet = sorted(set(tokenize(a.base, "apple orange pear lemon cherry plum grape blue green red brown silver gold yellow alpha beta gamma delta theta stone wood river cloud ocean mountain")))
    if len(alphabet)<4:
        raise RuntimeError("Insufficient ordinary token IDs")
    rng = random.Random(42)
    schedule = [(t,i) for t in targets for i in range(a.reps)]
    rng.shuffle(schedule)
    rows = []
    for target, rep in schedule:
        seed = [rng.choice(alphabet) for _ in range(a.prompt_tokens)]
        n = round(a.prompt_tokens*target/100)
        suffix = [rng.choice(alphabet) for _ in range(a.prompt_tokens-n)]
        if suffix:
            suffix[0] = next(x for x in alphabet if x != seed[n])
        probe = seed[:n]+suffix
        # Disable cache reuse for priming; server may still retain state.
        # Actual cache telemetry, not nominal prefix length, determines validity.
        complete(a.base, seed, 1, cache=False, slot=0)
        row = complete(a.base, probe, a.output_tokens, cache=(target!=0), slot=0)
        measured = row["hit_pct"]
        row.update(target_pct=target, rep=rep,
                   within_tolerance=measured is not None and abs(measured-target)<=a.tolerance_pp)
        rows.append(row)
    groups=[]
    for t in targets:
        all_rows=[r for r in rows if r["target_pct"]==t]
        accepted=[r for r in all_rows if r["within_tolerance"]]
        groups.append({"target_pct":t,"attempted":len(all_rows),"accepted":len(accepted),
                       "measured_hit_p50_pct":percentile([r["hit_pct"] for r in all_rows],.5),
                       "ttft_p50_ms":percentile([r["ttft_ms"] for r in accepted],.5),
                       "ttft_p95_ms":percentile([r["ttft_ms"] for r in accepted],.95),
                       "prefill_p50_ms":percentile([r["prefill_ms"] for r in accepted],.5),
                       "tpot_p50_ms":percentile([r["tpot_ms"] for r in accepted],.5),
                       "output_tps_p50":percentile([r["output_tokens"]/r["elapsed_s"] for r in accepted],.5)})
    metadata={k:v for k,v in vars(a).items() if k not in ("base","output")}
    with open(a.output,"w") as f:
        json.dump({"metadata":metadata,"groups":groups,"rows":rows},f,indent=2)
if __name__ == "__main__":
    main()
