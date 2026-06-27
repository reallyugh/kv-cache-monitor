#!/usr/bin/env python3
"""prefill.py - live prefill/decode progress for a llama-server slot.

Large agent prompts can take minutes to prefill before the first token. This
polls /slots and shows how much of the prompt is processed, how much is left,
the current throughput, and an ETA - so you're not staring at a blank window.

Phases (from /slots):
  total prompt   = n_prompt_tokens
  reused (cache) = n_prompt_tokens_cache      (skipped, already in KV)
  prefill work   = total - cache
  processed      = n_prompt_tokens_processed  (climbs 0 -> work during prefill)
  once processed == work, the slot is DECODING (generating tokens).

Usage:
  python3 prefill.py                 # polls http://127.0.0.1:8088
  python3 prefill.py 127.0.0.1:8080  # via kvmon intercept
  python3 prefill.py 127.0.0.1:8088 0.3   # custom refresh seconds
"""
import json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8088"
if not BASE.startswith("http"):
    BASE = "http://" + BASE
INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
URL = BASE + "/slots"


def bar(p, n=44):
    p = max(0.0, min(100.0, p))
    f = int(round(p / 100 * n))
    return "[" + "#" * f + "." * (n - f) + "]"


def fmt_eta(sec):
    if sec is None:
        return "..."
    sec = int(sec)
    if sec >= 60:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec}s"


def main():
    prev = None  # (t, processed, total)
    while True:
        try:
            slots = json.load(urllib.request.urlopen(URL, timeout=2))
        except Exception as e:
            sys.stdout.write("\x1b[2J\x1b[H")
            print(f"prefill: waiting for {URL} ... ({e})")
            time.sleep(INTERVAL)
            continue

        s = next((x for x in slots if x.get("is_processing")), None)
        sys.stdout.write("\x1b[2J\x1b[H")
        print("=" * 64)
        print(f" prefill monitor  ->  {BASE}")
        print("=" * 64)
        if not s:
            print("  llama-server IDLE - no active request")
            print("=" * 64)
            prev = None
            time.sleep(INTERVAL)
            continue

        tot = s.get("n_prompt_tokens") or 0
        done = s.get("n_prompt_tokens_processed") or 0
        cache = s.get("n_prompt_tokens_cache") or 0
        work = max(tot - cache, 0)
        decoding = work > 0 and done >= work

        now = time.time()
        pf_rate = dec_rate = None
        if prev:
            dt = now - prev[0]
            if dt > 0:
                if not decoding:
                    d = done - prev[1]
                    if d > 0:
                        pf_rate = d / dt
                else:
                    d = tot - prev[2]
                    if d > 0:
                        dec_rate = d / dt
        prev = (now, done, tot)

        if not decoding:
            pct = (done / work * 100) if work else 100.0
            rem = work - done
            eta = fmt_eta(rem / pf_rate) if pf_rate else "..."
            print("  PHASE: PREFILL (processing prompt)")
            print(f"  {bar(pct)} {pct:5.1f}%")
            print(f"  processed : {done:>7} / {work:<7} tokens  (left {rem})")
            print(f"  reused    : {cache:>7} cached tokens (skipped)")
            print(f"  prompt    : {tot:>7} tokens total")
            print(f"  speed     : {pf_rate:.0f} tok/s" if pf_rate
                  else "  speed     : measuring...")
            print(f"  ETA 1st tok: {eta}")
        else:
            print("  PHASE: DECODING (prefill done, generating)")
            print(f"  {bar(100)} prefill 100.0%")
            print(f"  prompt    : {work} processed + {cache} cached")
            print(f"  speed     : {dec_rate:.1f} tok/s (decode)" if dec_rate
                  else "  speed     : measuring...")
        print("=" * 64)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
