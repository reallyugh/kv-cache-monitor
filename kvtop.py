#!/usr/bin/env python3
"""kvtop - live dashboard for kvmon. Polls /kvmon/stats and refreshes.

Usage:  python3 kvtop.py            # polls http://127.0.0.1:8081
        python3 kvtop.py 8081 1.0   # port, refresh seconds
"""
import json, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
URL = f"http://127.0.0.1:{PORT}/kvmon/stats"


def bar(pct, n=24):
    pct = max(0.0, min(100.0, pct or 0.0))
    f = int(round(pct / 100 * n))
    return "[" + "#" * f + "-" * (n - f) + "]"


def main():
    while True:
        try:
            with urllib.request.urlopen(URL, timeout=2) as r:
                s = json.load(r)
        except Exception as e:
            sys.stdout.write("\x1b[2J\x1b[H")
            print(f"kvtop: waiting for kvmon at {URL} ... ({e})")
            time.sleep(INTERVAL)
            continue

        sys.stdout.write("\x1b[2J\x1b[H")  # clear + home
        print("=" * 78)
        print(f" kvmon  ->  {s['upstream']}      n_ctx={s['n_ctx']}      "
              f"uptime={s['uptime_s']}s")
        print("=" * 78)
        print(f" requests        : {s['requests']}")
        print(f" prompt tokens   : {s['prompt_tokens_total']:>8}   "
              f"cached: {s['cached_tokens_total']:>8}")
        print(f" prefix hit rate : {bar(s['overall_hit_pct'])} "
              f"{s['overall_hit_pct']:.1f}%")
        print(f" gen tokens      : {s['gen_tokens_total']:>8}")
        ttft = s.get('avg_ttft_ms')
        print(f" avg TTFT        : {ttft:.1f} ms" if ttft
              else " avg TTFT        : n/a")
        avg = s['avg_tpot_ms']
        print(f" avg TPOT        : {avg:.2f} ms/tok"
              f"   ({1000/avg:.1f} tok/s)" if avg else " avg TPOT        : n/a")
        print(f" KV high-water   : {bar(s['kv_high_water_pct'])} "
              f"{s['kv_high_water_tokens']} tok ({s['kv_high_water_pct']:.1f}%)")
        print("-" * 78)
        print(" recent requests (newest last)")
        print(f" {'time':>8} {'prompt':>7} {'cached':>7} {'hit%':>6} "
              f"{'gen':>5} {'TTFT':>8} {'TPOT':>8} {'tok/s':>7} {'KV':>7}")
        for r in s["recent"][-12:]:
            ts = time.strftime("%H:%M:%S", time.localtime(r["ts"]))
            ttft = f"{r['ttft_ms']:.0f}" if r.get("ttft_ms") else "n/a"
            tpot = f"{r['tpot_ms']:.2f}" if r["tpot_ms"] else "n/a"
            tps = f"{r['decode_tps']:.1f}" if r["decode_tps"] else "n/a"
            print(f" {ts:>8} {r['prompt']:>7} {r['cached']:>7} "
                  f"{r['hit_pct']:>5.1f}% {r['gen']:>5} {ttft:>8} {tpot:>8} "
                  f"{tps:>7} {r['kv_tokens']:>7}")
        print("=" * 78)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
