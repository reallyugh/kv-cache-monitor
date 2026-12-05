# Concurrency vs TPOT and throughput

Run on an isolated llama-server with the same model, quantization, context budget per slot, GPU offload, sampling and output length across configurations. Restart the server between batch configurations; record the exact command, build and hardware separately. Example matrix: --batch-size 256/512/1024/2048, --ubatch-size 128/256/512 (never larger than batch), --parallel 1/4/8/16. Keep aggregate context large enough for all slots. Batch size is the logical token budget, not client concurrency; microbatch and active slots are distinct.

Example (server already running with matching settings):
```sh
python3 benchmarks/concurrency_sweep.py --batch-size 512 --ubatch-size 128 --parallel 4 --concurrency 1,2,4,8,16 --waves 10 --run-label model-quant-hardware-build --output sweep-b512-u128-p4.json
```

Use a dedicated endpoint (direct server preferred; proxy overhead is a separate experiment). The runner uses native /tokenize and streaming /completion with cache_prompt=false, synthetic token IDs, fixed output budget and synchronized closed-loop waves. It records actual output counts, client-observed TTFT, server-reported TPOT, wall-clock aggregate output throughput, failure counts and p50/p95 per-request metrics. Concurrency above available slots measures queueing too. A Pareto candidate maximizes throughput while minimizing p95 TPOT within a run; compare across files only under matched conditions. Exclude failures and missing measurements; check actual output lengths and cache counters. For tail estimates increase waves, repeat runs and randomize configuration order. Do not confuse per-request average TPOT with token-level interarrival p95. No GPU results have been collected or validated by this change.
