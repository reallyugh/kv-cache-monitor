# Cold vs warm prefix cache

Run an isolated llama-server with --parallel 1, sufficient context and prefix caching enabled. Use native /tokenize and /completion. Record model, quantization, build, hardware and cache settings. The experiment randomizes a fixed-length synthetic token sequence, primes one slot, then probes with an exact shared prefix and deliberately changed suffix. The 0% control disables prompt reuse; it is cache-disabled rather than a full cold process start. We recommend repeating the control with freshly erased slots or a restarted server for a true cold-cache comparison.

```sh
python3 benchmarks/prefix_cache_sweep.py --targets 0,80,90,95 --prompt-tokens 4096 --output-tokens 128 --reps 20 --tolerance-pp 2 --run-label model-quant-hardware-build --output prefix-sweep.json
```

Target percentages refer to prompt-token reuse, not fraction of requests hitting cache. Actual cache_n/(cache_n+prompt_n) is authoritative; targets are not measurements. A trial outside tolerance is retained but excluded from latency summaries. Missing cache counters produce no accepted trial. Hybrid/recurrent models, cache checkpoints, slot behavior and special tokens can prevent achieving the requested overlap. Report acceptance counts and measured hit distributions, TTFT, prefill duration, TPOT and end-to-end output tokens/s. Keep output lengths, prompt length, sampling, server configuration and thermal conditions fixed. Do not infer decode acceleration from prefill savings. No GPU results have been collected or validated by this change.
