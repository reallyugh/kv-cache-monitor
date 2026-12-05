# kv-cache-monitor

Small, dependency-free tools for watching what the KV cache and prompt cache do
during local LLM inference with [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server`.

Built while learning local inference on Apple Silicon (Qwen3.5-4B, Q4_K_M, Metal).
The goal was to see, per request, how much of each prompt is reused from the cache
and what that does to latency — especially for agentic clients like GitHub Copilot,
whose tool definitions alone can be ~20K tokens.

## What's here

| Tool | What it does |
|---|---|
| `kvmon.py` | Transparent proxy in front of `llama-server`. Records per-request prefix-cache hit %, TTFT, TPOT, prefill/decode tok/s and KV-cache high-water mark. Streaming is preserved. Exposes `/kvmon/stats` (JSON), `/kvmon/metrics` (Prometheus) and `/kvmon/reset`. |
| `kvtop.py` | Live terminal dashboard for kvmon. |
| `prefill.py` | Live prefill/decode progress for a slot (processed vs. cached tokens, throughput, ETA) — useful when a large agent prompt takes a while to reach the first token. |
| `chat.py` | Minimal streaming chat client (REPL or one-shot). |
| `monitoring/` | Prometheus + Grafana via Docker Compose, with a provisioned kvmon dashboard. |
| `llama-qwen3.5-setup.md` | Full setup notes: server flags, 64K context for Copilot agent mode, thinking-mode handling, cache tuning, and failure modes hit along the way. |

All Python tools are standard library only (Python 3.9+).

## Quick start

```bash
# 1. Start llama-server with the monitoring endpoints enabled
llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8080 --ctx-size 8192 \
  --metrics --slots --props

# 2. Start the proxy (listens on :8081, forwards to :8080)
python3 kvmon.py

# 3. Watch it live in a second terminal
python3 kvtop.py

# 4. Send traffic through the proxy
KV_ENDPOINT=http://127.0.0.1:8081 python3 chat.py "Say hello in one line."
```

Point any OpenAI-compatible client at `http://127.0.0.1:8081/v1` to have its
requests measured.

kvmon settings (environment variables): `KVMON_UPSTREAM` (default
`http://127.0.0.1:8080`), `KVMON_HOST`, `KVMON_PORT` (default `8081`),
`KVMON_NCTX` (pins the context size; otherwise it is read from the server's
`/props`), and `KVMON_CAPTURE` (dumps a request's `tools[]` with the token cost of
each tool).

## How the numbers are computed

`llama-server` returns a `timings` block with every completion:

- `cache_n` — prompt tokens reused from the KV cache
- `prompt_n` — prompt tokens actually evaluated
- `predicted_per_token_ms` — time per output token (TPOT)

**Prefix hit rate = `cache_n / (cache_n + prompt_n)`.** TTFT is measured by kvmon
as the time until the first streamed content token reaches the client.

Example with a shared 86-token system prompt over three calls:

```
prompt=104 cached=  0 hit[--------------------]  0.0%  TPOT=44.0ms   # cold
prompt=104 cached= 86 hit[#################---] 82.7%  TPOT=43.8ms   # warm
prompt=104 cached= 86 hit[#################---] 82.7%  TPOT=43.0ms   # warm
```

## What I learned

- Keep the cached prefix **byte-identical and at the front**: stable system prompt
  and tool definitions first, changing content last.
- For single-stream agent work, `--parallel 1` gives one slot the whole context and
  the most predictable prefix reuse.
- Copilot agent mode overflows a 32K window (`Response contained no choices`); 64K
  works on a 16 GB machine because Qwen3.5's hybrid attention keeps the KV cache
  small.
- Tool definitions are usually the largest share of an agent's context, so trimming
  unused tools frees more room than anything else.

## Grafana dashboard

```bash
cd monitoring && docker compose up -d
```

Grafana runs at <http://localhost:3000> and Prometheus at <http://localhost:9090>.
This is for local use only: Grafana uses the default `admin` login and anonymous
admin access, so don't expose these ports.
