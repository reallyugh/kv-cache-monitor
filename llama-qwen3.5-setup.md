# Local LLM: Qwen3.5-4B via llama.cpp

Setup notes for serving Qwen3.5-4B (Q4_K_M) locally on this machine.

## Environment

- **Machine:** Apple M2, 16 GB RAM (Metal acceleration enabled by default)
- **llama.cpp:** installed via Homebrew, build **9820** (build 7970 was too old —
  failed with `unknown model architecture: 'qwen35'`; `brew upgrade llama.cpp` fixed it)
- Binaries: `llama-server`, `llama-cli` in `/opt/homebrew/bin`

## Model

- **Repo:** [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
- **Quant:** `Q4_K_M`
- The official `Qwen/` org had no 3.5-4B GGUF at setup time; used Unsloth's.
- Qwen3.5 is multimodal, so an `mmproj` (vision projector) file comes along too.

Cached files (`~/Library/Caches/llama.cpp/`):

| File | Size |
|------|------|
| `unsloth_Qwen3.5-4B-GGUF_Qwen3.5-4B-Q4_K_M.gguf` | 2.6 GB |
| `unsloth_Qwen3.5-4B-GGUF_mmproj-F16.gguf` | 641 MB |

Model is cached, so subsequent starts are instant (no re-download).

## Start the server

```bash
llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 8192
```

- Web chat UI: <http://127.0.0.1:8080>
- OpenAI-compatible API: `http://127.0.0.1:8080/v1/chat/completions`
- Health check: `curl http://127.0.0.1:8080/health`

## Example API call

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Say hello in one line."}]
  }'
```

## VS Code GitHub Copilot (BYOK)

Copilot's "Bring Your Own Key" can use any OpenAI-compatible endpoint, so it can
talk to this local server — optionally through the `kvmon` proxy so Copilot's
traffic shows up in the cache monitor.

**Server requirements for Copilot agent mode:**

- Run with `--jinja` so Qwen3.5's template emits/parses OpenAI tool calls.
- Agent mode needs **tool calling + streaming** (both supported here).
- Use a large context — agent prompts + tool defs + file context overflow fast.
  Copilot's tool definitions alone can be ~20K tokens. A 32K window overflows
  (symptom: `Response contained no choices`); 64K gives real headroom.

Recommended start command (64K, text-only, tuned for a 16GB M2):

```bash
llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8088 \
  --ctx-size 65536 --parallel 1 --jinja \
  --no-mmproj --cache-ram 2048 \
  --metrics --slots --props
```

- `--ctx-size 65536` — 64K fits because Qwen3.5's hybrid attention makes the KV
  cache tiny (a full-context checkpoint is only ~50 MiB). RSS stays ~4.75 GB.
- `--no-mmproj` — drop the vision projector (~0.9 GB); Copilot is text-only.
- `--cache-ram 2048` — cap the prompt cache at 2 GB (default 8 GB) to bound RAM.
- `--parallel 1` — one slot owns the full 64K = cleanest prefix caching.
- Port `:8088` because `kvmon` runs the intercept on `:8080` (see KV-cache monitor
  section). If not using the proxy, run on `:8080` directly.

On a 16GB machine this is stable but tight (~0.8 GB free). If you hit memory
pressure: quantize KV with `--cache-type-k q8_0 --cache-type-v q8_0`, lower
`--cache-ram`, or close other apps.

**VS Code setup:**

1. Command Palette (`⇧⌘P`) → **`Chat: Manage Language Models`**
2. Provider: **Custom Endpoint** (older builds: **OpenAI Compatible**)
3. Fill in:

   | Field | Value |
   |-------|-------|
   | Base URL | `http://127.0.0.1:8081/v1`  (kvmon) or `:8080/v1` (direct) |
   | API Key | `local` (any placeholder; server is keyless) |
   | Model ID | `unsloth/Qwen3.5-4B-GGUF:Q4_K_M` |

4. Copilot Chat → model picker → select Qwen3.5-4B → use Ask or Agent mode.

**Set Copilot's own context window to match the server.** Copilot tracks a
*separate* context limit (shown in its Session Info panel, e.g. "29.0K / 35K").
If that cap is below the server's `--ctx-size`, Copilot truncates early and you
waste the headroom. In the model's advanced settings raise the **context window /
max input tokens** to ~64000 to match the 64K server. The Session Info panel also
shows where context goes — tool definitions are usually the biggest consumer
(~69%), so disabling unused MCP servers/tools frees far more room than anything
else.

**Caveats:**

- BYOK drives **chat/agent only**, *not* inline gray-text completions.
- Get the Model ID from `GET /v1/models` if unsure.
- Optional: set `--api-key <key>` on llama-server to make the key field meaningful.
- Two failure modes seen and fixed: streaming deadlock in an early `kvmon`
  (`ERR_INCOMPLETE_CHUNKED_ENCODING`) and 32K context overflow
  (`Response contained no choices`). See git history.

## Thinking mode (important)

Qwen3.5 has reasoning **on by default**. The chain-of-thought goes into a separate
`reasoning_content` field and can consume the entire `max_tokens` before any visible
answer appears (you'll see an empty `content` with `finish_reason: length`).

To get a direct answer, disable thinking per-request:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role":"user","content":"What is 2+2?"}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## KV-cache / prompt-cache monitor

`/metrics` and `/slots` are aggregate-only and too coarse for per-request prefix
analysis. The per-request `timings` block is the gold mine:

| field | meaning |
|-------|---------|
| `cache_n` | prompt tokens **reused from KV cache** (prefix / system-prompt cache hit) |
| `prompt_n` | prompt tokens actually evaluated (cache miss) |
| `predicted_per_token_ms` | **TPOT** (time per output token) |
| `predicted_per_second` | decode throughput (tok/s) |
| `prompt_per_second` | prefill throughput (tok/s) |

`prefix hit rate = cache_n / (cache_n + prompt_n)`. Also surfaced OpenAI-style in
`usage.prompt_tokens_details.cached_tokens`.

**Start llama-server with monitoring flags:**

```bash
llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8080 --ctx-size 8192 \
  --metrics --slots --props
```

**Run the monitoring proxy** (`kvmon.py`) and point your agent/client at it:

```bash
KVMON_NCTX=8192 python3 kvmon.py        # listens :8081 -> forwards :8080
```

Then send traffic to `http://127.0.0.1:8081` instead of `:8080`. kvmon forwards
transparently (streaming preserved) and records prefix-hit %, TPOT, KV high-water
per request. It enables `cache_prompt` automatically.

- Live per-request log: kvmon stdout
- `GET http://127.0.0.1:8081/kvmon/stats` — JSON aggregates + recent requests
- `GET http://127.0.0.1:8081/kvmon/reset` — clear counters

**Live dashboard** (`kvtop.py`), in a second terminal:

```bash
python3 kvtop.py                        # polls :8081, refreshes 1s
```

**Verified behavior** (shared 86-token system prompt across 3 calls):

```
prompt=104 cached=  0 hit[--------------------]  0.0%  TPOT=44.0ms   # cold
prompt=104 cached= 86 hit[#################---] 82.7%  TPOT=43.8ms   # warm
prompt=104 cached= 86 hit[#################---] 82.7%  TPOT=43.0ms   # warm
```

The 86-token system prompt is reused; only the differing user tokens recompute.

**Tuning notes for agentic prompt caching:**

- llama-server keeps a prefix cache per slot and picks the slot with the longest
  matching prefix, so repeated system prompts hit even with multiple slots.
- For single-stream agentic work, `--parallel 1` gives one slot the full context
  and the most predictable prefix reuse (4 slots split attention but not ctx here).
- Keep the cached prefix **byte-identical and at the front** (stable system prompt
  + tool defs first; put volatile content last) to maximize `cache_n`.

## Notes

- First server start does a one-time Metal shader compilation (~90s on M2).
  Subsequent starts are much faster.
- `--ctx-size 8192` is conservative; the model supports much longer context.
  Raise it (e.g. `32768`) if you need longer prompts and have RAM headroom.
- To enable vision, llama.cpp auto-loads the `mmproj` file from the same repo.
- HF login not required for this public repo (`hf auth login` only needed for
  gated models or to avoid rate limits).
