#!/usr/bin/env python3
"""chat.py - a tiny streaming chat client for a llama.cpp (OpenAI-compatible) server.

No dependencies (stdlib only). Streams tokens live, keeps conversation history.

Usage:
  python3 chat.py                       # interactive REPL
  python3 chat.py "one-shot question"   # send one message and exit
  KV_ENDPOINT=http://127.0.0.1:8088 python3 chat.py   # talk direct to llama-server

By default it hits http://127.0.0.1:8080 (the kvmon intercept port), so every
message also shows up in the KV-cache monitor.

REPL commands:
  /system <text>   set/replace the system prompt
  /think on|off    toggle Qwen3.5 reasoning (default off)
  /reset           clear conversation history
  /tokens          show last response's token timings
  /quit            exit
"""
import json, os, sys, urllib.request

ENDPOINT = os.environ.get("KV_ENDPOINT", "http://127.0.0.1:8080").rstrip("/")
URL = ENDPOINT + "/v1/chat/completions"
MODEL = os.environ.get("KV_MODEL", "unsloth/Qwen3.5-4B-GGUF:Q4_K_M")

messages = []
think = os.environ.get("KV_THINK", "0") == "1"
last_timings = None


def stream(user_text):
    """Send the conversation + new user turn, stream the reply, return it."""
    global last_timings
    messages.append({"role": "user", "content": user_text})
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": think},
        "timings_per_token": True,
    }
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    reply, reasoning_shown = [], False
    try:
        resp = urllib.request.urlopen(req)
    except Exception as e:
        print(f"\n[error contacting {URL}: {e}]")
        messages.pop()
        return None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except Exception:
            continue
        if chunk.get("timings"):
            last_timings = chunk["timings"]
        choices = chunk.get("choices") or [{}]
        delta = choices[0].get("delta", {})
        # show reasoning dimmed if thinking is on
        rc = delta.get("reasoning_content")
        if rc:
            if not reasoning_shown:
                sys.stdout.write("\x1b[2m")  # dim
                reasoning_shown = True
            sys.stdout.write(rc)
            sys.stdout.flush()
        tok = delta.get("content")
        if tok:
            if reasoning_shown:
                sys.stdout.write("\x1b[0m\n")  # reset dim, newline after thoughts
                reasoning_shown = False
            sys.stdout.write(tok)
            sys.stdout.flush()
            reply.append(tok)
    if reasoning_shown:
        sys.stdout.write("\x1b[0m")
    print()
    text = "".join(reply)
    messages.append({"role": "assistant", "content": text})
    return text


def show_tokens():
    if not last_timings:
        print("[no timings yet]")
        return
    t = last_timings
    print(f"[prompt {t.get('prompt_n')} tok ({t.get('cache_n', 0)} cached) | "
          f"gen {t.get('predicted_n')} tok | "
          f"TPOT {t.get('predicted_per_token_ms', 0):.1f} ms | "
          f"{t.get('predicted_per_second', 0):.1f} tok/s]")


def repl():
    global think, messages
    print(f"chat -> {URL}  (model: {MODEL})")
    print("Type a message, or /quit to exit. /system, /think, /reset, /tokens.\n")
    while True:
        try:
            user = input("\x1b[1myou>\x1b[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit", "/q"):
            break
        if user.startswith("/system"):
            sys_text = user[len("/system"):].strip()
            messages = [m for m in messages if m["role"] != "system"]
            if sys_text:
                messages.insert(0, {"role": "system", "content": sys_text})
                print(f"[system prompt set: {len(sys_text)} chars]")
            else:
                print("[system prompt cleared]")
            continue
        if user.startswith("/think"):
            arg = user[len("/think"):].strip().lower()
            think = arg in ("on", "1", "true", "yes")
            print(f"[thinking {'on' if think else 'off'}]")
            continue
        if user == "/reset":
            sysmsg = [m for m in messages if m["role"] == "system"]
            messages = sysmsg
            print("[history cleared]")
            continue
        if user == "/tokens":
            show_tokens()
            continue
        print("\x1b[36mbot>\x1b[0m ", end="", flush=True)
        stream(user)


def main():
    if len(sys.argv) > 1:                       # one-shot mode
        stream(" ".join(sys.argv[1:]))
    else:
        repl()


if __name__ == "__main__":
    main()
