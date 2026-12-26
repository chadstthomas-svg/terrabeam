# Proxy in front of a server you already run

`terrabeam proxy --upstream <url>` puts terrabeam's proxy (engram library, memory, session ledger, tools, recording) in front
of an OpenAI-compatible server that is already running. terrabeam does not start, stop or check that server. Use it for
Ollama, LM Studio, vLLM, a llama.cpp server you started by hand, or a cloud API. It is the alternative to `terrabeam run`
with an engine, which starts the server itself.

## When to use it

| Use | Command |
|---|---|
| terrabeam should start the server | `terrabeam run <model> --engine <engine>` (see the engine guides) |
| a server is already running on this machine | `terrabeam proxy --upstream http://127.0.0.1:<port>` |
| a cloud or remote API | `terrabeam proxy --upstream https://<host>` (memory is off unless you allow it, see below) |

The proxy listens on `127.0.0.1:8090` by default, with `/v1` routes like `terrabeam run`:

```
http://127.0.0.1:8090/v1
```

Change the port with `--port`, and the address with `--host`.

## Upstreams

| Server | `--upstream` | Notes |
|---|---|---|
| Ollama | `http://127.0.0.1:11434` | its own API on 11434, OpenAI-compatible under `/v1` |
| LM Studio | `http://127.0.0.1:1234` | its local server |
| vLLM | `http://127.0.0.1:8000` | started by you; its own command and port |
| llama.cpp server | `http://127.0.0.1:<port>` | started by you with `llama-server --port <port>` |
| a cloud API | `https://<host>` | memory notes are off unless `--allow-remote-memory` |

The URL may have a trailing `/` or `/v1`; the proxy removes either. The help text shows the same examples.

## Behavior that matters

- **The model name is not rewritten.** Unlike `terrabeam run`, the proxy sets no served name. A client's `model` goes to the
  upstream as sent, so it must be a name the upstream lists on `GET /v1/models`.
- **No start-up check.** The proxy does not poll the upstream before it listens. A down or wrong upstream shows up on the
  first request, not at start.
- **Memory is off for remote upstreams.** Memory notes are personal. A cloud API would receive them inside the prompt, so
  `--memory session` or `long-term` is turned off unless the upstream is on this machine or a private network. The message:

  ```
  terrabeam: memory is OFF for this proxy: <url> is not on this machine or a private network, and memory notes are personal.
    Pass --allow-remote-memory to send them anyway.
  ```

- **Library passages always go to the upstream**; they are public. Only memory notes need `--allow-remote-memory`.
- **Private upstreams** (memory allowed without the flag): loopback addresses, private and link-local IPv4 and IPv6 (including
  the shared address range 100.64.0.0/10), IPv4 mapped addresses, single-label host names (`ollama`), `localhost`, and
  names ending in `.local`, `.lan`, `.internal`, `.home.arpa` or `.ts.net`. Any other name is remote.
- The proxy does not change the upstream's context window or its KV cache. Those belong to the upstream.
- Startup prints `terrabeam: ready at http://<addr>/v1 (OpenAI-compatible; proxy -> <upstream>)` with the engram, memory,
  library tool, reasoning and harness settings.

## Options that matter

| Option | Effect |
|---|---|
| `--upstream <url>` | required |
| `--port <n>` (default 8090), `--host <addr>` (default 127.0.0.1) | where the proxy listens |
| `--allow-remote-memory` | send memory notes to an upstream that is not private |
| `--memory off\|session\|long-term` | persistent memory (default off) |
| `--no-engram`, `--pack`, `--engram-root`, `--tables`, `--k` | the engram library |
| `--library-tool`, `--no-library-tool`, `--max-steps` (default 6) | the library tool loop |
| `--ledger off\|auto\|tool\|both` | session ledger (default: the manifest's setting, else off) |
| `--ledger-window <tokens>\|auto` | send only the recent part of a long conversation (default: all of it). `auto` sizes it from the running model, see below |
| `--record <dir>` | write every exchange to `<dir>/exchanges-<day>.jsonl`; local only |
| `--max-body-mb <n>` (default 256) | largest request body |
| `--no-mem-rerank` | do not re-rank memory with the cross-encoder |

Keep-reasoning is on for `run` and off for `proxy` by default (`--keep-reasoning` turns it on).

### A window sized from the model: `--ledger-window auto`

A fixed window that is smaller than the model's context drops messages the model could have kept, and every move of the window
makes the server read what is left again. With `auto` the proxy asks the server for its context size (`/props` on llama.cpp,
`max_model_len` in `/v1/models` on vLLM and SGLang), leaves room for the answer and the tool list, and measures long
conversations with llama.cpp's `/tokenize` instead of assuming 2 characters per token.

- While the conversation fits, it goes out untouched: each request only extends the previous one, so the prompt cache holds.
  Ledger excerpts are added only once something had to be dropped.
- When it no longer fits, one cut runs through the history and the current agent run together.
- If the server's GGUF file is on this machine, the proxy reads which layers keep every token (attention) and which keep only
  a running state (Mamba, gated delta nets). A running state cannot be taken back to an earlier point, so for those models the
  window moves by half its size instead of a quarter: rarer re-reads, with a shorter history right after each move. Expert
  layers keep nothing per token and do not matter here.

The log shows `window=auto` while everything is sent and `window=auto-cut` after that. `X-Ledger-Window` still overrides it per
request. A server that reports no context size gets the whole history, and the proxy says so once.

## Commands

```sh
terrabeam proxy --upstream http://127.0.0.1:11434                       # Ollama
terrabeam proxy --upstream http://127.0.0.1:1234 --memory session       # LM Studio; memory allowed (local)
terrabeam proxy --upstream http://127.0.0.1:8000 --port 8091            # vLLM, proxy on another port
terrabeam proxy --upstream https://api.example.com --allow-remote-memory   # a cloud API; memory notes leave the machine
curl http://127.0.0.1:8090/v1/models                                    # the models the upstream lists, through the proxy
```

`api.example.com` is a placeholder. Use the real host of the API you run.

## Debugging (for agents)

First confirm the upstream answers: `curl <upstream>/v1/models`. If that fails, the proxy cannot help; start or fix the server.

1. **Symptom:** requests fail with an upstream connection error; the proxy printed nothing wrong at start.
   **Check:** `curl <upstream>/v1/models`. Compare the port with the server's own log or `ss -ltnp`.
   **Cause:** the proxy does not check the upstream at start, so a stopped server only shows on the first request.
   **Fix:** start the server, then send the request again.

2. **Symptom:** `terrabeam: memory is OFF for this proxy: <url> is not on this machine or a private network ...`.
   **Cause:** expected for a remote upstream with memory on. The notes would go into prompts on that server.
   **Fix:** keep it off; or, if you accept the notes going there, add `--allow-remote-memory`.

3. **Symptom:** the upstream returns an error about the model name a client sent.
   **Check:** `curl http://127.0.0.1:8090/v1/models` lists what the upstream has. The proxy does not change the name.
   **Fix:** send the name the upstream lists, for example `llama3.2:latest` for Ollama (use the name your server shows).

4. **Symptom:** the proxy exits at start with `bind 127.0.0.1:8090` followed by the OS error (port in use).
   **Check:** `ss -ltnp | grep 8090`.
   **Fix:** choose another port with `--port`, or stop the process that holds it.

5. **Symptom:** the upstream is a server on another machine and the proxy says memory is off, but you expected it on.
   **Check:** the upstream's host name: a dotted public name or an address outside the private ranges counts as remote.
   **Fix:** use the local name or address of the machine on your network (a single-label host name, or a `.lan` or
   `.internal` name, counts as private), or add `--allow-remote-memory` if you accept it.

6. **Symptom:** a long conversation is cut off by the upstream, though the context you expected is larger.
   **Cause:** the proxy does not set or change the upstream's context. The window is the upstream's own setting.
   **Fix:** set the context in the upstream, then restart the proxy if needed. `terrabeam run` with an engine sets it for you.

7. **Symptom:** the ledger does not run on a long conversation.
   **Check:** `--ledger` (the default is the manifest's setting, else off) and `--ledger-min-chars` (default 8192 characters).
   **Fix:** pass `--ledger auto`, or lower `--ledger-min-chars` for shorter conversations.

8. **Symptom:** the proxy answers, but the upstream's reply has no engram passages.
   **Check:** `curl "http://127.0.0.1:8090/engram/search?q=<question>"` (the debug endpoint) lists what the library finds.
   **Fix:** check `--no-engram` is not set, and the `--tables` and `--pack` you passed exist.

## Status

- **Tested:** the proxy is the part of `terrabeam run` that every engine guide uses, tested with the engines in those guides.
  Pointing it at a server you started by hand (Ollama, LM Studio, vLLM) is the same code path, but it is not listed as a
  separate test in the record.
- The Ollama, LM Studio and vLLM addresses above are the defaults of those servers, as the `--upstream` help text gives them.
