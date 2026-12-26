<p align="center"><img src="assets/terrabeam-banner.png" alt="terrabeam: memory that never breaks the cache. Run any GGUF model with long-conversation memory, up to millions of tokens." width="100%"></p>

# terrabeam

**terrabeam** runs a language model on your own computer with the memory and structured data layer around it: a session &
evidence ledger that remembers conversations millions of tokens long without breaking the prompt cache, **BeamStore & TDP** for
zero-turn faceted search and verified semantic SQL over tables, **TurboTerraKV** tiered KV/disk offloading, and the
[Tablinum](https://huggingface.co/tablinum) knowledge library. Everything sits behind an ordinary OpenAI-style endpoint, so
it works with the apps you already use.

**[Quick start](#quick-start)** · [Long-conversation memory](#long-conversation-memory) · [BeamStore & TDP](#beamstore--tdp) · [Any model, any app](#any-model-any-app) · [Every machine](#every-machine) · [Guides](docs/guides/README.md) ·
[Staircase benchmark](bench/staircase) · [Site](https://chadstthomas-svg.github.io/terrabeam/) ·
[Results](https://huggingface.co/spaces/tablinum/memory-belongs-to-the-harness)

![0% to 100% recall at 2.9M tokens; a 128K model reaching 1M tokens; at most 313 new tokens per follow-up](assets/highlights.png)

| You want to | Run |
| :--- | :--- |
| Chat with a model, with memory and the library | `terrabeam run tablinum/Moon-Beam-2-8B-A1B-GGUF` |
| Give any GGUF model long-conversation memory | `terrabeam run unsloth/Qwen3-8B-GGUF --ledger auto` |
| Query Parquet warehouses & faceted shards via TDP | `terrabeam proxy --upstream http://127.0.0.1:8000 --sql-catalog ./manifest.toml --engram-v2 ./engram_v2 --sql-verify` |
| Add memory and the library to a server you already run | `terrabeam proxy --upstream http://127.0.0.1:8000` |
| Give a coding agent the library | `terrabeam mcp --pack agent` |
| Connect isolated swarm workers | [MCP setup, proxy headers and smoke test](examples/swarm/README.md) |
| Vote across swarm workers | [Blind ballots that flag answers to double-check](examples/swarm/README.md#vote-before-acting) |
| Get a voted answer in one call | [Several attempts at one question, compared for you](examples/swarm/README.md#vote-in-one-call) |
| Catch misread values | [Quoted values compared with the source records](examples/swarm/README.md#check-quoted-values) |
| Route a structured order review to Cowork or a swarm | [MCP setup and TDP receipt](examples/orders/README.md) |

## Quick start

**1. Install**

```sh
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh

# Windows (PowerShell; on Windows on ARM it installs the native arm64 build)
irm https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.ps1 | iex

# Android phones and tablets: in Termux
pkg install curl && curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh

# or from source (Rust 1.85+; on Linux older than glibc 2.38 add --no-default-features)
cargo install --git https://github.com/chadstthomas-svg/terrabeam terrabeam
```

**2. Run a model**

```sh
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF
```

That one command:
- picks the right quant for your GPU or CPU;
- downloads the model, the matching [llama.cpp](https://github.com/ggml-org/llama.cpp) build and the `lite` library pack;
- serves **http://127.0.0.1:8080/v1**.

Downloads are checked against their SHA256 and resume if interrupted. Later starts take seconds.

**3. Use it** with any OpenAI client:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What does PHP json_encode return when it fails?"}]}'
```

The response header `x-engram-sources` lists the passages the model was given.

## Any model, any app

| You have… | Run | Then point your app at |
|---|---|---|
| A Tablinum model | `terrabeam run tablinum/<model>-GGUF` | `http://127.0.0.1:8080/v1` |
| Any GGUF on Hugging Face | `terrabeam run unsloth/Qwen3-8B-GGUF` (or a local `.gguf`) | `http://127.0.0.1:8080/v1` |
| Ollama, LM Studio, vLLM, llama.cpp, a cloud API | `terrabeam proxy --upstream http://127.0.0.1:11434` | `http://127.0.0.1:8090/v1` |
| KoboldCpp, llamafile, MLX, mistral.rs, TensorRT-LLM, any server you can start | `terrabeam run <model> --engine koboldcpp`, or `--engine-cmd "<command>"` | `http://127.0.0.1:8080/v1` |
| Claude Code, Claude Desktop, Cursor, Cline, opencode | `terrabeam mcp` (an MCP tool: `search_library`) | see the guide |

Step-by-step setup for **Open WebUI**, **LM Studio**, **Ollama**, **Claude Code**, **Claude Desktop**, **Cursor**,
**Continue**, **Cline**, **opencode** and **Python** is in **[docs/harnesses.md](docs/harnesses.md)**.

## The fastest engine on your machine

`terrabeam run` serves a model with the engine that is fastest on your machine: **llama.cpp** (CUDA, Metal or CPU builds),
**llama.cpp on Vulkan** (AMD and Intel GPUs, and as an alternative on NVIDIA), **vLLM**, **SGLang**, or
**[xe-serve](https://github.com/SergiioB/xe-serve)** on Intel Arc Xe2 GPUs. terrabeam's proxy sits in
front of whichever one runs, so memory, the library and the ledger work the same on all of them, and each keeps follow-up
questions cached (llama.cpp's prompt cache, vLLM's prefix caching, SGLang's radix cache).

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B   # which engines can run it here, and why not the others
terrabeam bench unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B     # measure each one; run --engine auto then picks the fastest
terrabeam engines install sglang                                  # vLLM / SGLang in a private venv (uv or pip)
terrabeam engines install xe-serve                                # Intel Arc: builds xe-serve (needs the Level Zero packages)
terrabeam run unsloth/Qwen3-8B-GGUF --engine vllm --hf-repo Qwen/Qwen3-8B   # or choose one yourself
```

- **What runs where.** llama.cpp serves GGUF files, including quants small enough for a laptop. vLLM and SGLang serve the
  Hugging Face weights (a model's manifest names them, or `--hf-repo`) on NVIDIA GPUs from compute capability 7.0, when the
  weights and the context fit in VRAM. xe-serve serves XeBit checkpoints (a manifest's `engines` entry `"xe-serve"`, or
  `--hf-repo`) on Intel Arc Xe2 GPUs (B570, B580, Pro B50 / B60 / B65 / B70), two of them with tensor parallelism; on those
  GPUs it ranks above llama.cpp's Vulkan build. Looped models and adapters run on llama.cpp.
- **How it picks.** Measured speed when `terrabeam bench` has measured the model on this machine (saved in `engines.json`), else a
  rule of thumb. One user's decoding is bound by the bytes read per token, so the rule weighs weight size first: vLLM and SGLang
  lead when their weights are about as small as the GGUF (FP8, AWQ), llama.cpp leads against BF16 weights twice its file's size.
- **What `bench` measures.** A standard turn through the proxy (a fresh ~4K-token prompt, 256 tokens out, after a full-length
  warm-up), three times: prefill and decode speed, the turn's tokens per second (the ranking figure), and a follow-up's time to
  first token, which shows the prefix cache working.

| Model, GPU | Engine | Turn tok/s | Prefill tok/s | Decode tok/s | Follow-up first token |
|---|---|---|---|---|---|
| Qwen3-8B, one L40S 48 GB | llama.cpp CUDA (Q8_0, 8.7 GB) | **955** | 6,167 | 74.6 | 0.06 s |
| | SGLang (BF16, 16.4 GB) | 643 | 10,457 | 45.6 | 0.12 s |
| Qwen3-0.6B, one RTX A2000 12 GB | llama.cpp CUDA (Q8_0) | **2,109** | 8,870 | 183 | 0.05 s |
| | vLLM 0.34 (BF16) | 1,917 | 16,900 | 145 | 0.05 s |
| | llama.cpp Vulkan (Q8_0) | 1,659 | 5,030 | 162 | 0.05 s |

vLLM and SGLang prefill fastest; with BF16 weights twice the size of a Q8_0 file, one user's decoding is faster on llama.cpp.

### Other runtimes

terrabeam can also start another runtime and put its proxy in front of it, so memory, the library and the ledger work the
same there:

| `--engine` | Runtime | Weights | Tested |
|---|---|---|---|
| `koboldcpp` | [KoboldCpp](https://github.com/LostRuins/koboldcpp) | the GGUF | 1.126, CPU |
| `llamafile` | [llamafile](https://github.com/Mozilla-Ocho/llamafile) 0.10 | the GGUF | 0.10.7, CPU |
| `mlx` | Apple [MLX](https://github.com/ml-explore/mlx-lm) (`mlx_lm.server`) | MLX weights: the manifest's `engines.mlx`, or `--hf-repo` | |
| `mistralrs` | [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | the GGUF | |
| `trtllm` | NVIDIA [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) (`trtllm-serve`) | Hugging Face weights | |
| `ollama` | [Ollama](https://ollama.com) on its own port | the GGUF, imported into Ollama's store (a copy) | |
| `--engine-cmd "..."` | anything that serves the OpenAI API | any | llama.cpp builds |

```sh
terrabeam run unsloth/Qwen3-8B-GGUF --engine koboldcpp
terrabeam run unsloth/Qwen3-8B-GGUF --engine-cmd "CUDA_VISIBLE_DEVICES=1 /opt/ik_llama.cpp/llama-server -m {model} --port {port} -c {ctx}"
```

- **Placeholders:** `{model}` (the GGUF terrabeam downloaded), `{model_dir}`, `{model_file}`, `{hf}` (Hugging Face weights),
  `{port}` (where terrabeam expects the server), `{ctx}`, `{name}`. Words are split as a shell splits them; leading
  `NAME=value` words set the runtime's environment; arguments after `--` are appended. `--engine-cmd` with a preset replaces
  the preset's command line.
- **Model names:** runtimes that check the request's `model` (MLX, TensorRT-LLM, Ollama) get the name they expect;
  `--engine-model` sets it for your own command.
- terrabeam waits until the runtime answers `/health` or `/v1/models`, and stops it with everything it started.
  `terrabeam engines <model>` shows which runtimes are installed. A runtime that is already running: `terrabeam proxy`.

## Every machine

terrabeam reads the machine and fetches the llama.cpp build made for it, so the same command runs everywhere:

| Machine | What terrabeam runs |
|---|---|
| Linux or Windows, x64, NVIDIA | CUDA 13.4 / 13.5 / 12.8 build by driver version; Vulkan as an alternative |
| Linux or Windows, x64, AMD or Intel GPU | Vulkan build; Intel Arc Xe2 also xe-serve |
| Apple Silicon Mac | Metal build; 70% of the unified memory as GPU budget |
| NVIDIA DGX Spark (GB10), Grace, Jetson Thor | CUDA 13 arm64 build; the GPU shares system memory, so the model and its cache are planned against one pool |
| Jetson Orin (CUDA 12) | Vulkan arm64 build, then CPU |
| Windows on ARM (Snapdragon X) | native arm64 terrabeam; the Adreno GPU through OpenCL, else Vulkan, CUDA or CPU arm64 builds |
| Linux on Snapdragon | the Snapdragon build (Adreno OpenCL) when the KGSL driver is present, else Vulkan or CPU |
| Android phone or tablet (Termux) | Android arm64 build; on Qualcomm chips the Snapdragon build with Adreno OpenCL |
| Graviton, Ampere, Raspberry Pi 4 / 5, other 64-bit ARM | arm64 build (Vulkan when there is a GPU) |

A release without the exact build (a fork with fewer targets) falls back in order: other CUDA versions, Vulkan, CPU. iOS
apps cannot start other programs, so on iPhone and iPad terrabeam will come as a library inside an app (next).

Each machine and each engine has a guide with debugging steps written for agents helping someone set it up:
[docs/guides](docs/guides/README.md).

## VRAM, RAM, disk

When a model or a conversation does not fit the GPU, terrabeam moves the next thing one tier down instead of giving up. The
cache side of this is **TurboTerraKV**: caches down to 1 bit per value, the cache in system RAM, and conversations on disk
([guide](docs/guides/turboterrakv.md)).

| Tier | What moves there | How |
|---|---|---|
| System RAM | the KV cache, read in place by the GPU | automatic for models whose manifest has `kv_host` (Moon-Beam 3) |
| Disk | long conversations' caches, between turns and across restarts | `--kv-disk` |
| System RAM | a mixture-of-experts model's routed experts, when the model does not fit the GPU but its trunk does | automatic |
| Disk | the weights that do not fit RAM, read as the model runs | `--ssd` |

- **Low-bit caches.** `--kv` takes llama.cpp's cache types and TurboTerraKV's TurboQuant ones (`tbq4_0`, `tbq2_0`, `tbq1_0`;
  4.1 to 1.1 bits per value; `K:V` for different halves) from the
  [TurboTerraKV llama.cpp build](https://github.com/chadstthomas-svg/llama.cpp/tree/turboterrakv) (fast kernels for NVIDIA
  Turing or newer), which a model's manifest names; its `kv_auto` lists the ones fitting may pick, on NVIDIA machines. How
  well a model takes a low-bit cache depends on the model, so terrabeam picks them only for models that list them.
  Moon-Beam 3 (IQ1_S) on the Staircase benchmark at 1M tokens: `tbq4_0` 85% (91% with the ledger), sums 22 of 32, the same as
  `q4_0`; `tbq2_0` 81%, sums 13 of 32; `tbq1_0` copies the right numbers but adds them up wrong.
- **Cache in RAM.** With `kv_host`, the GPU keeps about 200 bytes per token and the cache stays in system memory: Moon-Beam 3
  holds 1M tokens of `tbq4_0` cache on a 12 GB RTX A2000 at 47 tokens/s, and 10M tokens of `tbq2_0` (`--ctx 10M --no-vision`)
  with 10,994 MiB of its VRAM in use.
- **Conversations on disk.** With `--kv-disk`, llama.cpp writes its cache to `<home>/kv` after each turn of more than
  `--kv-disk-min` tokens (8192), and terrabeam reads it back when the conversation returns after another one or after a
  restart. Moon-Beam 3, 77,700-token conversation, RTX A2000: first answer 110.8 s; back after another conversation 1.4 s
  (0.6 s to read 0.8 GB); after a restart 1.8 s. `--kv-disk-gb` caps the space (64 GB; the oldest go first).
- **Experts in RAM.** A mixture-of-experts model larger than the GPU runs with its trunk (attention, norms, shared experts)
  on the GPU and its routed experts in system RAM: the CPU runs them for each new token, and long prompts stream them to the
  GPU in 4096-token batches. terrabeam loads the experts rather than mapping them (llama.cpp then repacks them for its fast
  CPU kernels), binds the server's threads to the NUMA node with the most free memory and prefers memory there (with
  `numactl`), and steps the batch down when its compute buffer does not fit beside the cache. Flags after `--` win (`-ngl`, `-ncmoe`, `-t`, `-ub`,
  `-lm`). NemoChonk Nano 95B-A7B (53 GB GGUF) on a 12 GB RTX A2000 + one Xeon Gold 6248 socket, through terrabeam's proxy:

  | terrabeam | prefill, 4K prompt | decode, 1 conversation | decode, 4 at once (total) |
  |---|---:|---:|---:|
  | 0.7.4 (llama.cpp's own fit, mapped file) | 126 tok/s | 10.8 tok/s | 15.3 tok/s |
  | experts in RAM | **511 tok/s** | **22.9 tok/s** | **41.6 tok/s** |

- **Several conversations at once (llama.cpp only).** `--slots N` serves N conversations at once, each with its own `--ctx`
  (the cache holds N x ctx tokens), so the members of an agent team such as [pi-swarm](https://github.com/huggingface/pi-swarm) share one model. The total
  rises (NemoChonk Nano above: 23 tok/s alone, 37-42 tok/s in all with four short conversations), but each conversation
  gets only its share: with the experts in RAM, a four-member pi-swarm team at 24-64K context decoded about 7 tok/s per
  member, and finished less work than one agent given the whole model. Use slots to serve several people or light side
  roles, not to split one task across a team.
- **Weights on disk.** With `--ssd`, a model larger than RAM runs anyway: llama.cpp maps the file and reads what does not fit
  as it goes. terrabeam takes Q4_K_M unless `--quant` says otherwise, and says how many GB come from which disk (NVMe,
  persistent memory, SSD or hard disk; it warns on a hard disk). Mixture-of-experts models fare best: each token reads only
  its active experts.

## Long-conversation memory

A model that "forgets" what was said a million tokens ago usually has not lost the ability to read it: handed the right
passage, it answers. What fails is *finding* that passage in its own context. terrabeam's **session ledger** does the finding.
It indexes every turn of a conversation as it grows (and every sentence of a long pasted document), and adds the excerpts that
answer the question to the **last user turn only**. Every earlier token stays byte-identical, so `llama.cpp` keeps reusing its
prompt cache: a follow-up question on a 2.9M-token conversation processes a few hundred new tokens instead of re-reading it.

```sh
terrabeam run tablinum/Moon-Beam-2-8B-A1B-GGUF                         # the model's manifest turns the ledger on
terrabeam run unsloth/Qwen3-8B-GGUF --ledger auto                      # any GGUF model
terrabeam run unsloth/Qwen3-8B-GGUF --ledger auto --ledger-window 64K  # conversations far longer than the window
```

- **Fits your machine.** terrabeam picks the longest context that fits your GPU and RAM, and the KV cache type (f16 when it
  fits, else q8_0, or the manifest's `kv_auto` list; see [VRAM, RAM, disk](#vram-ram-disk)). Change it with `--ctx 128K|2M|3M|max`, `--quant`, `--kv`; `--save` remembers your choice for that model.
- **Sliding window.** `--ledger-window 64K` sends only the most recent 64K tokens plus excerpts drawn from the *whole* history;
  the window start moves in blocks, so the cache still holds between moves. With the ledger on, history in context adds little:
  a 128K model answers 100% of Staircase tasks at 1M tokens this way.
  `--ledger-window auto` sizes it from the running model instead: everything is sent, without excerpts, until the model's own
  context is full ([details](docs/guides/engines/proxy-existing-server.md)).
  A size in tokens is an estimate at 2 characters per token, so for ordinary text (about 4) the window starts cutting at roughly half
  the tokens its name says; dense text such as CSV comes closer. `--ledger-window-cpt 4` changes the estimate.
  History is dropped in whole user turns. When the cut lands inside an agent's run (one user message, then many tool calls),
  whole steps are dropped instead: the newest ones stay, tool calls stay with their results, and the message that started the
  run stays with a note describing the dropped steps. That message and the note come on top of the window (the message is
  shortened in the middle if it is over half the window), and the newest step of the latest run stays even if it is larger
  than the window. `--ledger-window 0` sends no history, only excerpts. The response header `x-terrabeam-window` reports how
  many history messages were sent.
  This window covers the history before the latest user message; `--ledger-run-window` separately limits the agent's work since
  that message and adds a note describing dropped steps. It defaults to the effective ledger window (off when that window is 0
  or absent) and can be disabled with `--ledger-run-window off` (or per request with `X-Ledger-Run-Window: off`).
- **Per request.** Header `X-Ledger: off` (or `"ledger": false`) turns it off; `X-Ledger-Window: 64K` sets the window;
  the response header `x-terrabeam-ledger` reports what was indexed and retrieved.
- **Tools.** `--ledger tool` gives the model a `recall_conversation` tool instead; `--ledger both` does both.
- **Evidence ledger (0.5).** Alongside the excerpts, the ledger keeps the conversation's *records*: rows of uploaded tables
  (re-uploaded reports replace older rows), `Key: value` terms of attached documents, org charts and process diagrams, and
  changes stated in passing ("the budget for M-2027215 was raised to $416,000", "we added a legal step after finance
  approval"). For each question it adds, ahead of the excerpts, the **current value** of what is asked with the turn it comes
  from and the values it replaced, and computes sums, differences and "top N by amount" rankings itself. Rule-based, on the
  CPU, incremental like the index. On by default; `--ledger-evidence off` or header `X-Ledger-Evidence: off` turns it off.
  On the **Enterprise Workbench** benchmark (six departments, 8K to 256K tokens, paired, `n = 432`):

  | Model | Without Evidence Ledger | **With Evidence Ledger** | Key category gains |
  |---|---:|---:|---|
  | Moon-Beam 2 (8B-A1B) | 65.0% *(excerpts alone)* | **89.6%** *(+24.6 pp)* | Calculations 19% → 92%; Deliverables 30% → 80%; Updates 64% → 90% |
  | Moon-Beam 3 (35B-A3B) | 91.2% *(model alone)* | **96.8%** *(+5.6 pp)* | Calculations 88.9% → 100.0%; Deliverables 88.6% → 97.1%; Updates 85.6% → 96.9% |
  | Ornith-1.5-9B (9B dense) | 81.3% *(model alone)* | **97.5%** *(+16.2 pp)* | Calculations 33.3% → 100.0%; Deliverables 80.0% → 100.0%; 0 refusals across all arms |

![Enterprise Workbench accuracy before and after the Terrabeam evidence ledger across Moon-Beam 2, Moon-Beam 3 and Ornith-1.5-9B](assets/workbench-evidence-ledger.png)

**Measured on [Staircase](bench/staircase)**, a business conversation that grows from 8K tokens to each model's maximum context,
with every task asked three ways on the same cached history: the model alone, through the ledger, and with the gold evidence
handed over. Handed the evidence, the models answer almost everything; alone, they lose track as the conversation grows; the
ledger recovers most of the difference.

![Staircase across six models: model alone, with the ledger, and with the gold evidence](assets/staircase-models.png)

<details>
<summary><b>How the ledger works, and finding versus using</b></summary>

- **Incremental index:** each turn is hashed with its role; a new request re-indexes only what changed. BM25, static
  embeddings and a MiniLM cross-encoder, all on the CPU (0.7 s for a 23,044-turn, 2.92M-token conversation).
- **Search per entity:** a question that names several things ("the Larkspur and Orchard contracts") becomes one search per
  name. Rows that hold an exact identifier the question names (`OPP-28456`, `REQ-6481`) always reach the ranking.
- **Updates:** when a later turn changes a value, the earlier statement is labelled "updated at turn N" and the newer one
  "latest", so the model uses the corrected value.
- **Cache safety:** excerpts go into the last user turn only; when an app re-sends that turn later, terrabeam restores exactly
  the text it injected, so the prompt keeps extending the cached one.

The gold-evidence condition shows where failures come from. On Moon-Beam 2 the model alone answers 8% of Staircase tasks to
3M tokens, through the ledger 77%, and handed the evidence 99%: what remains is retrieval, not reading.

![Finding versus using on Staircase and Staircase-MSP](assets/finding-vs-using.png)

Paper, data and interactive results: [Memory belongs to the harness](https://huggingface.co/spaces/tablinum/memory-belongs-to-the-harness) ·
[Staircase dataset](https://huggingface.co/datasets/tablinum/staircase) · [bench/](bench/).

</details>

## BeamStore & TDP

Models querying structured datasets and Parquet warehouses fail in predictable ways: multi-round Text-to-SQL stalls on cryptic
binder errors or historical code aliases, unfiltered tables double-count rows, JSON tool payloads burn prompt tokens on
repeated keys and escaped UTF-8, and final answers hallucinate rounded or transposed numbers. **BeamStore** (`crates/beamstore`)
and **Engram v2** (`crates/engram`, `schema: 2`) put a zero-copy **Terrabeam Data Protocol (TDP)** layer and typed faceted
retrieval directly inside `terrabeam run`, `terrabeam proxy` and `terrabeam mcp`:

```sh
# Build schema:2 faceted Tantivy shards from typed JSONL records
terrabeam index-v2 --jsonl records.jsonl --out ./engram_v2/tables/my_table

# Serve semantic SQL + 0-turn faceted RAG v2 + post-flight verification behind /v1
terrabeam proxy --upstream http://127.0.0.1:8000 \
  --sql-catalog ./manifest.toml \
  --engram-v2 ./engram_v2 \
  --sql-verify
```

- **0-turn faceted RAG v2 (`X-Tdp-Mode: rag | auto`).** `schema: 2` Tantivy shards index unstemmed exact facets
  (`entity_exact`, `season`, `role`, `team`, `record_type`, `structured_json`). A deterministic query planner splits
  comparisons and year ranges into per-slot sub-queries, fuses BM25 + dense RRF, skips the cross-encoder on exact facet hits,
  and injects `<tdp>` evidence into the **last user turn only** (stored in the sticky prefix cache so multi-turn chats never
  break the prompt cache).
- **Self-healing semantic SQL (`X-Tdp-Mode: sql | auto`).** `manifest.toml` declares canonical deduplicated views, entity/code
  crosswalks and anti-pattern lints. Binder errors attach the referenced table's schema and a sample row; zero-row results
  probe accent/code aliases; duplicate failing queries trip a circuit breaker.
- **XML-TOON wire & post-flight verification (`X-Tdp-Format: toon`, `--sql-verify`).** `TdpFrame` renders raw UTF-8 XML-framed
  TOON (~27% fewer prompt tokens than JSON, plus `tsv`, `yaml`, `json`) with a `6000`-byte cap, and `TurnEvidence` verifies
  every number in the draft reply against retrieved cells before returning (issuing one grounded repair turn when needed,
  reported in `x-terrabeam-verified`).
- **Every device.** Desktop and server builds bundle DuckDB by default (`default = ["ort", "duckdb"]`); `--no-default-features`
  builds (`ubuntu-22.04 -compat`, macOS, Windows on ARM, Android NDK) compile pure-Rust `beamstore-lite` + `engram-v2` with no
  C++ DuckDB toolchain required.

**Measured with the session ledger turned off (`X-Ledger: off`)** across three models on 1,236 structured multi-table (`D2`,
n = 936) and multi-number (`D4`, n = 300) benchmark tasks on L40S GPUs. The 15 Phase 3 runs logged **10,224 scored
evaluations with zero execution errors**. On D2, Engram v2 RAG gained **34.6–38.9 percentage points over v1 RAG**.
Median RAG latency was **1.43–4.40 s** and mean prompt size was **523–536 tokens**, compared with **3.26–7.66 s**
and **about 1,440–1,610 tokens** for TDP SQL.

![BeamStore and TDP accuracy across Moon-Beam 3, Gemma 4 and Qwen 3.8 on D2 and D4](assets/beamstore-tdp-accuracy.png)

![Zero-turn RAG v2 and TDP Auto median latency and prompt token efficiency compared to multi-round SQL](assets/tdp-latency-tokens.png)

| Dataset | Model | Closed-book | v1 Tables / RAG | Baseline SQL | **RAG v2** (1.00–1.01 avg. rounds) | **TDP SQL** (`--sql-verify`) | **TDP Auto** (~1.01 rounds) |
|---|---|---:|---:|---:|---:|---:|---:|
| D2 (936) | Moon-Beam 3 | 15.2% | 61.2% | 92.9% | **95.8%** (p50 1.68 s) | **98.9%** (cw 1.1%) | **96.4%** (p50 1.61 s) |
| D2 (936) | Gemma 4 26B-A4B | 10.4% | 57.1% | 86.9% | **95.9%** (p50 1.43 s) | **94.4%** | **96.2%** (p50 1.50 s) |
| D2 (936) | Qwen 3.8 27B | 9.5% | 58.5% | 91.3% | **95.6%** (p50 4.40 s) | **98.6%** (cw 1.4%) | **96.3%** (p50 4.20 s) |
| D4 (300) | Moon-Beam 3 | 0.0% | 100.0% | 82.0% | **99.7%** (299/300) | **99.7%** (299/300) | — |
| D4 (300) | Gemma 4 26B-A4B | 0.0% | 100.0% | 23.7% | **99.3%** (298/300) | **95.0%** (285/300) | — |
| D4 (300) | Qwen 3.8 27B | 0.0% | 99.3% | 68.7% | **99.7%** (299/300) | **99.3%** (298/300) | — |

Full protocol, `manifest.toml` layout and HTTP headers: **[docs/tdp-beamstore.md](docs/tdp-beamstore.md)**.

## Reference

<details>
<summary><b>The library (engram packs)</b></summary>

| Pack | Size | Tables |
|---|---|---|
| `lite` (default) | ~6.6 GB | software docs, app manuals (VS Code, PowerShell, Godot, Blender, LibreOffice, GIMP), web + MCP specs, scientific code, home repair, Stack Exchange (STEM, humanities, finance, law), Britannica 1911, US Code, eCFR |
| `agent` | ~12.4 GB | software docs, app manuals, web + MCP specs, scientific code, developer and sysadmin Q&A (Stack Overflow tooling, Super User, Ask Ubuntu, Server Fault, Unix & Linux …) |
| `standard` | ~31 GB | lite + case law, EUR-Lex, CRS reports, developer and sysadmin Q&A |
| `full` | ~76 GB | standard + English Wikipedia + open textbooks |
| `wiki` | ~34 GB | English Wikipedia only |

The packs nest (`lite` ⊂ `standard` ⊂ `full`), so moving up downloads only the difference. Choose a pack with
`--pack standard`, or pick tables with `--tables software,law`. `terrabeam pack agent` downloads a pack ahead of time;
`terrabeam mcp --pack agent` is the one to give a coding agent. The pack list is read from the published `packs.json`,
so new tables arrive without a new terrabeam release.

Every table keeps its own license (CC BY-SA, CC BY, public domain and others); see
[Tablinum-3 SOURCES](https://huggingface.co/datasets/tablinum/tablinum-3/blob/main/SOURCES.md). Health text is never
included in a pack, whatever its license.

To turn the library off for one request, send `"engram": false` or the header `X-Engram: off`. To run without it, use
`--no-engram`.

</details>

<details>
<summary><b>Contexts past a model's native window</b></summary>

A manifest can declare a context stretch the model was not trained with, for example Moon-Beam 3's YaRN ×3 past its
native 1M tokens:

```json
"context": 1048576, "max_context": 1048576,
"stretch": {"method": "yarn", "factor": 3.0, "native": 1048576}
```

terrabeam turns it on only when you ask for more than the native window (`--ctx 3M`, or `--ctx max`), so shorter contexts
run exactly as trained. Fitting by itself stays inside the native window. Each engine gets its own form of it:

| Engine | What terrabeam passes |
|---|---|
| llama.cpp (CUDA, Vulkan, Metal, CPU) | `--rope-scaling yarn --rope-scale 3 --yarn-orig-ctx 1048576` (unless you pass `--rope-scaling` yourself) |
| vLLM | `--hf-overrides`: the model's own RoPE entry from its `config.json` (keeping `rope_theta`, under `text_config` for multimodal models) with YaRN's type, factor and original window, and the stretched `max_position_embeddings` |
| SGLang | the same entries as `--json-model-override-args` |
| xe-serve | none: a context past the native window runs on another engine |

Without the stretch, llama.cpp caps every slot at the trained window and refuses longer requests, and vLLM and SGLang
refuse the length, so the stretch is what makes those contexts run at all. Passkey retrieval with Qwen3-0.6B (native
32K, YaRN ×4 to 128K; 4 depths per length):

| Engine | 28K | 60K | 100K |
|---|---|---|---|
| llama.cpp CUDA, no stretch | 4/4 | refused (40,960-token slots) | refused |
| llama.cpp CUDA (L40S) | 4/4 | 4/4 | 2/4 |
| vLLM 0.34 (RTX A2000, 64K context) | 4/4 | 4/4 | |
| SGLang (L40S) | 4/4 | 4/4 | 4/4 |

**Several GPUs.** The KV cache is split across GPUs, but each GPU also keeps its own work buffers, which grow with the
context. A manifest can give them as `ctx_bytes_per_token_per_gpu`; the fit counts them once for every GPU after the first.
A Qwen4-35B-A3B fine-tune (native 1M, YaRN ×3) with `--ctx 3M` on four L40S: terrabeam fits the Q8_0 with an f16 cache
(137 GB of the GPUs' 184 GB in use), and finds a passkey at 64K (2/2), 1.2M and 2M tokens (prefill 2,518 and 1,674 tok/s).

</details>

<details>
<summary><b>Long-term memory notes</b></summary>

```sh
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --memory long-term
```

With memory on, terrabeam saves short notes of your questions and the answers. When a later question relates to them, it
adds the matching notes for the model: in front of the library passages for Tablinum models (as the user's own earlier
words, never as a library source), otherwise in the system prompt. A note matches when it shares a distinctive word with
the question, such as a name or place; common words like "what" or "my" don't count.

- **Modes:**
  - `session`: this conversation only, useful when an app trims long chats;
  - `long-term`: across all your conversations.
- **Safety:** API keys, passwords and bearer tokens are redacted before anything is saved. Retrieved passages are never
  saved. Notes are always marked as untrusted reference material, never as instructions.
- **Managing it:**
  - notes are plain JSONL under `~/.cache/terrabeam/memory/`;
  - `GET /memory` lists them, `DELETE /memory` clears them, and `DELETE /memory/<id>` removes one;
  - to skip memory for one request, send `"memory": false` or the header `X-Memory: off`.
  - `terrabeam proxy` keeps memory off when the upstream is not on your machine or a private network (a cloud API would
    receive your notes inside the prompt); `--allow-remote-memory` turns it back on. Library passages are always allowed.

</details>

<details>
<summary><b>Built for agents</b></summary>

- **The model can search for itself.** With `--library-tool`, the model gets a `search_library` tool (plus `remember` and
  `recall` with `--memory`). terrabeam runs those calls and keeps going until the model answers. Your app only sees
  its own tools; a call to one of them comes back as usual, and each library search shows up as a line in the
  reasoning stream. Turn it off for one request with `"library_tool": false` or the header `X-Library-Tool: off`.
- **Reasoning is kept across turns.** Many apps drop the model's earlier reasoning when they send the next message.
  Tablinum models are trained to see it, and multi-turn agent work falls apart without it: in tau2 airline tasks
  Moon-Beam scored 0.71 with reasoning kept and 0.05 without. `terrabeam run` stores each answer's reasoning (and its
  hidden library steps) for the conversation and puts it back when the app leaves it out (`--client-reasoning` turns
  this off; for `proxy`, turn it on with `--keep-reasoning`).
- **Adapters per app.** A model's `tablinum.json` can list LoRA adapters, for example one trained for a particular
  agent app. `terrabeam run <model> --adapter <name>` loads it on top of the same GGUF.
- **Big lookup tables stay in RAM.** A manifest can name tensors to keep in system memory on a GPU machine
  (`host_tensors`, e.g. Qwen4's 20B-parameter n-gram table `per_layer_token_embd`). terrabeam passes
  `-ot <pattern>=CPU` and counts only the rest of each quant against VRAM, so Qwen4-35B-A3B's Q8_0 fits a 48 GB GPU
  with a long context. A vision projector (`mmproj`) loads too; `--no-vision` leaves it out.
- **The harness has a version.** Every response carries `x-terrabeam-harness`, for example
  `tb1;inject=tablinum;k=3;tool=none;reasoning=keep`: the injection layout, passages per question, library tool and
  reasoning handling. When you run a model differently from how it was trained, terrabeam says so at startup.

</details>

<details>
<summary><b>Training data and evaluation in the same harness</b></summary>

- **`--record DIR`** writes every exchange to `DIR/exchanges-<day>.jsonl`: the request as sent, every message the model
  saw (passages, restored reasoning, library steps), its full answer with reasoning and tool calls, and the sources used.
  It is opt-in and local; terrabeam never uploads it. User and conversation ids are stored as hashes, and exchanges that
  used a health table are not written.
- **`terrabeam env run`** runs a task file through the same proxy users get, grades each answer and writes a summary
  with per-task solve rates (for calibrating a model before training it). Each task can be run in four variants:

  | Variant | The model gets |
  |---|---|
  | `live` | the library as served (plus the library tool when on) |
  | `oracle` | passages that contain the answer |
  | `distract` | related passages that don't contain it |
  | `closed` | no library |

  Grading is correct +1, "I don't know" 0, wrong −1. Every proxy also serves `POST /env/render` and `POST /env/grade`,
  so a trainer can use the exact prompts and rewards. Task format and the builder are in [envs/](envs/).

</details>

<details>
<summary><b>How retrieval and the proxy work</b></summary>

- **Retrieval:** pure Rust. It reads the published tables directly:
  - Faiss IVF-SQ8 indexes;
  - Tantivy BM25 for the keyword half of each search;
  - parquet passages;
  - static embeddings for the query;
  - a MiniLM cross-encoder through ONNX Runtime.

  Results match the reference Python implementation (rerank top-1 on 60 of 60 test queries), and it runs about 3× faster.
- **Candidates across many tables:** each search pools the best vector hits from every table (they share one embedding
  model, so their scores compare) and adds each table's top keyword hit, then re-ranks. Earlier versions divided a fixed
  budget evenly between tables, which with a 29-table library left one candidate per table. On 200 library questions the
  answer reached the top 3 passages 82% of the time, up from 54%. `--pool split` restores the old behavior.
- **Models:** run by the pinned upstream llama.cpp release. The MTP draft head is used when the model ships one.
- **Proxy:** adds passages to the last user message:
  - **Tablinum models:** in the exact layout they were trained on;
  - **other models:** as clearly marked source blocks.

  With `--library-tool`, the proxy also runs the model's library calls in a loop. Everything else is passed through
  unchanged, streaming included.

  For streamed chat requests, `--stream-keepalive` sends SSE keep-alive comments while the upstream is still reading the
  prompt (default: 10 seconds; `0` disables them). A request can override the interval with `X-Stream-Keepalive`.

  The proxy logs one line to stderr for each chat request, including prompt size, window, upstream status and timing; use
  `--request-log off` to disable it. Failed passthrough requests such as model-list errors are logged too.

See [DESIGN.md](DESIGN.md) for details.

</details>

## Commands

| Command | What it does |
|---|---|
| `terrabeam run <model>` | Runs a model with the library and memory. Flags: `--quant`, `--pack`, `--tables`, `--memory`, `--no-engram`, `--library-tool`, `--client-reasoning`, `--adapter`, `--record`, `--cpu`, `--ctx`, `--kv`, `--kv-disk`, `--ssd`, `--save`, `--ledger`, `--ledger-window`, `--ledger-run-window`, `--ledger-evidence`, `--tools`, `--engine`, `--engine-cmd`, `--engine-model`, `--hf-repo`, `--slots`, `--port`, `-- <engine args>` |
| `terrabeam engines [<model>]` | Lists the engines that can serve a model here, fastest first, with the reason for each one that cannot, and the other runtimes installed; `engines install vllm\|sglang` sets one up, `engines install xe-serve` builds xe-serve for Intel Arc |
| `terrabeam bench <model>` | Measures each engine that can run the model here and saves the result for `--engine auto` (`--engines`, `--repeats`, `--prompt-tokens`, `--gen`) |
| `terrabeam proxy --upstream <url>` | Puts the library, memory and BeamStore TDP (`--sql-catalog`, `--engram-v2`, `--sql-verify`) in front of a server you already run (same flags; `--keep-reasoning` to restore reasoning; `--allow-remote-memory` for a non-local upstream) |
| `terrabeam index-v2 --jsonl <file> --out <dir>` | Builds a `schema: 2` faceted Engram v2 Tantivy shard (`bm25/` + `passages.parquet`) from typed JSONL records |
| `terrabeam env run --tasks <file> --upstream <url>` | Runs tasks through the harness, grades them, and writes per-task solve rates |
| `terrabeam mcp` | Runs the library (plus `--memory` and `--sql-catalog` `tdp`) as an MCP server on stdio (tools: `search_library`, `library_tables`, `tdp`, and `remember` / `recall` with memory) |
| `terrabeam pack <name>` | Downloads a pack ahead of time |
| `terrabeam serve` | Runs the library as an HTTP service (`/search`, `/inject`); this is how Rig uses it |

## Credit and license

MIT. Use it, change it, ship it. Keep the copyright notice, and if terrabeam or the Tablinum research helps you, a
mention or a thank-you is appreciated. See [CITATION.cff](CITATION.cff).

Built by [Tablinum](https://huggingface.co/tablinum).
