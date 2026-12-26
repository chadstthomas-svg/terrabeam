//! `terrabeam run <model>` and `terrabeam proxy --upstream <url>`.
//!
//! run: a Tablinum repo (tablinum.json), ANY Hugging Face repo with GGUF files, or a local .gguf -> quant for this machine ->
//! pinned upstream llama.cpp + the GGUF (+ MTP draft) -> llama-server on an internal port -> the proxy (engram + memory) on
//! --port. proxy: the same proxy in front of a server you already run (Ollama, LM Studio, vLLM, llama.cpp, a cloud API).

use crate::history::History;
use crate::record::Recorder;
use crate::{engine, fetch, hw, inject, ledger, libtools, manifest::{EngramSpec, FileSpec, HarnessSpec, Manifest, Quant}, memory, packs, proxy, runtime};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

// Pinned retrieval models (Apache-2.0); the same revisions the tables were built and gated with.
const EMBED_REPO: (&str, &str) = ("sentence-transformers/static-retrieval-mrl-en-v1", "f60985c706f192d45d218078e49e5a8b6f15283a");
const EMBED_FILES: &[&str] = &["0_StaticEmbedding/tokenizer.json", "0_StaticEmbedding/model.safetensors"];
const CE_REPO: (&str, &str) = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a");
#[cfg(feature = "ort")]
const CE_FILES: &[&str] = &["config.json", "tokenizer.json", "onnx/model.onnx"];
#[cfg(not(feature = "ort"))]
const CE_FILES: &[&str] = &["config.json", "tokenizer.json", "model.safetensors"];
/// upstream release for manifests that pin none (any GGUF repo): b13002 runs Qwen4 (`qwen4exp`) and every flag terrabeam passes
const DEFAULT_LLAMA_TAG: &str = "b13002";
const DEFAULT_LLAMA_REPO: &str = "ggml-org/llama.cpp";
/// Tablinum-Loop hierarchical table router (TBLR v1, 34 Tablinum-3 tables x 8 centroids x 256-d), pinned revision
const ROUTER_REPO: (&str, &str) = ("tablinum/tablinum-loop", "3f51d9686bd123b7de8143c95c084e586ce3ae39");
const ROUTER_FILE: &str = "domain_router.bin";

/// (repo, tag) of the llama.cpp build a manifest asks for.
fn llama_src(m: &Manifest) -> (String, String) {
    let repo = m.llama_repo.clone().filter(|r| !r.is_empty()).unwrap_or_else(|| DEFAULT_LLAMA_REPO.into());
    let tag = if m.llama_cpp.is_empty() { DEFAULT_LLAMA_TAG.to_string() } else { m.llama_cpp.clone() };
    (repo, tag)
}

const METAL_TBQ4_VISION_QUALIFIED_MAX_CTX: u32 = 65_536;

fn manifest_prefers_tbq4(m: &Manifest) -> bool {
    m.kv_auto.iter().find(|k| crate::kvcache::parse(k).is_ok()).is_some_and(|k| is_symmetric_tbq4(k))
}

fn metal_tbq4_auto_eligible(m: &Manifest, planned: &Manifest, ctx: u32) -> bool {
    // Vision-loaded Metal TBQ4 is currently qualified through 64K (see llama.cpp#4); text-only / --no-vision runs at any context.
    manifest_prefers_tbq4(m) && !(planned.mmproj.is_some() && ctx > METAL_TBQ4_VISION_QUALIFIED_MAX_CTX)
}

fn is_symmetric_tbq4(kv: &str) -> bool {
    kv.eq_ignore_ascii_case("tbq4_0") || kv.eq_ignore_ascii_case("tbq4_0:tbq4_0")
}

fn metal_tbq4_capable(server: &Path) -> bool {
    let out = match std::process::Command::new(server).arg("--list-devices").output() {
        Ok(o) if o.status.success() => format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)),
        _ => return false,
    };
    has_metal_tbq4_feature(&out)
}

fn has_metal_tbq4_feature(out: &str) -> bool {
    out.lines().any(|line| {
        let Some((name, description)) = line.trim().split_once(':') else { return false };
        let id = name.strip_prefix("MTL").or_else(|| name.strip_prefix("Metal"));
        id.is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
            && description.split_once("; features:").is_some_and(|(_, features)| features.split_whitespace().any(|f| f == "KV_CACHE_TBQ4=1"))
    })
}

fn cached_llama(home: &Path, h: &hw::Hw, repo: &str, tag: &str) -> Option<PathBuf> {
    let base = if repo == DEFAULT_LLAMA_REPO { home.join("llama.cpp") } else { home.join("llama.cpp").join(repo.replace('/', "--")) };
    std::iter::once(hw::llama_assets(h, tag)).chain(hw::llama_asset_fallbacks(h, tag)).find_map(|assets| {
        let exe = base.join(assets[0].trim_end_matches(".tar.gz").trim_end_matches(".zip")).join("llama-server");
        exe.is_file().then_some(exe)
    })
}

/// Engram + memory options shared by run, proxy and mcp.
#[derive(clap::Args, Clone, Debug)]
pub struct LibArgs {
    /// engram pack: lite (~5 GB), standard (~21 GB), or any pack in the registry
    #[arg(long)]
    pub pack: Option<String>,
    /// use an existing engram root (wiki at the top, other tables under tables/<name>) instead of downloading a pack
    #[arg(long)]
    pub engram_root: Option<PathBuf>,
    /// tables to use (comma list; default: the pack's tables)
    #[arg(long, value_delimiter = ',')]
    pub tables: Option<Vec<String>>,
    /// no knowledge library
    #[arg(long)]
    pub no_engram: bool,
    /// how passages are added: "sources" (any model) or "tablinum" (models trained on it; their manifest sets this)
    #[arg(long)]
    pub format: Option<String>,
    /// passages per question
    #[arg(long)]
    pub k: Option<usize>,
    /// first-stage candidates: "global" (best vector hits pooled across tables + each table's top BM25 hit), "split"
    /// (0.2.x: the budget divided evenly between tables, which starves large libraries) or "hierarchical" (experimental
    /// Tablinum-Loop: a centroid router picks --top-tables tables first, then global pooling inside them)
    #[arg(long, default_value = "global", value_parser = ["global", "split", "hierarchical"])]
    pub pool: String,
    /// tables routed per question with --pool hierarchical
    #[arg(long, default_value_t = 5)]
    pub top_tables: usize,
    /// persistent memory: off, session (this conversation) or long-term (every conversation of the user)
    #[arg(long, value_enum, default_value = "off")]
    pub memory: memory::Mode,
}

/// How the model is served beyond the library: its own library tool, preserved reasoning, recording.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct HarnessArgs {
    /// let the model search the library itself: a search_library tool (+ remember / recall with --memory) that terrabeam
    /// runs; the client only sees its own tools (default: what the model's manifest says, else off)
    #[arg(long)]
    pub library_tool: bool,
    #[arg(long, conflicts_with = "library_tool")]
    pub no_library_tool: bool,
    /// give earlier reasoning (and hidden library steps) back to the model when the client drops them
    /// (default: on for `run`, off for `proxy`)
    #[arg(long)]
    pub keep_reasoning: bool,
    #[arg(long, conflicts_with = "keep_reasoning")]
    pub client_reasoning: bool,
    /// most model calls per request when the library tool is on
    #[arg(long, default_value_t = 6)]
    pub max_steps: usize,
    /// write every exchange, exactly as the model saw and produced it, to DIR/exchanges-<day>.jsonl (training data; local
    /// only, never uploaded; exchanges that used health tables are skipped)
    #[arg(long, value_name = "DIR")]
    pub record: Option<PathBuf>,
    /// largest request body the proxy accepts, in MiB (a 3M-token conversation is ~12 MB of JSON)
    #[arg(long, default_value_t = 256)]
    pub max_body_mb: usize,
    /// session ledger: index every turn of a long conversation and put the excerpts that answer the question into the last
    /// user turn (auto), offer a recall_conversation tool (tool), or both. Per request: "ledger": false or header X-Ledger: off
    /// (default: the model manifest's harness.ledger, else off)
    #[arg(long, value_enum)]
    pub ledger: Option<ledger::Mode>,
    /// Verified per-slot context tokens for complete tool archives. Set only on a
    /// known upstream. Defaults to conservative 8192-token / 4096-output limits.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1024..=1048576))]
    pub ledger_tool_context: Option<u32>,
    /// ledger excerpts per question [default: 6]
    #[arg(long)]
    pub ledger_k: Option<usize>,
    /// ledger excerpts per question when the context is one long pasted document [default: 12]
    #[arg(long)]
    pub ledger_k_doc: Option<usize>,
    /// the ledger acts only on requests with at least this many characters of text [default: 8192]
    #[arg(long)]
    pub ledger_min_chars: Option<usize>,
    /// cross-encoder score an excerpt needs [default: 0]
    #[arg(long)]
    pub ledger_min_score: Option<f32>,
    /// how a later statement that replaces an earlier one is shown [default: mark]
    #[arg(long, value_enum)]
    pub ledger_supersede: Option<ledger::Supersede>,
    /// retrieval hops for long documents [default: 2]
    #[arg(long)]
    pub ledger_hops: Option<usize>,
    /// instruction under the conversation's own excerpts: library (the trained V1 wording) or conversation [default: library]
    #[arg(long, value_enum)]
    pub ledger_tail: Option<ledger::Tail>,
    /// sliding window: send only the most recent part of the history (tokens, e.g. 64K) plus excerpts from all of it;
    /// per request: header X-Ledger-Window (0 = excerpts only). auto: as much as the running model's context holds, asked from
    /// the server; nothing is dropped and no excerpts are added before that [default: the whole history]
    #[arg(long, value_name = "TOKENS|auto|max", value_parser = check_ledger_window)]
    pub ledger_window: Option<String>,
    /// window the agent's work since its latest user message (tokens, e.g. 64K), or off; per request: X-Ledger-Run-Window
    /// [default: the effective --ledger-window value, off when that window is 0 or absent]
    #[arg(long, value_name = "TOKENS|off", value_parser = check_ledger_run_window)]
    pub ledger_run_window: Option<String>,
    /// the evidence ledger (current values of the conversation's tables, documents, diagrams and changes, sums and rankings
    /// computed by terrabeam) ahead of the excerpts: on|off; per request: header X-Ledger-Evidence [default: on]
    #[arg(long, value_parser = ["on", "off"])]
    pub ledger_evidence: Option<String>,
    /// memory notes recalled per request [default: 3]
    #[arg(long)]
    pub mem_k: Option<usize>,
    /// terrabeam's tools the model may call: library, memory, conversation, calc (comma list; default: the library tool when
    /// it is on, with remember / recall when memory is on, plus recall_conversation with --ledger tool|both)
    #[arg(long, value_delimiter = ',')]
    pub tools: Option<Vec<String>>,
    /// do not re-rank memory notes with the cross-encoder (loaded when memory or the ledger is on)
    #[arg(long)]
    pub no_mem_rerank: bool,
    /// do not re-rank conversation ledger excerpts with the cross-encoder (uses BM25 + static vectors + evidence)
    #[arg(long)]
    pub no_ledger_rerank: bool,
    /// candidate chunks per sub-question sent to the ledger cross-encoder after RRF pre-ranking (0 = uncapped) [default: 24]
    #[arg(long)]
    pub ledger_cand: Option<usize>,
    /// characters per token used by `--ledger-window` and `--ledger-run-window`; ordinary text has about 4, so at the default
    /// the windows cut at roughly half their size [default: 2]
    #[arg(long)]
    pub ledger_window_cpt: Option<usize>,
    /// BeamStore manifest.toml for the `tdp` semantic SQL/resolve tool
    #[arg(long)]
    pub sql_catalog: Option<PathBuf>,
    /// enable post-flight number & entity verification for TDP responses by default (or via header X-Verify: on)
    #[arg(long)]
    pub sql_verify: bool,
    /// schema:2 faceted engram_v2 root directory (contains tables/<name>/{bm25,passages})
    #[arg(long)]
    pub engram_v2: Option<PathBuf>,
    /// comma-separated table names under --engram-v2/tables (default: all)
    #[arg(long, value_delimiter = ',')]
    pub engram_v2_tables: Option<Vec<String>>,
}

#[derive(clap::Args, Clone, Debug)]
pub struct RunArgs {
    /// tablinum/Moon-Beam-8B-A1B-GGUF, any HF repo with .gguf files (e.g. unsloth/Qwen3-8B-GGUF), a local folder with a
    /// tablinum.json, or a local .gguf file
    pub model: String,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// quant to use (default: the best one that fits this machine)
    #[arg(long)]
    pub quant: Option<String>,
    /// KV cache type (default: f16 when it fits, else q8_0): f16, q8_0, q4_0, or a TurboQuant cache (tbq4_0 .. tbq1_0, needs a
    /// llama.cpp build with them); K:V gives the halves different types, e.g. tbq1_0:tbq2_0
    #[arg(long, value_parser = crate::kvcache::parse)]
    pub kv: Option<String>,
    /// remember this model's --ctx / --quant / --kv for the next runs (--save alone forgets them: back to fitting)
    #[arg(long)]
    pub save: bool,
    #[command(flatten)]
    pub lib: LibArgs,
    /// do not use the MTP draft head
    #[arg(long)]
    pub no_mtp: bool,
    /// conversations served at once, each with its own --ctx (llama.cpp slots): for agent teams such as pi-swarm, whose
    /// members share one server. The cache holds slots x ctx tokens.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub slots: u32,
    /// do not load the vision projector (mmproj) even when the model has one
    #[arg(long)]
    pub no_vision: bool,
    /// a LoRA adapter from the model's manifest (e.g. one trained for your agent app)
    #[arg(long)]
    pub adapter: Option<String>,
    #[command(flatten)]
    pub harness: HarnessArgs,
    /// ignore GPUs: CPU llama.cpp build, quant chosen for RAM
    #[arg(long)]
    pub cpu: bool,
    /// show what would be downloaded and run, then exit
    #[arg(long)]
    pub dry_run: bool,
    /// context window: tokens, or with K / M (x1024 / x1048576: 128K, 2M, 3M), or "max" for the model's longest (default:
    /// the longest that fits this machine)
    #[arg(long, value_parser = check_ctx)]
    pub ctx: Option<String>,
    #[arg(long, default_value = "main")]
    pub revision: String,
    /// use this llama-server binary instead of the pinned release
    #[arg(long, env = "TERRABEAM_LLAMA_SERVER")]
    pub llama_server: Option<PathBuf>,
    /// inference engine: auto (the fastest that runs this model here: measured by `terrabeam bench`, else a rule of thumb),
    /// llama.cpp, vulkan, vllm, sglang, xe-serve, or another runtime terrabeam starts and fronts: mlx, koboldcpp, llamafile,
    /// mistralrs, trtllm, ollama, custom (--engine-cmd) [default: auto]
    #[arg(long, value_parser = engine::check_engine)]
    pub engine: Option<String>,
    /// start any runtime with this command line instead (implies --engine custom; with a preset, replaces its command line).
    /// Placeholders: {model} (the GGUF terrabeam downloaded), {model_dir}, {model_file}, {hf} (--hf-repo or the manifest's
    /// weights), {port} (where terrabeam expects it), {ctx}, {name}. Example: --engine-cmd "llama-server -m {model} --port {port}"
    #[arg(long, env = "TERRABEAM_ENGINE_CMD")]
    pub engine_cmd: Option<String>,
    /// the model name that runtime expects in requests (each request's `model` is rewritten to it)
    #[arg(long)]
    pub engine_model: Option<String>,
    /// keep long conversations' KV caches on disk (llama.cpp, one slot): saved after each long turn, read back when the
    /// conversation returns after another one or after a restart, so it resumes without reading the whole prompt again
    #[arg(long, env = "TERRABEAM_KV_DISK")]
    pub kv_disk: bool,
    /// most disk space the saved caches may take, GB (the oldest go first)
    #[arg(long, default_value_t = 64)]
    pub kv_disk_gb: u64,
    /// keep conversations from this many tokens of prompt
    #[arg(long, default_value_t = 8192)]
    pub kv_disk_min: usize,
    /// let the model be larger than RAM: llama.cpp maps the file and reads the weights it needs from the disk as it runs
    /// (NVMe or persistent memory: usable, MoE models best; a hard disk: far too slow). Picks Q4_K_M unless --quant is given
    #[arg(long, env = "TERRABEAM_SSD")]
    pub ssd: bool,
    /// Hugging Face weights (safetensors) for vLLM / SGLang when the model's manifest names none
    #[arg(long)]
    pub hf_repo: Option<String>,
    /// (terrabeam engines) print the engine ranking and stop
    #[arg(long, hide = true)]
    pub list_engines: bool,
    /// (terrabeam engines) the ranking as JSON
    #[arg(long, hide = true)]
    pub json: bool,
    /// extra llama-server arguments (after --)
    #[arg(last = true)]
    pub extra: Vec<String>,
}

#[derive(clap::Args, Clone, Debug)]
pub struct ProxyArgs {
    /// the OpenAI-compatible server to put the engram in front of, e.g. http://127.0.0.1:11434 (Ollama),
    /// http://127.0.0.1:1234 (LM Studio), http://127.0.0.1:8000 (vLLM); with or without /v1
    #[arg(long)]
    pub upstream: String,
    /// seconds between SSE keep-alive comments while a streamed upstream request waits for headers (0 disables them)
    #[arg(long, default_value_t = 10)]
    pub stream_keepalive: u64,
    /// send memory notes to an upstream that is not on this machine or a private network (off by default: notes are personal,
    /// and a cloud API would receive them inside the prompt). Library passages are public and always allowed.
    #[arg(long)]
    pub allow_remote_memory: bool,
    /// print one stderr line per chat request and failed passthrough request [default: on]
    #[arg(long, value_parser = ["on", "off"], default_value = "on")]
    pub request_log: String,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8090)]
    pub port: u16,
    #[command(flatten)]
    pub lib: LibArgs,
    #[command(flatten)]
    pub harness: HarnessArgs,
}

/// (library tool, keep reasoning): flags first, then the model's manifest, then the command's default.
/// The options with the model manifest's harness filling in what was not given on the command line.
pub fn with_spec(h: &HarnessArgs, spec: Option<&HarnessSpec>) -> HarnessArgs {
    let mut o = h.clone();
    let Some(s) = spec else { return o };
    if let Some(l) = &s.ledger {
        o.ledger = o.ledger.or(Some(l.mode));
        o.ledger_k = o.ledger_k.or(l.k);
        o.ledger_k_doc = o.ledger_k_doc.or(l.k_doc);
        o.ledger_hops = o.ledger_hops.or(l.hops);
        o.ledger_min_chars = o.ledger_min_chars.or(l.min_chars);
        o.ledger_min_score = o.ledger_min_score.or(l.min_score);
        o.ledger_supersede = o.ledger_supersede.or(l.supersede);
        o.ledger_tail = o.ledger_tail.or(l.tail);
        o.ledger_evidence = o.ledger_evidence.or(l.evidence.map(|e| if e { "on" } else { "off" }.to_string()));
    }
    if o.tools.is_none() {
        o.tools = s.tools.clone();
    }
    o.mem_k = o.mem_k.or(s.mem_k);
    o
}

fn harness_choice(h: &HarnessArgs, spec: Option<&HarnessSpec>, default_keep: bool) -> (bool, bool) {
    let tool = if h.library_tool { true } else if h.no_library_tool { false } else { spec.map(|s| s.library_tool).unwrap_or(false) };
    let keep = if h.keep_reasoning { true } else if h.client_reasoning { false } else { spec.map(|s| s.keep_reasoning).unwrap_or(default_keep) };
    (tool, keep)
}

/// Build the proxy state: library, memory and the harness options (flags override the model's manifest).
#[allow(clippy::too_many_arguments)]
pub fn build_px(upstream: String, lib: Option<(Arc<engram::Engram>, Vec<String>)>, format: inject::Format, k: usize, model: String, mem: Arc<memory::Memory>, h: &HarnessArgs, spec: Option<&HarnessSpec>, default_keep: bool, ledger: Option<Arc<ledger::Ledger>>) -> Result<proxy::Px> {
    let (tool, keep) = harness_choice(h, spec, default_keep);
    let has_lib = lib.is_some();
    let (eg, tables) = match lib {
        Some((e, t)) => (Some(e), t),
        None => (None, vec![]),
    };
    let mut px = proxy::Px::new(upstream, eg, tables, format, k, model, mem);
    px.ledger_tool_context = h.ledger_tool_context;
    let mut bs: Option<beamstore::BeamStore> = match &h.sql_catalog {
        Some(p) => Some(beamstore::BeamStore::open(p).map_err(|e| anyhow::anyhow!("open --sql-catalog {}: {e}", p.display()))?),
        None => None,
    };
    let has_sql_cat = bs.is_some();
    if let Some(v2_dir) = &h.engram_v2 {
        let v2_tables: Vec<String> = match &h.engram_v2_tables {
            Some(ts) if !ts.is_empty() => ts.clone(),
            _ => discover_v2_tables(v2_dir),
        };
        if !v2_tables.is_empty() {
            let refs: Vec<&str> = v2_tables.iter().map(String::as_str).collect();
            bs = match bs {
                Some(b) => Some(b.with_engram_v2(v2_dir, &refs, k.max(3)).map_err(|e| anyhow::anyhow!(e))?),
                None => Some(beamstore::BeamStore::open_rag_only(v2_dir, &refs, k.max(3)).map_err(|e| anyhow::anyhow!(e))?),
            };
            eprintln!("terrabeam: engram_v2 ready ({} tables: {})", v2_tables.len(), v2_tables.join(", "));
        }
    }
    let bs = bs.map(Arc::new);
    let has_bs = bs.is_some();
    let conv = ledger.as_ref().is_some_and(|l| matches!(l.cfg.mode, ledger::Mode::Tool | ledger::Mode::Both));
    let mem_on = px.mem.mode != memory::Mode::Off;
    let ts = match &h.tools {
        Some(list) => {
            let t = libtools::ToolSet::parse(list)?;
            if t.library && !has_lib {
                eprintln!("terrabeam: --tools library needs the library (it is off); not offered");
            }
            if t.tdp && !has_bs {
                eprintln!("terrabeam: --tools tdp needs --sql-catalog or --engram-v2; not offered");
            }
            libtools::ToolSet { library: t.library && has_lib, memory: t.memory && mem_on, conversation: t.conversation && conv, calc: t.calc, tdp: (t.tdp || has_sql_cat) && has_bs }
        }
        None => libtools::ToolSet { library: tool && has_lib, memory: tool && has_lib && mem_on, conversation: conv, calc: false, tdp: has_sql_cat },
    };
    px.toolset = ts;
    px.library_tool = ts.library;
    px.max_steps = h.max_steps.max(1);
    px.max_body = h.max_body_mb.max(1) << 20;
    let mem_k = h.mem_k.unwrap_or(3);
    px.mem_k = mem_k;
    let tdp_summary = bs.as_ref().map(|b| b.catalog.compact_prompt_summary());
    px.beamstore = bs;
    px.sql_verify = h.sql_verify;
    // terrabeam's tools, decided once: the list is rendered near the start of the prompt and must not change per request
    px.tools = if ts.is_empty() { vec![] } else { libtools::openai_tools_with_tdp(ts, tdp_summary.as_deref()) };
    px.history = keep.then(History::default);
    px.recorder = match &h.record {
        Some(d) => Some(Recorder::open(d.clone()).with_context(|| format!("--record {}", d.display()))?),
        None => None,
    };
    px.harness = proxy::harness_id(has_lib.then_some(format), k, &ts.id(), keep);
    if let Some(l) = &ledger {
        px.harness.push_str(&format!(";ledger={}:{}", serde_json::to_value(l.cfg.mode).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default(), l.cfg.k));
    }
    if mem_k != 3 && px.mem.mode != memory::Mode::Off {
        px.harness.push_str(&format!(";mem_k={mem_k}"));
    }
    px.ledger = ledger;
    px.auto_window = h.ledger_window.as_deref().is_some_and(is_auto).then(crate::window::new);
    px.window_cpt = h.ledger_window_cpt.unwrap_or(2).max(1);
    px.ledger_run_window = h.ledger_run_window.as_deref().and_then(proxy::parse_run_window_setting);
    if let Some(want) = spec.and_then(|s| s.id.as_deref()) {
        if want != px.harness {
            eprintln!("terrabeam: note - this model was trained in harness {want}; running it as {}", px.harness);
        }
    }
    Ok(px)
}

fn discover_v2_tables(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let tdir = root.join("tables");
    if let Ok(rd) = std::fs::read_dir(&tdir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("bm25/meta.json").exists() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    out.push(name.to_string());
                }
            }
        }
    }
    out.sort();
    out
}

/// The session ledger for these options: its own static embedder and cross-encoder (the same pinned models the library uses),
/// loaded even with --no-engram. None when off. The cross-encoder also re-ranks `mem`'s recall (unless --no-mem-rerank).
pub async fn load_ledger(c: &reqwest::Client, home: &Path, h: &HarnessArgs, mem: &memory::Memory) -> Result<Option<Arc<ledger::Ledger>>> {
    let mem_rr = mem.mode != memory::Mode::Off && !h.no_mem_rerank;
    // --tools conversation needs the ledger, as a tool
    let conv_tool = h.tools.as_ref().is_some_and(|t| t.iter().any(|x| x.trim().eq_ignore_ascii_case("conversation")));
    let mode = match h.ledger.unwrap_or_default() {
        ledger::Mode::Off if conv_tool => ledger::Mode::Tool,
        m => m,
    };
    if mode == ledger::Mode::Off && !mem_rr {
        return Ok(None);
    }
    let need_ce = mem_rr || (mode != ledger::Mode::Off && !h.no_ledger_rerank);
    let emb = fetch_aux(c, home, EMBED_REPO, EMBED_FILES).await?;
    let ce_dir = if need_ce { Some(fetch_aux(c, home, CE_REPO, CE_FILES).await?) } else { None };
    let (e, x) = tokio::task::spawn_blocking(move || -> Result<(engram::embed::StaticEmbed, Option<Arc<engram::rerank::CrossEncoder>>)> {
        let e = engram::embed::StaticEmbed::open(&emb.join("0_StaticEmbedding"), 256)?;
        let x = match ce_dir {
            Some(ce) => {
                let threads = std::thread::available_parallelism().map(|n| n.get().clamp(2, 8)).unwrap_or(4);
                Some(Arc::new(engram::rerank::CrossEncoder::open_with(&ce, true, threads)?))
            }
            None => None,
        };
        Ok((e, x))
    })
    .await??;
    if mem_rr {
        if let Some(ref ce) = x {
            mem.set_reranker(ce.clone());
            eprintln!("terrabeam: memory recall re-ranked by the cross-encoder (k {})", h.mem_k.unwrap_or(3));
        }
    }
    if mode == ledger::Mode::Off {
        return Ok(None);
    }
    let cfg = ledger::Cfg {
        mode,
        k: h.ledger_k.unwrap_or(6).max(1),
        k_doc: h.ledger_k_doc.unwrap_or(12).max(1),
        min_chars: h.ledger_min_chars.unwrap_or(ledger::MIN_CHARS),
        min_score: h.ledger_min_score.unwrap_or(0.0),
        supersede: h.ledger_supersede.unwrap_or_default(),
        hops: h.ledger_hops.unwrap_or(2).clamp(1, 3),
        tail: h.ledger_tail.unwrap_or_default(),
        window: h.ledger_window.as_deref().and_then(|w| match parse_ctx(w) {
            Ok(CtxArg::Tokens(n)) => Some(n as usize),
            _ => None,
        }),
        evidence: h.ledger_evidence.as_deref() != Some("off"),
        rerank: !h.no_ledger_rerank,
        cand_rerank: h.ledger_cand.unwrap_or(24),
        ..Default::default()
    };
    let ledger_ce = if h.no_ledger_rerank { None } else { x };
    let l = ledger::Ledger::new(cfg, Some(Arc::new(e)), ledger_ce);
    eprintln!(
        "terrabeam: session ledger {:?} (k {}, {}, requests from {} chars, evidence {})",
        l.cfg.mode,
        l.cfg.k,
        l.retrievers(),
        l.cfg.min_chars,
        if l.cfg.evidence { "on" } else { "off" }
    );
    Ok(Some(Arc::new(l)))
}

/// A proxy on a free local port for `terrabeam env`: the same pipeline users get, with memory kept in `mem_home`.
pub async fn start_proxy_for_env(upstream: &str, lib: &LibArgs, h: &HarnessArgs, mem_home: &Path) -> Result<(Arc<proxy::Px>, std::net::SocketAddr)> {
    let c = fetch::client();
    let home = fetch::home();
    let up = upstream.trim_end_matches('/').trim_end_matches("/v1").to_string();
    let spec = EngramSpec::default();
    let loaded = load_library(&c, &home, lib, &spec).await?;
    let (format, k) = fmt_of(lib, &spec);
    std::fs::create_dir_all(mem_home)?;
    let mem = Arc::new(memory::Memory::open(mem_home, lib.memory));
    let ledger = load_ledger(&c, &home, h, &mem).await?;
    let px = Arc::new(build_px(up.clone(), loaded, format, k, format!("env -> {up}"), mem, h, None, true, ledger)?);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = l.local_addr()?;
    let app = proxy::router(px.clone());
    tokio::spawn(async move {
        axum::serve(l, app).await.ok();
    });
    Ok((px, addr))
}

/// Load the engram for these options (download the pack if needed). None when off.
pub async fn load_library(c: &reqwest::Client, home: &Path, lib: &LibArgs, spec: &EngramSpec) -> Result<Option<(Arc<engram::Engram>, Vec<String>)>> {
    if lib.no_engram {
        return Ok(None);
    }
    let (root, tables) = match &lib.engram_root {
        Some(r) => (r.clone(), lib.tables.clone().unwrap_or_else(|| vec!["wiki".into()])),
        None => {
            let reg = packs::registry(c).await;
            let pn = lib.pack.clone().unwrap_or(spec.default_pack.clone());
            match (lib.tables.clone(), spec.packs.get(&pn)) {
                (Some(ts), _) => {
                    for t in &ts {
                        packs::ensure_table(c, home, &reg, t).await?;
                    }
                    (packs::engram_root(home), ts)
                }
                (None, Some(own)) => {
                    for t in &own.tables {
                        packs::ensure_table(c, home, &reg, t).await?;
                    }
                    (packs::engram_root(home), own.tables.clone())
                }
                (None, None) => packs::ensure_pack(c, home, &reg, &pn).await?,
            }
        }
    };
    let emb = fetch_aux(c, home, EMBED_REPO, EMBED_FILES).await?;
    let ce = fetch_aux(c, home, CE_REPO, CE_FILES).await?;
    let (ncand, nprobe) = (spec.ncand, spec.nprobe);
    let t0 = Instant::now();
    let ts = tables.clone();
    let pool = lib.pool.clone();
    let top_tables = lib.top_tables;
    let router = if pool == "hierarchical" { Some(fetch_aux_dataset(c, home, ROUTER_REPO, &[ROUTER_FILE]).await?.join(ROUTER_FILE)) } else { None };
    let e = tokio::task::spawn_blocking(move || -> Result<engram::Engram> {
        let names: Vec<&str> = ts.iter().map(|s| s.as_str()).collect();
        let mut e = engram::Engram::open(&root, &names, &emb.join("0_StaticEmbedding"), nprobe, ncand)?;
        let threads = std::thread::available_parallelism().map(|n| n.get().clamp(2, 8)).unwrap_or(4);
        e.rerank = Some(engram::rerank::CrossEncoder::open_with(&ce, true, threads)?);
        e.confident_at = 0.85;
        if pool == "split" {
            e.pool = engram::Pool::Split;
        }
        if let Some(rp) = router {
            let tr = engram::router::TableRouter::open(&rp)?;
            eprintln!("terrabeam: hierarchical routing over {} router tables, top {top_tables} per question (experimental)", tr.tables.len());
            e = e.with_router(tr);
            e.pool = engram::Pool::hierarchical(ncand, top_tables);
        }
        Ok(e)
    })
    .await??;
    eprintln!("terrabeam: engram ready in {:.1}s ({} tables)", t0.elapsed().as_secs_f32(), tables.len());
    Ok(Some((Arc::new(e), tables)))
}

fn fmt_of(lib: &LibArgs, spec: &EngramSpec) -> (inject::Format, usize) {
    let f = lib.format.clone().unwrap_or(spec.format.clone());
    (if f == "tablinum" { inject::Format::Tablinum } else { inject::Format::Sources }, lib.k.unwrap_or(spec.k))
}

pub async fn proxy_cmd(a: ProxyArgs) -> Result<()> {
    let c = fetch::client();
    let home = fetch::home();
    let up = a.upstream.trim_end_matches('/').trim_end_matches("/v1").to_string();
    let spec = EngramSpec::default();
    let lib = load_library(&c, &home, &a.lib, &spec).await?;
    let (format, k) = fmt_of(&a.lib, &spec);
    let mut mode = a.lib.memory;
    if mode != memory::Mode::Off && !a.allow_remote_memory && !is_private_upstream(&up) {
        eprintln!("terrabeam: memory is OFF for this proxy: {up} is not on this machine or a private network, and memory notes are personal.\n  Pass --allow-remote-memory to send them anyway.");
        mode = memory::Mode::Off;
    }
    let mem = Arc::new(memory::Memory::open(&home, mode));
    let ledger = load_ledger(&c, &home, &a.harness, &mem).await?;
    let mut px = build_px(up.clone(), lib, format, k, format!("proxy -> {up}"), mem, &a.harness, None, false, ledger)?;
    px.stream_keepalive = Duration::from_secs(a.stream_keepalive);
    px.request_log = a.request_log == "on";
    let px = Arc::new(px);
    serve_px(px, &a.host, a.port, None).await
}

async fn serve_px(px: Arc<proxy::Px>, host: &str, port: u16, child: Option<&mut tokio::process::Child>) -> Result<()> {
    let addr = format!("{host}:{port}");
    let l = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
    eprintln!(
        "\nterrabeam: ready at http://{addr}/v1  (OpenAI-compatible; {})\n  engram: {}\n  memory: {:?}\n  library tool: {}  reasoning: {}{}\n  harness: {}\n  per request: \"engram\": false or header X-Engram: off; \"memory\": false or X-Memory: off; \"library_tool\": false or X-Library-Tool: off; debug: GET /engram/search?q=...  GET /memory\n",
        px.model,
        if px.eg.is_some() { format!("on, {} tables ({}), {} passages per question, {:?} format", px.tables.len(), px.tables.join(","), px.k, px.format) } else { "off".into() },
        px.mem.mode,
        if px.library_tool { format!("on (up to {} model calls per request)", px.max_steps) } else { "off".into() },
        if px.history.is_some() { "kept across turns" } else { "as the client sends it" },
        if px.recorder.is_some() { "  recording: on" } else { "" },
        px.harness
    );
    let app = proxy::router(px);
    match child {
        Some(ch) => tokio::select! {
            r = axum::serve(l, app) => r.map_err(anyhow::Error::from),
            _ = shutdown_signal() => { eprintln!("terrabeam: stopping"); Ok(()) }
            st = ch.wait() => Err(anyhow::anyhow!("llama-server exited: {:?}", st)),
        },
        None => tokio::select! {
            r = axum::serve(l, app) => r.map_err(anyhow::Error::from),
            _ = shutdown_signal() => { eprintln!("terrabeam: stopping"); Ok(()) }
        },
    }
}

pub async fn run(mut a: RunArgs) -> Result<()> {
    check_slot_args(a.kv_disk, a.slots)?;
    let c = fetch::client();
    let home = fetch::home();
    apply_settings(&home, &mut a)?;
    let (m, files) = resolve_model(&c, &home, &a).await?;
    let mut h = hw::detect();
    if a.cpu {
        h.accel = hw::Accel::Cpu;
        h.gpus.clear();
    }
    eprintln!("terrabeam: {} | {}", m.name, h.describe());
    let fixed = match &a.quant {
        Some(n) => Some(m.quant(n).with_context(|| format!("no quant {n} (have: {})", m.quants.iter().map(|q| q.name.as_str()).collect::<Vec<_>>().join(", ")))?),
        None if a.ssd && !m.quants.is_empty() => Some(ssd_quant(&m)),
        None => None,
    };
    let ctx_arg = a.ctx.as_deref().map(parse_ctx).transpose().map_err(|e| anyhow::anyhow!(e))?;
    let want_ctx = match ctx_arg {
        Some(CtxArg::Tokens(n)) => Some(n),
        Some(CtxArg::Max) => Some(m.longest()),
        None => None,
    };
    // past what a Tablinum manifest declares: run as asked (as 0.6 did), with a warning; a model without one has only a
    // placeholder window, so nothing is said
    if let Some(n) = want_ctx.filter(|n| *n > m.longest() && (m.max_context.is_some() || m.stretch.is_some())) {
        eprintln!("terrabeam: warning: --ctx {n} is past the {} tokens {} supports{}; running as asked", m.longest(), m.name,
            if m.stretch.is_none() { " (its manifest declares no stretch)" } else { " with its stretch" });
    }
    let given = |names: &[&str]| a.extra.iter().any(|x| names.contains(&x.as_str()) || names.iter().any(|n| x.starts_with(&format!("{n}="))));
    // a cache type after `--` wins over --kv (V follows K unless it is given too)
    let extra_type = |short: &str, long: &str| a.extra.iter().enumerate().find_map(|(i, x)| match x.as_str() {
        s if s == short || s == long => a.extra.get(i + 1).cloned(),
        _ => x.strip_prefix(&format!("{long}=")).map(String::from),
    });
    let extra_kv = match (extra_type("-ctk", "--cache-type-k"), extra_type("-ctv", "--cache-type-v")) {
        (Some(k), Some(v)) if k != v => Some(format!("{k}:{v}")),
        (Some(k), _) => Some(k),
        (None, v) => v,
    };
    let kv_user = extra_kv.clone().or(a.kv.clone());
    // the vision projector takes GPU memory only when it is loaded: --no-vision (or --no-mmproj) plans without it
    let unseeing;
    let planned = if m.mmproj.is_some() && (a.no_vision || given(&["--no-mmproj"])) {
        unseeing = Manifest { mmproj: None, ..m.clone() };
        &unseeing
    } else {
        &m
    };
    let mut fit = plan_fit(planned, &h, want_ctx, fixed, kv_user.as_deref());
    let (mut q, mut ctx, mut kv, mut kv_in_ram) = (fit.quant, fit.ctx, fit.kv.clone(), fit.host);
    let ad = match &a.adapter {
        Some(n) => Some(m.adapters.iter().find(|x| x.name.eq_ignore_ascii_case(n)).with_context(|| {
            format!("no adapter {n} (have: {})", if m.adapters.is_empty() { "none".to_string() } else { m.adapters.iter().map(|x| x.name.as_str()).collect::<Vec<_>>().join(", ") })
        })?.clone()),
        None => None,
    };
    // an adapter trained in another harness brings its own harness settings
    let adapter_harness: Option<HarnessSpec> = ad.as_ref().and_then(|x| x.harness.clone()).map(|id| HarnessSpec {
        library_tool: id.contains("tool=library"),
        keep_reasoning: !id.contains("reasoning=client"),
        id: Some(id),
        // the model's ledger / tools / memory settings carry over
        ..m.harness.clone().unwrap_or_default()
    });
    // the engine: forced, or the fastest that can run this model here
    let forced = a.engine.as_deref().filter(|e| *e != "auto").and_then(engine::Engine::parse);
    // another runtime: a preset (--engine mlx, koboldcpp, ...) or a command line (--engine-cmd)
    let rt = a.engine.as_deref().and_then(runtime::preset);
    let custom = a.engine_cmd.is_some() || forced == Some(engine::Engine::Custom);
    if custom && rt.is_none() && a.engine_cmd.is_none() {
        bail!("--engine custom needs --engine-cmd \"<command line>\"");
    }
    let env = engine::Env::detect(&home);
    let ctx_hf = want_ctx.map(|x| x as u64).unwrap_or((m.context as u64).min(131_072));
    let weights_of = |e: engine::Engine| -> String {
        if e.is_hf() { engine::hf_spec(&m, e, a.hf_repo.as_deref()).map(|s| s.repo).unwrap_or_default() } else { q.file.clone() }
    };
    let keys: Vec<(engine::Engine, String)> = engine::ALL.iter().map(|e| (*e, engine::machine_key(&m.name, &weights_of(*e), &h))).collect();
    let measured = engine::measured_for(&home, &keys);
    let gguf_gpu = (!m.quants.is_empty()).then(|| q.gpu_bytes());
    let mut cands = engine::rank(&h, &env, &m, ctx_hf, gguf_gpu, a.hf_repo.as_deref(), &measured);
    if ad.is_some() || a.llama_server.is_some() {
        // adapters and a given llama-server binary are llama.cpp features
        for c in cands.iter_mut().filter(|c| c.engine.is_hf()) {
            c.ok = false;
            c.why = if ad.is_some() { "adapters run on llama.cpp".into() } else { "--llama-server given".into() };
        }
        cands.sort_by(|a, b| b.ok.cmp(&a.ok).then(b.measured.cmp(&a.measured)).then(b.score.total_cmp(&a.score)));
    }
    if a.list_engines {
        if a.json {
            let v: Vec<serde_json::Value> = cands
                .iter()
                .map(|x| serde_json::json!({"engine": x.engine.name(), "ok": x.ok, "score": x.score, "measured": x.measured, "why": x.why, "tp": x.tp,
                    "key": engine::machine_key(&m.name, &weights_of(x.engine), &h)}))
                .collect();
            println!("{}", serde_json::to_string(&v)?);
        } else {
            println!("{} on {}", m.name, h.describe());
            print_engine_env(&env);
            let mut i = 0;
            for x in &cands {
                let tag = if x.ok {
                    i += 1;
                    format!("{i}.")
                } else {
                    "-".into()
                };
                let how = match (x.ok, x.measured) {
                    (true, true) => format!("  [measured {:.0} tok/s]", x.score),
                    (true, false) => format!("  [rule of thumb {:.1}; `terrabeam bench` measures]", x.score),
                    _ => String::new(),
                };
                println!("  {tag:<3} {:<10} {:<5} {}{how}", x.engine.name(), if x.ok { "runs" } else { "no" }, x.why);
            }
            println!("other runtimes (--engine <name>; any other: --engine-cmd \"<command line>\"):");
            for l in runtime::describe(&home) {
                println!("  -   {l}");
            }
        }
        return Ok(());
    }
    let chosen = if custom { engine::Engine::Custom } else { engine::choose(&cands, forced).map_err(|e| anyhow::anyhow!(e))? };
    if llama_server_engine(chosen) && a.slots > 1 {
        fit = plan_fit_slots(planned, &h, want_ctx, fixed, kv_user.as_deref(), a.slots);
        q = fit.quant;
        ctx = fit.ctx;
        kv = fit.kv.clone();
        kv_in_ram = fit.host;
    }
    if let Some(note) = slots_note(chosen, a.slots) {
        eprintln!("terrabeam: note: {note}");
    }
    let mut metal_tbq4_verified = false;
    // A verified Metal TBQ4 backend may replace the planner's automatic cache choice at the same quant and context
    // (capped at 64K when vision is loaded until 128K multimodal Metal TBQ4 is qualified; explicit --kv still overrides).
    // Dry runs inspect only a caller-supplied or already cached server; they never fetch one just to make this decision.
    if chosen == engine::Engine::LlamaCpp && matches!(h.accel, hw::Accel::Metal) && kv_user.is_none()
        && metal_tbq4_auto_eligible(&m, planned, ctx)
    {
        let (repo, tag) = llama_src(&m);
        let probe_server = if let Some(p) = &a.llama_server { Some(p.clone()) }
            else { cached_llama(&home, &h, &repo, &tag) };
        let probe_server = match probe_server {
            Some(p) => Some(p),
            None if !a.dry_run => Some(ensure_llama(&c, &home, &h, &repo, &tag).await?),
            None => None,
        };
        if probe_server.as_deref().is_some_and(metal_tbq4_capable) {
            metal_tbq4_verified = true;
            fit = plan_fit_slots(planned, &h, Some(ctx), Some(q), Some("tbq4_0"), a.slots);
            q = fit.quant;
            ctx = fit.ctx;
            kv = fit.kv.clone();
            kv_in_ram = fit.host;
        }
    }
    if let Some(n) = &fit.note { eprintln!("terrabeam: {n}"); }
    let why = match (custom, rt) {
        (true, Some(r)) if a.engine_cmd.is_none() => format!("{}: {}", r.name, r.about),
        (true, _) => format!("--engine-cmd {}", a.engine_cmd.as_deref().unwrap_or_default()),
        _ => cands.iter().find(|c| c.engine == chosen).map(|c| format!("{}{}", c.why, if c.measured { format!(", measured {:.0} tok/s", c.score) } else { String::new() })).unwrap_or_default(),
    };
    eprintln!("terrabeam: engine {} ({why}){}", chosen.name(), if forced.is_some() { ", as asked" } else { "" });
    if a.dry_run {
        println!(
            "engine:   {} ({why}); others: {}",
            chosen.name(),
            cands.iter().filter(|c| c.engine != chosen).map(|c| format!("{} {}", c.engine.name(), if c.ok { "ok".to_string() } else { format!("no: {}", c.why) })).collect::<Vec<_>>().join("; ")
        );
        let spec = m.engram.clone().unwrap_or_default();
        if let Some(x) = &ad {
            println!("adapter:  {} ({}, scale {}){}", x.name, x.file, x.scale, if x.description.is_empty() { String::new() } else { format!(" - {}", x.description) });
        } else if !m.adapters.is_empty() {
            println!("adapters: {} (--adapter NAME)", m.adapters.iter().map(|x| x.name.as_str()).collect::<Vec<_>>().join(", "));
        }
        let (format, k) = fmt_of(&a.lib, &spec);
        println!("model:    {}\nquant:    {} ({}, {:.2} GB){}\nquants:   {}\nllama.cpp {} ({})\nengram:   {}\nmemory:   {:?}",
            m.name, q.name, q.file, q.bytes as f64 / 1e9,
            if m.mtp.is_some() && !a.no_mtp && !matches!(h.accel, hw::Accel::Cpu) { " + MTP draft" } else { "" },
            m.quants.iter().map(|x| format!("{}{}", x.name, if x.auto { "" } else { "*" })).collect::<Vec<_>>().join(", "),
            { let (r, t) = llama_src(&m); format!("{r}@{t}") }, hw::llama_assets(&h, &llama_src(&m).1).join(" + "),
            if a.lib.no_engram { "off".to_string() } else { format!("pack {} , {:?} format, k {}", a.lib.pack.clone().unwrap_or(spec.default_pack.clone()), format, k) },
            a.lib.memory);
        let (tool, keep) = harness_choice(&a.harness, adapter_harness.as_ref().or(m.harness.as_ref()), true);
        println!("harness:  {}", proxy::harness_id((!a.lib.no_engram).then_some(format), k, if tool && !a.lib.no_engram { "library" } else { "none" }, keep));
        println!("context:  {} tokens{}{}", ctx, kv.as_deref().map(|k| format!(", {k} KV cache")).unwrap_or_default(),
            m.stretch_at(if chosen.is_hf() { ctx_hf } else { ctx as u64 }).map(|s| format!(", {} x{} past the native {}", s.method, s.factor, s.native)).unwrap_or_default());
        if a.slots > 1 && llama_server_engine(chosen) {
            println!("slots:    {} conversations at once, {} tokens each ({} cached in all)", a.slots, ctx, ctx as u64 * a.slots as u64);
        }
        if let Some(ot) = host_ot(&m.host_tensors) {
            println!("host RAM: -ot {ot} ({:.1} GB of {} in system RAM on a GPU machine)", q.host_bytes as f64 / 1e9, q.name);
        }
        // a local GGUF: where a mixture-of-experts model larger than the GPU goes
        let local = Path::new(&a.model);
        if local.extension().is_some_and(|e| e == "gguf") && local.is_file() && !h.unified() && !a.cpu
            && matches!(chosen, engine::Engine::LlamaCpp | engine::Engine::Vulkan)
        {
            if let Some(p) = crate::moe::layout(local).and_then(|l| crate::moe::plan(l, h.vram_free_mib(), h.ram_avail_mib,
                moe_reserve_mib(planned, ctx, kv.as_deref(), kv_in_ram, a.slots), &crate::moe::nodes())) {
                println!("experts:  {:.1} GB in RAM{}{}, trunk {:.1} GB on the GPU; llama-server {}{}",
                    p.layout.expert_bytes as f64 / 1e9,
                    p.node.as_ref().map(|n| format!(" on NUMA node {} ({} cores)", n.id, n.cores)).unwrap_or_default(),
                    if p.load { ", loaded" } else { ", mapped" }, p.layout.other_bytes as f64 / 1e9,
                    crate::moe::numactl_prefix(&p).map(|v| format!("under {} ", v.join(" "))).unwrap_or_default(),
                    crate::moe::server_args(&p, true, &a.extra).join(" "));
            }
        }
        if let Some(v) = m.mmproj.as_ref().filter(|_| !a.no_vision) {
            println!("vision:   {} ({:.2} GB; --no-vision to leave it out)", v.file, v.bytes as f64 / 1e9);
        }
        let hh = with_spec(&a.harness, adapter_harness.as_ref().or(m.harness.as_ref()));
        match hh.ledger.unwrap_or_default() {
            ledger::Mode::Off => println!("ledger:   off"),
            l => println!(
                "ledger:   {} (k {}, k_doc {}, hops {}; requests from {} chars)",
                serde_json::to_value(l).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default(),
                hh.ledger_k.unwrap_or(6), hh.ledger_k_doc.unwrap_or(12), hh.ledger_hops.unwrap_or(2), hh.ledger_min_chars.unwrap_or(ledger::MIN_CHARS)
            ),
        }
        return Ok(());
    }
    let spec = m.engram.clone().unwrap_or_default();
    let lib = load_library(&c, &home, &a.lib, &spec).await?;
    let (format, k) = fmt_of(&a.lib, &spec);
    // the engine's server on an internal port; terrabeam's proxy in front of it
    let iport = free_port()?;
    let logf = home.join("logs");
    std::fs::create_dir_all(&logf)?;
    // another runtime: a command run once it answers (e.g. Ollama's import), its environment, the model name it expects
    // the disk tier for conversation caches (llama.cpp only)
    let kv_dir = (a.kv_disk && matches!(chosen, engine::Engine::LlamaCpp | engine::Engine::Vulkan))
        .then(|| crate::kvdisk::dir_for(&home, &m.name, &q.name, kv.as_deref().unwrap_or("f16"), ctx as u64));
    if a.kv_disk && kv_dir.is_none() {
        eprintln!("terrabeam: --kv-disk is a llama.cpp feature; {} keeps its caches itself", rt.map(|r| r.name).unwrap_or(chosen.name()));
    }
    if let Some(d) = &kv_dir {
        std::fs::create_dir_all(d).with_context(|| format!("create {}", d.display()))?; // llama-server checks it at start
    }
    let mut rt_after: Option<Vec<String>> = None;
    let mut rt_env: Vec<(String, String)> = vec![];
    let mut rt_served: Option<String> = None;
    let mut relaunch: Option<Launch> = None;
    let (mut child, label, server_log) = if chosen == engine::Engine::Custom {
        let name = rt.map(|r| r.name).unwrap_or("custom");
        let line = a.engine_cmd.clone().or(rt.map(|r| r.cmd.to_string())).context("no command line")?;
        let after = rt.and_then(|r| r.after);
        let (gg, need_hf) = runtime::needs(&line);
        let gg = gg || after.is_some_and(|x| x.contains("{modelfile}"));
        let model = if gg { Some(files.get(&q, &c).await?) } else { None };
        let hf = match need_hf {
            true => Some(a.hf_repo.clone().or_else(|| m.engines.get(name).or_else(|| m.engines.get("hf")).map(|s| s.repo.clone()))
                .with_context(|| format!("{name} runs Hugging Face weights and {} names none: --hf-repo <repo or folder>", m.name))?),
            false => None,
        };
        // a GGUF runtime gets the context that fits with a plain f16 cache (the TurboQuant caches are llama.cpp's)
        let rctx = if model.is_some() { plan_fit(&m, &h, want_ctx, Some(&q), Some("f16")).ctx as u64 } else { ctx_hf };
        let mut vars = runtime::Vars { model, hf, port: iport, ctx: rctx, name: m.name.clone(), modelfile: None };
        let fill = |s: &str, v: &runtime::Vars, served: Option<&str>| runtime::fill(s, v, served).map_err(|e| anyhow::anyhow!("{name}: {e}"));
        rt_served = match a.engine_model.clone().or(rt.and_then(|r| r.served).map(String::from)) {
            Some(t) => Some(fill(&t, &vars, None)?),
            None => None,
        };
        if let (Some(_), Some(gguf)) = (after.filter(|x| x.contains("{modelfile}")), vars.model.as_ref()) {
            let p = home.join("runtimes").join(format!("{}.Modelfile", rt_served.as_deref().unwrap_or(name)));
            std::fs::create_dir_all(home.join("runtimes"))?;
            std::fs::write(&p, format!("FROM {}\nPARAMETER num_ctx {rctx}\n", gguf.display()))?;
            vars.modelfile = Some(p);
        }
        let w = runtime::words(&line, &vars, rt_served.as_deref()).map_err(|e| anyhow::anyhow!("{name} command line: {e}"))?;
        let (env0, mut w) = runtime::split_env(w).map_err(|e| anyhow::anyhow!("{name} command line: {e}"))?;
        w.extend(a.extra.iter().cloned());
        for (k, v) in rt.map(|r| r.env).unwrap_or(&[]) {
            rt_env.push((k.to_string(), fill(v, &vars, rt_served.as_deref())?));
        }
        rt_env.extend(env0);
        if let Some(x) = after {
            rt_after = Some(runtime::words(x, &vars, rt_served.as_deref()).map_err(|e| anyhow::anyhow!("{name}: {e}"))?);
        }
        let prog = runtime::which(&home, name, &w[0]).unwrap_or_else(|| PathBuf::from(&w[0]));
        let lp = logf.join(format!("{name}.log"));
        let log = std::fs::File::create(&lp)?;
        let start = |via_sh: bool| -> std::io::Result<tokio::process::Child> {
            let mut cmd = if via_sh { tokio::process::Command::new("sh") } else { tokio::process::Command::new(&prog) };
            if via_sh {
                cmd.arg(&prog);
            }
            cmd.args(&w[1..]).envs(rt_env.iter().cloned()).stdout(log.try_clone()?).stderr(log.try_clone()?).kill_on_drop(true);
            engine::own_group(&mut cmd);
            cmd.spawn()
        };
        // a program the kernel cannot execute itself (ENOEXEC: e.g. llamafile's Actually Portable Executables) runs through
        // sh, as a shell would run it
        let child = match start(false) {
            Err(e) if cfg!(unix) && e.raw_os_error() == Some(8) => start(true),
            r => r,
        }
        .with_context(|| format!("start {name} ({}): install it, or give its command line with --engine-cmd", prog.display()))?;
        eprintln!("terrabeam: starting {name}: {} {}, log {}", prog.display(), w[1..].join(" "), lp.display());
        (child, format!("{} ({name})", m.name), lp)
    } else if chosen == engine::Engine::XeServe {
        let es = engine::hf_spec(&m, chosen, a.hf_repo.as_deref()).context("no XeBit weights for xe-serve")?;
        let x = env.xe.as_ref().context("xe-serve not installed")?;
        let tp = cands.iter().find(|x| x.engine == chosen).map(|x| x.tp).unwrap_or(1);
        let dir = fetch_hf_snapshot(&c, &home, &es.repo, es.revision.as_deref().unwrap_or("main")).await?;
        let (prog, args) = engine::xe_server(x, &dir, &es, &m.name, iport, ctx_hf, tp, &a.extra);
        let lp = logf.join("xe-serve.log");
        let log = std::fs::File::create(&lp)?;
        let mut cmd = tokio::process::Command::new(&prog);
        cmd.args(&args).stdout(log.try_clone()?).stderr(log).kill_on_drop(true);
        engine::own_group(&mut cmd);
        let child = cmd.spawn().with_context(|| format!("start xe-serve with {}", prog.display()))?;
        eprintln!("terrabeam: starting xe-serve {} ({}, tensor parallel {tp}, {ctx_hf} tokens), log {}", x.version, es.repo, lp.display());
        (child, format!("{} ({} on xe-serve)", m.name, es.repo), lp)
    } else if chosen.is_python() {
        let es = engine::hf_spec(&m, chosen, a.hf_repo.as_deref()).context("no Hugging Face weights for this engine")?;
        let inst = env.installed.iter().find(|i| i.engine == chosen).context("engine not installed")?;
        let tp = cands.iter().find(|x| x.engine == chosen).map(|x| x.tp).unwrap_or(1);
        let names: Vec<String> = h.gpus.iter().map(|g| g.0.clone()).collect();
        // past the native window: the model's own RoPE entry with the manifest's stretch, read from its config.json
        let stretch = match m.stretch_at(ctx_hf) {
            Some(s) => {
                let cfg = hf_config(&c, &es.repo, es.revision.as_deref().unwrap_or("main")).await
                    .with_context(|| format!("{ctx_hf} tokens need the {} stretch, which needs {}'s config.json", s.method, es.repo))?;
                Some(engine::stretch_overrides(&cfg, &s))
            }
            None => None,
        };
        if let Some(kv) = kv_user.as_deref().filter(|k| crate::kvcache::is_turbo(k)) {
            bail!("the {kv} KV cache is a llama.cpp cache type; {} has no TurboQuant caches (run with --engine llama.cpp)", chosen.name());
        }
        let (prog, args) = engine::python_server(chosen, &inst.python, &es, &m.name, iport, ctx_hf, tp, kv_user.as_deref(), &names, stretch.as_ref(), &a.extra);
        let lp = logf.join(format!("{}.log", chosen.name()));
        let log = std::fs::File::create(&lp)?;
        let mut cmd = tokio::process::Command::new(&prog);
        // its own process group: vLLM / SGLang run worker processes and signal their whole group on shutdown
        cmd.args(&args).stdout(log.try_clone()?).stderr(log).kill_on_drop(true);
        engine::own_group(&mut cmd);
        let child = cmd.spawn().with_context(|| format!("start {} with {}", chosen.name(), prog.display()))?;
        eprintln!("terrabeam: starting {} {} ({}, tensor parallel {tp}, {ctx_hf} tokens{}), log {}", chosen.name(), inst.version, es.repo,
            m.stretch_at(ctx_hf).map(|s| format!(", {} x{} past {}", s.method, s.factor, s.native)).unwrap_or_default(), lp.display());
        (child, format!("{} ({} on {})", m.name, es.repo, chosen.name()), lp)
    } else {
        // the Vulkan build on a machine whose native build is another one
        let hv = if chosen == engine::Engine::Vulkan { hw::Hw { accel: hw::Accel::Vulkan, ..h.clone() } } else { h.clone() };
        let gguf = files.get(&q, &c).await?;
        let gpu = matches!(h.accel, hw::Accel::Cuda { .. } | hw::Accel::Metal | hw::Accel::Vulkan | hw::Accel::Adreno);
        let over_ram = past_ram_note(&h, &q, &gguf, a.ssd, &a.extra);
        let over_ram_launch = over_ram.is_some();
        let ssd_stream = a.ssd || over_ram.is_some();
        if let Some(n) = over_ram {
            eprintln!("terrabeam: {n}");
        }
        let mtp = match (&m.mtp, gpu && !a.no_mtp) {
            (Some(d), true) => Some((files.get_file(&d.file, Some(d.bytes), d.sha256.as_deref(), &c).await?, d.n_max)),
            _ => None,
        };
        let adapter = match &ad {
            Some(x) => Some((x.name.clone(), files.get_file(&x.file, Some(x.bytes), x.sha256.as_deref(), &c).await?, x.scale)),
            None => None,
        };
        let mmproj = match (&m.mmproj, a.no_vision || given(&["--mmproj", "-mm", "--no-mmproj"])) {
            (Some(v), false) => Some(files.get_file(&v.file, Some(v.bytes), v.sha256.as_deref(), &c).await?),
            _ => None,
        };
        let server = match &a.llama_server {
            Some(p) => p.clone(),
            None => {
                let (repo, tag) = llama_src(&m);
                if m.loop_cfg.is_some() && repo == DEFAULT_LLAMA_REPO {
                    eprintln!("terrabeam: warning: {} declares a looped band but its manifest pins upstream llama.cpp; the loop needs a \
                               build with the loop runtime (set llama_repo in tablinum.json, or pass --llama-server)", m.name);
                }
                ensure_llama(&c, &home, &hv, &repo, &tag).await?
            }
        };
        // K/V mean centering for a quantized cache, from the manifest's means file (a user-set LLAMA_KV_MEANS wins)
        let kv_means = match &m.kv_means {
            Some(x) if kv.as_deref().is_some_and(crate::kvcache::is_quantized) && std::env::var_os("LLAMA_KV_MEANS").is_none() => {
                Some((files.get_file(&x.file, Some(x.bytes), x.sha256.as_deref(), &c).await?, x.which.clone().unwrap_or_else(|| "v".into())))
            }
            _ => None,
        };
        // grouped TurboQuant caches store K/V in the model's calibrated bases (a user-set LLAMA_KV_BASIS wins)
        let kv_basis = match (&m.kv_basis, kv.as_deref()) {
            (_, Some(k)) if !crate::kvcache::is_grouped(k) || std::env::var_os("LLAMA_KV_BASIS").is_some() => None,
            (Some(x), Some(_)) => Some(files.get_file(&x.file, Some(x.bytes), x.sha256.as_deref(), &c).await?),
            (None, Some(k)) => bail!("the {k} KV cache needs the model's K/V bases, and {} lists none (kv_basis in tablinum.json, \
                                      or set LLAMA_KV_BASIS); use tbq1_0 / tbq2_0 instead", m.name),
            (_, None) => None,
        };
        if let Some(kv) = kv.as_deref().filter(|k| crate::kvcache::is_turbo(k)) {
            let help = std::process::Command::new(&server).arg("--help").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
            let need = if crate::kvcache::is_grouped(kv) { "tbqg" } else { "tbq" };
            if !help.contains(need) {
                bail!("the {kv} KV cache needs a llama.cpp build with {} caches; {} has none (pass --llama-server, or set \
                       llama_repo in tablinum.json)", if need == "tbqg" { "grouped TurboQuant" } else { "TurboQuant" }, server.display());
            }
            let devs = if matches!(h.accel, hw::Accel::Metal) && metal_tbq4_verified {
                String::new()
            } else {
                let mut probe = std::process::Command::new(&server);
                probe.arg("--list-devices");
                if matches!(h.os, "linux" | "android") {
                    let lp = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
                    let dir = server.parent().unwrap_or(Path::new("."));
                    probe.env("LD_LIBRARY_PATH", format!("{}{}{lp}", dir.display(), if lp.is_empty() { "" } else { ":" }));
                }
                probe.output().ok().filter(|o| o.status.success()).map(|o| format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))).unwrap_or_default()
            };
            metal_tbq4_verified |= matches!(h.accel, hw::Accel::Metal) && is_symmetric_tbq4(kv) && has_metal_tbq4_feature(&devs);
            if !sees_cuda(&devs) && !metal_tbq4_verified {
                eprintln!("terrabeam: note - {} sees no CUDA GPU, so the {kv} KV cache runs on llama.cpp's CPU paths (same answers, \
                           slower); --kv q8_0 or f16 keeps the cache on this build's own kernels", server.display());
            }
        }
        let mut args: Vec<String> = vec![
            "-m".into(), gguf.to_string_lossy().into(), "--jinja".into(), "-c".into(), (ctx as u64 * a.slots as u64).to_string(),
            "--host".into(), "127.0.0.1".into(), "--port".into(), iport.to_string(), "--no-webui".into(), "--alias".into(), m.name.clone(),
        ];
        // the model's own sampling defaults; min_p off unless the manifest sets it (llama.cpp's 0.05 is not part of model cards)
        let mut samp = m.sampling.clone();
        samp.entry("min_p".into()).or_insert(0.0);
        for (k_, v) in &samp {
            let flag = match k_.as_str() { "temperature" => "--temp", "top_p" => "--top-p", "top_k" => "--top-k", "min_p" => "--min-p", "presence_penalty" => "--presence-penalty", "repeat_penalty" => "--repeat-penalty", _ => continue };
            args.extend([flag.to_string(), v.to_string()]);
        }
        if let Some((d, n)) = &mtp {
            args.extend(["-md".into(), d.to_string_lossy().into(), "-ngld".into(), "99".into(), "--spec-type".into(), "draft-mtp".into(),
                "--spec-draft-n-max".into(), n.to_string()]);
        } else {
            args.extend(builtin_mtp_args(a.no_mtp, mmproj.is_some(), &gguf, &a.extra));
        }
        if let Some((_, f, scale)) = &adapter {
            args.extend(["--lora-scaled".into(), format!("{}:{scale}", f.to_string_lossy())]);
        }
        if let Some(ot) = host_ot(&m.host_tensors).filter(|_| gpu && !given(&["-ot", "--override-tensor"])) {
            args.extend(["-ot".into(), ot]);
        }
        if let Some(p) = &mmproj {
            args.extend(["--mmproj".into(), p.to_string_lossy().into()]);
        }
        if let Some(kv) = kv.as_deref().filter(|_| extra_kv.is_none()) {
            args.extend(crate::kvcache::server_args(kv));
            if !given(&["-fa", "--flash-attn"]) {
                args.extend(["-fa".into(), "on".into()]); // a quantized V cache needs flash attention
            }
        }
        if let Some(d) = &kv_dir {
            args.extend(["--slot-save-path".into(), d.to_string_lossy().into()]);
            if ctx <= 262_144 && !given(&["-np", "--parallel"]) {
                args.extend(["-np".into(), "1".into()]); // the saved cache is slot 0's
            }
        }
        if a.slots > 1 && !given(&["-np", "--parallel"]) {
            args.extend(["-np".into(), a.slots.to_string()]);
        }
        args.extend(launch_mem_args(ctx as u64 * a.slots as u64, h.ram_mib, &h.accel, ssd_stream, &args, &a.extra));
        // a mixture-of-experts model larger than the GPU: trunk on the GPU, experts loaded into one NUMA node's RAM
        let moe_plan = if gpu && !h.unified() && !ssd_stream && !a.cpu && !matches!(h.accel, hw::Accel::Adreno) {
            crate::moe::layout(&gguf).and_then(|l| crate::moe::plan(l, h.vram_free_mib(), h.ram_avail_mib,
                moe_reserve_mib(planned, ctx, kv.as_deref(), kv_in_ram, a.slots), &crate::moe::nodes()))
        } else {
            None
        };
        if let Some(p) = &moe_plan {
            let help = std::process::Command::new(&server).arg("--help").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
            args.extend(crate::moe::server_args(p, help.contains("--load-mode"), &a.extra));
            let gb = |b: u64| b as f64 / 1e9;
            eprintln!("terrabeam: mixture of experts larger than the GPU: trunk {:.1} GB on the GPU, experts {:.1} GB in RAM{}{}, prompt batch {}",
                gb(p.layout.other_bytes), gb(p.layout.expert_bytes),
                p.node.as_ref().map(|n| format!(" on NUMA node {} ({} cores)", n.id, n.cores)).unwrap_or_default(),
                if p.load { ", loaded for the fast CPU kernels" } else { ", mapped (more than RAM holds)" }, p.ubatch);
        }
        if metal_tbq4_verified && h.ram_mib <= 16 * 1024 && over_ram_launch && ctx >= 131_072 {
            args.extend(metal_tbq4_batch_args(&args, &a.extra));
        }
        if let Some(s) = m.stretch_at(ctx as u64).filter(|_| !given(&["--rope-scaling"])) {
            args.extend(llama_stretch_args(&s));
        }
        args.extend(a.extra.iter().cloned());
        let bindir = server.parent().unwrap_or(Path::new(".")).to_path_buf();
        let mut cmd = Launch {
            prefix: moe_plan.as_ref().and_then(crate::moe::numactl_prefix).unwrap_or_default(),
            prog: server.clone(),
            args,
            env: vec![],
            log: logf.join("llama-server.log"),
        };
        if let Some((f, which)) = &kv_means {
            cmd.env("LLAMA_KV_MEANS", f).env("LLAMA_KV_MEANS_WHICH", which);
            eprintln!("terrabeam: {} cache centered on the model's {which} means ({})", kv.as_deref().unwrap_or("f16"), f.display());
        }
        if let Some(f) = &kv_basis {
            cmd.env("LLAMA_KV_BASIS", f);
            eprintln!("terrabeam: {} cache in the model's calibrated K/V bases ({})", kv.as_deref().unwrap_or("f16"), f.display());
        }
        if let Some(kh) = m.kv_host.as_ref().filter(|_| kv_in_ram) {
            for (k_, v) in &kh.env {
                cmd.env(k_, v);
            }
            eprintln!("terrabeam: KV cache in system RAM, read in place by the GPU ({})",
                kh.env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" "));
        }
        if matches!(h.os, "linux" | "android") {
            let lp = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", format!("{}{}{lp}", bindir.display(), if lp.is_empty() { "" } else { ":" }));
        }
        let child = cmd.spawn()?;
        eprintln!("terrabeam: starting llama-server ({}{}), log {}", q.name, if mtp.is_some() { " + MTP draft" } else { "" }, logf.join("llama-server.log").display());
        let label = match &adapter {
            Some((n, _, _)) => format!("{} ({} + {n})", m.name, q.name),
            None => format!("{} ({})", m.name, q.name),
        };
        // the prompt batch of a mixture-of-experts launch steps down when its compute buffer does not fit
        relaunch = moe_plan.is_some().then_some(cmd);
        (child, label, logf.join("llama-server.log"))
    };
    let upstream = format!("http://127.0.0.1:{iport}");
    let t0 = Instant::now();
    // a Python engine downloads its weights on the first run: allow longer
    let limit = if chosen.is_hf() || chosen == engine::Engine::Custom { 3 * 3600 } else { 1800 };
    // a runtime preset goes by its own name in the messages (koboldcpp, ollama, ...), not "custom"
    let ename = rt.filter(|_| chosen == engine::Engine::Custom).map(|r| r.name).unwrap_or(chosen.name());
    loop {
        if let Some(st) = child.try_wait()? {
            let oom = crate::moe::compute_oom(&std::fs::read_to_string(&server_log).unwrap_or_default());
            if let Some(l) = relaunch.as_mut().filter(|_| oom) {
                if let Some(ub) = crate::moe::halve_ubatch(&mut l.args) {
                    eprintln!("terrabeam: the prompt batch's compute buffer does not fit in VRAM beside the cache; retrying with batch {ub}");
                    child = l.spawn()?;
                    continue;
                }
            }
            bail!("{ename} exited ({st}) while loading; see {}", server_log.display());
        }
        let up = match chosen {
            engine::Engine::Custom => runtime::ready(&c, &upstream).await,
            _ => c.get(format!("{upstream}/health")).timeout(Duration::from_secs(2)).send().await.map(|r| r.status().is_success()).unwrap_or(false),
        };
        if up {
            break;
        }
        if t0.elapsed() > Duration::from_secs(limit) {
            bail!("{ename} did not become ready in {} min; see {}", limit / 60, server_log.display());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    if let Some(w) = &rt_after {
        eprintln!("terrabeam: {}", w.join(" "));
        let log = std::fs::OpenOptions::new().append(true).open(&server_log)?;
        let st = tokio::process::Command::new(&w[0]).args(&w[1..]).envs(rt_env.iter().cloned()).stdout(log.try_clone()?).stderr(log).status().await
            .with_context(|| format!("run {}", w[0]))?;
        if !st.success() {
            engine::stop_group(&mut child).await;
            bail!("{} failed ({st}); see {}", w.join(" "), server_log.display());
        }
    }
    let mem = Arc::new(memory::Memory::open(&home, a.lib.memory));
    let spec = adapter_harness.as_ref().or(m.harness.as_ref());
    let hh = with_spec(&a.harness, spec);
    let ledger = load_ledger(&c, &home, &hh, &mem).await?;
    let mut px = build_px(upstream, lib, format, k, label, mem, &hh, spec, true, ledger)?;
    if chosen.is_hf() {
        px.served = Some(m.name.clone());
    }
    if rt_served.is_some() {
        px.served = rt_served.clone();
    }
    if let Some(d) = &kv_dir {
        let kd = crate::kvdisk::KvDisk::new(d.clone(), a.kv_disk_min, a.kv_disk_gb << 30)?;
        eprintln!("terrabeam: kv-disk: conversations from {} tokens kept in {} (up to {} GB)", a.kv_disk_min, d.display(), a.kv_disk_gb);
        px.kvdisk = Some(Arc::new(kd));
    }
    let res = serve_px(Arc::new(px), &a.host, a.port, Some(&mut child)).await;
    if chosen.is_hf() || chosen == engine::Engine::Custom {
        engine::stop_group(&mut child).await;
    }
    child.kill().await.ok(); // also on SIGTERM: a stopped runner must not leave its llama-server behind
    res
}

fn check_slot_args(kv_disk: bool, slots: u32) -> Result<()> {
    if kv_disk && slots > 1 {
        bail!("--kv-disk keeps one conversation's cache on disk; it cannot be used with --slots {slots}");
    }
    Ok(())
}

fn llama_server_engine(engine: engine::Engine) -> bool {
    matches!(engine, engine::Engine::LlamaCpp | engine::Engine::Vulkan)
}

fn slots_note(engine: engine::Engine, slots: u32) -> Option<String> {
    (slots > 1 && !llama_server_engine(engine)).then(|| format!("--slots applies to llama.cpp; {} batches requests on its own", engine.name()))
}

/// Installed Python engines, the Vulkan loader and the GPUs' compute capability, for `terrabeam engines`.
pub fn print_engine_env(env: &engine::Env) {
    let py: Vec<String> = env.installed.iter().map(|i| format!("{} {} ({})", i.engine.name(), i.version, i.python.display())).collect();
    println!(
        "installed: {}; Vulkan loader: {}{}",
        if py.is_empty() { "no vLLM / SGLang (terrabeam engines install vllm|sglang, or TERRABEAM_VLLM / TERRABEAM_SGLANG=<python>)".to_string() } else { py.join(", ") },
        if env.vulkan { "yes" } else { "no" },
        if env.sm.is_empty() { String::new() } else { format!("; compute capability {}", env.sm.iter().map(|s| format!("{}.{}", s.0, s.1)).collect::<Vec<_>>().join(", ")) }
    );
    if !env.arc.is_empty() || env.xe.is_some() {
        println!(
            "Intel Arc: {}; xe-serve: {}",
            if env.arc.is_empty() { "no Xe2 GPU".to_string() } else {
                env.arc.iter().map(|g| format!("{}{}", g.name, g.vram_gib.map(|v| format!(" {v:.1} GiB")).unwrap_or_default())).collect::<Vec<_>>().join(", ")
            },
            env.xe.as_ref().map(|x| format!("{} ({})", x.version, x.bin.display())).unwrap_or_else(|| "not built (terrabeam engines install xe-serve)".into())
        );
    }
}

/// llama-server options for a stretch (YaRN: `--rope-scaling yarn --rope-scale F --yarn-orig-ctx N`).
fn llama_stretch_args(s: &crate::manifest::Stretch) -> Vec<String> {
    vec!["--rope-scaling".into(), s.method.clone(), "--rope-scale".into(), s.factor.to_string(), "--yarn-orig-ctx".into(), s.native.to_string()]
}

/// A Hugging Face model's config.json (a local folder works too: vLLM and SGLang take one as the model).
async fn hf_config(c: &reqwest::Client, repo: &str, revision: &str) -> Result<serde_json::Value> {
    let local = Path::new(repo).join("config.json");
    if local.is_file() {
        return Ok(serde_json::from_str(&std::fs::read_to_string(&local)?)?);
    }
    let url = fetch::hf_url(repo, false, revision, "config.json");
    fetch::get_json(c, &url).await
}

/// Every file of a Hugging Face model repo in `<home>/hf/<owner>--<name>` (resumed: files already there at the right size are
/// kept). xe-serve loads a checkpoint folder, not a repo id. A local folder is used as it is.
async fn fetch_hf_snapshot(c: &reqwest::Client, home: &Path, repo: &str, revision: &str) -> Result<PathBuf> {
    if Path::new(repo).is_dir() {
        return Ok(PathBuf::from(repo));
    }
    let dir = home.join("hf").join(repo.replace('/', "--"));
    let files = fetch::hf_tree(c, repo, false, revision, "").await?;
    anyhow::ensure!(!files.is_empty(), "{repo} has no files");
    let total: u64 = files.iter().map(|f| f.size).sum();
    eprintln!("terrabeam: {repo}: {} files, {:.1} GB -> {}", files.len(), total as f64 / 1e9, dir.display());
    for f in &files {
        let dest = dir.join(&f.path);
        if dest.metadata().map(|m| m.len() == f.size).unwrap_or(false) {
            continue;
        }
        fetch::download(c, &fetch::hf_url(repo, false, revision, &f.path), &dest, Some(f.size), None).await?;
    }
    Ok(dir)
}

/// The quant `--ssd` runs when none is given: Q4_K_M (the usual quality / speed point), else the best automatic one.
/// `llama-server --list-devices` lists a CUDA device ("  CUDA0: NVIDIA ...")
fn sees_cuda(list: &str) -> bool {
    list.lines().any(|l| l.trim_start().starts_with("CUDA") && l.contains(':'))
}

fn ssd_quant(m: &Manifest) -> &Quant {
    m.quants.iter().find(|q| q.name.ends_with("Q4_K_M")).or_else(|| m.quants.iter().find(|q| q.auto)).unwrap_or(&m.quants[0])
}

/// When the model's part outside VRAM is larger than the RAM available: llama.cpp maps the file and the page cache holds what
/// fits, the rest is read from the disk as it runs. Says how much, from which disk, and what to expect; None when it fits.
fn past_ram_note(h: &hw::Hw, q: &Quant, gguf: &Path, ssd: bool, extra: &[String]) -> Option<String> {
    let gb = |b: u64| b as f64 / 1e9;
    let on_gpu = if h.gpus.is_empty() || h.unified() { 0 } else { (h.vram_free_mib() * 1024 * 1024).min(q.gpu_bytes()) };
    let in_ram = q.bytes.saturating_sub(on_gpu);
    let avail = (if h.ram_avail_mib > 0 { h.ram_avail_mib } else { h.ram_mib }) * 1024 * 1024 * 9 / 10;
    if in_ram <= avail {
        return None;
    }
    let (disk, dev) = hw::disk_of(gguf);
    let mut n = format!("{} needs {:.1} GB outside VRAM and {:.1} GB of RAM is free: llama.cpp reads the other {:.1} GB from the {}{} as it runs",
        q.name, gb(in_ram), gb(avail), gb(in_ram - avail), disk.name(), if dev.is_empty() { String::new() } else { format!(" ({dev})") });
    n.push_str(match disk {
        hw::Disk::Hdd => "; a hard disk is far too slow for this (well under 1 token/s): put the model on an SSD (TERRABEAM_HOME)",
        hw::Disk::Pmem | hw::Disk::Nvme => "; slower than RAM, workable for MoE models (only the active experts are read per token)",
        _ => "; slower than RAM (MoE models fare best)",
    });
    if !ssd {
        n.push_str("; --ssd chooses this on purpose");
    }
    if extra.iter().any(|x| x == "--mlock" || x == "--no-mmap" || x == "-dio" || x == "--direct-io") {
        n.push_str("; --mlock / --no-mmap / --direct-io load the whole file into memory: drop them to stream from the disk");
    }
    Some(n)
}

/// A llama-server launch that can be started again (a mixture-of-experts launch retries with a smaller prompt batch).
struct Launch {
    /// e.g. numactl pinning to one NUMA node
    prefix: Vec<String>,
    prog: PathBuf,
    args: Vec<String>,
    env: Vec<(String, String)>,
    log: PathBuf,
}

impl Launch {
    fn env(&mut self, k: impl Into<String>, v: impl AsRef<std::ffi::OsStr>) -> &mut Self {
        self.env.push((k.into(), v.as_ref().to_string_lossy().into_owned()));
        self
    }
    /// Start it; an earlier log is kept as `<log>.prev.log`.
    fn spawn(&self) -> Result<tokio::process::Child> {
        if self.log.exists() {
            let _ = std::fs::rename(&self.log, self.log.with_extension("prev.log"));
        }
        let log = std::fs::File::create(&self.log)?;
        let mut cmd = match self.prefix.split_first() {
            Some((p, rest)) => {
                let mut c = tokio::process::Command::new(p);
                c.args(rest).arg(&self.prog);
                c
            }
            None => tokio::process::Command::new(&self.prog),
        };
        cmd.args(&self.args).envs(self.env.iter().map(|(k, v)| (k.as_str(), v.as_str()))).stdout(log.try_clone()?).stderr(log).kill_on_drop(true);
        cmd.spawn().with_context(|| format!("start {}", self.prog.display()))
    }
}

/// `-ot` value that keeps the manifest's host tensors in system RAM ("pat1=CPU,pat2=CPU"); None when there are none.
fn host_ot(patterns: &[String]) -> Option<String> {
    (!patterns.is_empty()).then(|| patterns.iter().map(|p| format!("{p}=CPU")).collect::<Vec<_>>().join(","))
}

fn launch_mem_args(ctx: u64, ram_mib: u64, accel: &hw::Accel, ssd_stream: bool, existing: &[String], extra: &[String]) -> Vec<String> {
    if ssd_stream {
        ssd_offload_args(ram_mib, accel, existing, extra)
    } else {
        long_ctx_args(ctx, ram_mib, existing, extra)
    }
}

fn moe_reserve_mib(m: &Manifest, ctx: u32, kv: Option<&str>, host: bool, slots: u32) -> u64 {
    let extra_slots = slots.saturating_sub(1) as u64;
    let per_token = if host {
        m.kv_host.as_ref().map(|k| k.gpu_bytes_per_token)
    } else {
        crate::kvcache::bytes_per_token(&m.ctx_bytes_per_token, kv.unwrap_or("f16"))
    };
    let extra_bytes = per_token.unwrap_or(0).saturating_mul(ctx as u64).saturating_mul(extra_slots);
    2048 + extra_bytes.div_ceil(1024 * 1024)
}

fn env_nonempty(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

fn metal_tbq4_batch_args(existing: &[String], extra: &[String]) -> Vec<String> {
    metal_tbq4_batch_args_with_env(existing, extra, env_nonempty("LLAMA_ARG_BATCH"), env_nonempty("LLAMA_ARG_UBATCH"))
}

fn metal_tbq4_batch_args_with_env(existing: &[String], extra: &[String], batch_env: bool, ubatch_env: bool) -> Vec<String> {
    let has = |names: &[&str]| existing.iter().chain(extra.iter()).any(|x| {
        names.contains(&x.as_str()) || names.iter().any(|n| x.starts_with(&format!("{n}=")))
    });
    let mut out = Vec::new();
    if !batch_env && !has(&["-b", "--batch-size"]) { out.extend(["-b".into(), "512".into()]); }
    if !ubatch_env && !has(&["-ub", "--ubatch-size"]) { out.extend(["-ub".into(), "64".into()]); }
    out
}

/// llama-server options for a long context (> 256K), unless given after `--`: one slot (the whole context for one
/// conversation, not split between parallel slots) and a host-RAM prompt cache large enough to keep a few long prompts.
/// No `--cache-reuse`: hybrid (recurrent) models cannot shift their cache; llama.cpp reuses it only when a new prompt extends
/// the cached one, or from its context checkpoints.
fn long_ctx_args(ctx: u64, ram_mib: u64, existing: &[String], extra: &[String]) -> Vec<String> {
    let mut out = vec![];
    if ctx <= 262_144 {
        return out;
    }
    let has = |names: &[&str]| existing.iter().chain(extra.iter()).any(|x| names.contains(&x.as_str()) || names.iter().any(|n| x.starts_with(&format!("{n}="))));
    if !has(&["-np", "--parallel"]) {
        out.extend(["-np".to_string(), "1".to_string()]);
    }
    if !has(&["-cram", "--cache-ram"]) {
        out.extend(["--cache-ram".to_string(), (ram_mib / 4).clamp(2048, 32768).to_string()]);
    }
    out
}

fn builtin_mtp_args(no_mtp: bool, has_mmproj: bool, gguf: &Path, extra: &[String]) -> Vec<String> {
    let has_any = |names: &[&str]| {
        extra.iter().any(|x| names.contains(&x.as_str()) || names.iter().any(|n| x.starts_with(&format!("{n}="))))
    };
    let has_vision = has_mmproj || has_any(&["-mm", "--mmproj", "-mmu", "--mmproj-url"]);
    let has_ext_draft = has_any(&[
        "-md", "--model-draft", "--spec-draft-model",
        "-hfmd", "-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf",
        "-hffd", "--hf-file-draft",
    ]);
    if no_mtp || has_vision || has_ext_draft || has_any(&["--spec-type"]) || !gguf_has_nextn_mtp(gguf) {
        return vec![];
    }
    let mut out = vec!["--spec-type".to_string(), "ngram-mod,draft-mtp".to_string()];
    if !has_any(&["--spec-draft-n-max"]) {
        out.extend(["--spec-draft-n-max".to_string(), "3".to_string()]);
    }
    out
}

/// Detect verified baked-in Qwen4 (`qwen4exp` / `qwen4`) MTP support by checking GGUF architecture, positive
/// `nextn_predict_layers`, and required NextN tensors across GGUF split files (using buffered relative seeks).
fn gguf_has_nextn_mtp(path: &Path) -> bool {
    use std::io::{BufReader, Read};

    struct NextnPart {
        arch: Option<String>,
        nextn_layers: i64,
        has_eh_proj: bool,
        has_enorm: bool,
        has_hnorm: bool,
    }

    fn read_u32(r: &mut BufReader<std::fs::File>) -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }
    fn read_u64(r: &mut BufReader<std::fs::File>) -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }
    fn skip(r: &mut BufReader<std::fs::File>, n: u64) -> Option<()> {
        r.seek_relative(i64::try_from(n).ok()?).ok()
    }
    fn read_small_str(r: &mut BufReader<std::fs::File>, max_len: u64) -> Option<Option<String>> {
        let len = read_u64(r)?;
        if len <= max_len {
            let mut buf = vec![0u8; len as usize];
            r.read_exact(&mut buf).ok()?;
            Some(String::from_utf8(buf).ok())
        } else {
            skip(r, len)?;
            Some(None)
        }
    }
    fn scalar_width(ty: u32) -> Option<u64> {
        match ty {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        }
    }
    fn skip_val(r: &mut BufReader<std::fs::File>, ty: u32, depth: u8) -> Option<()> {
        if depth > 8 {
            return None;
        }
        if let Some(w) = scalar_width(ty) {
            return skip(r, w);
        }
        match ty {
            8 => {
                let len = read_u64(r)?;
                skip(r, len)
            }
            9 => {
                let elem = read_u32(r)?;
                let count = read_u64(r)?;
                if count > 10_000_000 {
                    return None;
                }
                if let Some(w) = scalar_width(elem) {
                    return skip(r, count.checked_mul(w)?);
                }
                for _ in 0..count {
                    skip_val(r, elem, depth + 1)?;
                }
                Some(())
            }
            _ => None,
        }
    }
    fn parse_part(p: &Path, check_kv: bool) -> Option<NextnPart> {
        let f = std::fs::File::open(p).ok()?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).ok()?;
        if &magic != b"GGUF" {
            return None;
        }
        read_u32(&mut r).filter(|&v| v == 2 || v == 3)?;
        let tensors = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;
        let mut out = NextnPart { arch: None, nextn_layers: 0, has_eh_proj: false, has_enorm: false, has_hnorm: false };
        for _ in 0..kv_count.min(16_384) {
            let key = read_small_str(&mut r, 256)?;
            let ty = read_u32(&mut r)?;
            if check_kv && key.as_deref() == Some("general.architecture") && ty == 8 {
                out.arch = read_small_str(&mut r, 64)?;
                continue;
            }
            if check_kv && key.as_deref().is_some_and(|k| k.ends_with(".nextn_predict_layers")) {
                let n = match ty {
                    4 => read_u32(&mut r).map(|v| v as i64),
                    5 => read_u32(&mut r).map(|v| (v as i32) as i64),
                    10 => read_u64(&mut r).and_then(|v| i64::try_from(v).ok()),
                    11 => read_u64(&mut r).map(|v| v as i64),
                    _ => {
                        skip_val(&mut r, ty, 0)?;
                        continue;
                    }
                };
                if let Some(v) = n {
                    out.nextn_layers = out.nextn_layers.max(v);
                }
                continue;
            }
            skip_val(&mut r, ty, 0)?;
        }
        if check_kv && (!matches!(out.arch.as_deref(), Some("qwen4exp" | "qwen4")) || out.nextn_layers <= 0) {
            return Some(out);
        }
        for _ in 0..tensors.min(65_536) {
            let name = read_small_str(&mut r, 256)?;
            let ndims = read_u32(&mut r)?;
            skip(&mut r, u64::from(ndims).checked_mul(8)? + 12)?;
            if let Some(t) = name.as_deref() {
                if t.ends_with(".nextn.eh_proj.weight") || t == "nextn.eh_proj.weight" {
                    out.has_eh_proj = true;
                } else if t.ends_with(".nextn.enorm.weight") || t == "nextn.enorm.weight" {
                    out.has_enorm = true;
                } else if t.ends_with(".nextn.hnorm.weight") || t == "nextn.hnorm.weight" {
                    out.has_hnorm = true;
                }
                if out.has_eh_proj && out.has_enorm && out.has_hnorm {
                    break;
                }
            }
        }
        Some(out)
    }

    let Some(first) = parse_part(path, true) else {
        return false;
    };
    if !matches!(first.arch.as_deref(), Some("qwen4exp" | "qwen4")) || first.nextn_layers <= 0 {
        return false;
    }
    let (mut eh, mut en, mut hn) = (first.has_eh_proj, first.has_enorm, first.has_hnorm);
    if eh && en && hn {
        return true;
    }
    if let (Some(dir), Some(fname)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) {
        for part in split_parts(fname).into_iter().skip(1) {
            if let Some(p) = parse_part(&dir.join(part), false) {
                eh |= p.has_eh_proj;
                en |= p.has_enorm;
                hn |= p.has_hnorm;
                if eh && en && hn {
                    return true;
                }
            }
        }
    }
    false
}

/// llama-server options for SSD-offloaded / over-RAM models: keep weights memory-mapped, read sparse/engram
/// tensors lazily on demand, skip private `CPU_REPACK` heap duplication, and cap prompt-cache / parallel slots.
/// On unified-memory Snapdragon Adreno, keep `-ngl 0` so OpenCL does not allocate gigabytes of extra buffers on the same bus.
fn ssd_offload_args(ram_mib: u64, accel: &hw::Accel, existing: &[String], extra: &[String]) -> Vec<String> {
    let mut out = vec![];
    let has = |names: &[&str]| {
        existing.iter().chain(extra.iter()).any(|x| {
            names.contains(&x.as_str()) || names.iter().any(|n| x.starts_with(&format!("{n}=")))
        })
    };
    if !has(&["-lm", "--load-mode"]) {
        out.extend(["--load-mode".to_string(), "mmap".to_string()]);
    }
    if !has(&["-lzm", "--lazy-mode"]) {
        out.extend(["--lazy-mode".to_string(), "on".to_string()]);
    }
    if !has(&["--no-repack"]) {
        out.push("--no-repack".to_string());
    }
    if !has(&["-np", "--parallel"]) {
        out.extend(["-np".to_string(), "1".to_string()]);
    }
    if !has(&["-cram", "--cache-ram"]) {
        let cram = if ram_mib <= 20_480 { 512 } else { (ram_mib / 8).clamp(512, 4096) };
        out.extend(["--cache-ram".to_string(), cram.to_string()]);
    }
    if matches!(accel, hw::Accel::Adreno) && !has(&["-ngl", "--n-gpu-layers", "--gpu-layers"]) {
        out.extend(["-ngl".to_string(), "0".to_string()]);
    }
    out
}

/// Where the model's files come from: a local folder/file or an HF repo.
enum Files {
    Local(PathBuf),
    Hf { repo: String, revision: String, dir: PathBuf },
}

impl Files {
    async fn get(&self, q: &Quant, c: &reqwest::Client) -> Result<PathBuf> {
        // split GGUFs (name-00001-of-0000N.gguf): fetch every part, return the first
        let parts = split_parts(&q.file);
        let single = parts.len() == 1;
        let mut first = None;
        for (i, p) in parts.iter().enumerate() {
            let path = self.get_file(p, if single { Some(q.bytes) } else { None }, if single { q.sha256.as_deref() } else { None }, c).await?;
            if i == 0 {
                first = Some(path);
            }
        }
        Ok(first.unwrap())
    }
    async fn get_file(&self, file: &str, size: Option<u64>, sha: Option<&str>, c: &reqwest::Client) -> Result<PathBuf> {
        match self {
            Files::Local(d) => {
                let p = if d.is_file() { d.clone() } else { d.join(file) };
                anyhow::ensure!(p.exists(), "{} missing", p.display());
                Ok(p)
            }
            Files::Hf { repo, revision, dir } => fetch::download(c, &fetch::hf_url(repo, false, revision, file), &dir.join(file), size, sha).await,
        }
    }
}

/// "...-00001-of-00003.gguf" -> every part; anything else -> itself
pub(crate) fn split_parts(file: &str) -> Vec<String> {
    if let Some(i) = file.rfind("-of-") {
        let (head, tail) = file.split_at(i);
        let n = head.rsplit('-').next().and_then(|x| x.parse::<u32>().ok());
        let total = tail[4..].strip_suffix(".gguf").and_then(|x| x.parse::<u32>().ok());
        if let (Some(1), Some(total)) = (n, total) {
            if total > 1 && head.len() >= 5 {
                let base = &head[..head.len() - 5];
                return (1..=total).map(|k| format!("{base}{k:05}-of-{total:05}.gguf")).collect();
            }
        }
    }
    vec![file.to_string()]
}

/// tablinum.json when the model has one; otherwise a manifest built from the .gguf files (any model on Hugging Face).
async fn resolve_model(c: &reqwest::Client, home: &Path, a: &RunArgs) -> Result<(Manifest, Files)> {
    let p = Path::new(&a.model);
    if p.is_file() && a.model.ends_with(".gguf") {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let q = Quant { name: quant_of(&name).unwrap_or("local".into()), file: p.file_name().unwrap().to_string_lossy().into(), bytes: std::fs::metadata(p)?.len(), sha256: None, auto: true, host_bytes: 0 };
        return Ok((generic_manifest(&name, vec![q]), Files::Local(p.to_path_buf())));
    }
    if p.is_dir() {
        let m: Manifest = serde_json::from_str(&std::fs::read_to_string(p.join("tablinum.json")).context("tablinum.json")?)?;
        return Ok((m, Files::Local(p.to_path_buf())));
    }
    let dir = home.join("models").join(a.model.replace('/', "--"));
    std::fs::create_dir_all(&dir)?;
    let files = Files::Hf { repo: a.model.clone(), revision: a.revision.clone(), dir: dir.clone() };
    let url = fetch::hf_url(&a.model, false, &a.revision, "tablinum.json");
    if let Ok(r) = c.get(&url).send().await.and_then(|r| r.error_for_status()) {
        let b = r.bytes().await?;
        std::fs::write(dir.join("tablinum.json"), &b)?;
        return Ok((serde_json::from_slice(&b).context("parse tablinum.json")?, files));
    }
    // any GGUF repo
    let tree = fetch::hf_tree(c, &a.model, false, &a.revision, "").await.with_context(|| format!("{} not found on Hugging Face", a.model))?;
    let mut qs: Vec<Quant> = vec![];
    for f in tree.iter().filter(|f| f.path.ends_with(".gguf") && !f.path.to_lowercase().contains("mmproj")) {
        let parts = split_parts(&f.path);
        if f.path.contains("-of-") && parts[0] != f.path {
            continue; // parts 2..N are fetched with part 1
        }
        let bytes: u64 = if parts.len() > 1 { tree.iter().filter(|g| parts.contains(&g.path)).map(|g| g.size).sum() } else { f.size };
        let stem = f.path.rsplit('/').next().unwrap_or(&f.path).trim_end_matches(".gguf");
        let name = quant_of(stem).unwrap_or_else(|| stem.to_string());
        let auto = !matches!(name.as_str(), "BF16" | "F16" | "F32");
        qs.push(Quant { name, file: f.path.clone(), bytes, sha256: if parts.len() > 1 { None } else { f.sha256.clone() }, auto, host_bytes: 0 });
    }
    anyhow::ensure!(!qs.is_empty(), "{} has no tablinum.json and no .gguf files", a.model);
    qs.sort_by(|x, y| y.bytes.cmp(&x.bytes)); // biggest (best) first
    let name = a.model.rsplit('/').next().unwrap_or(&a.model).trim_end_matches("-GGUF").trim_end_matches("-gguf").to_string();
    let mut m = generic_manifest(&name, qs);
    // a vision projector in the repo (mmproj-*.gguf): the F16 one when there are several, else the first
    let mut mm: Vec<_> = tree.iter().filter(|f| f.path.ends_with(".gguf") && f.path.to_lowercase().contains("mmproj")).collect();
    mm.sort_by_key(|f| !f.path.to_uppercase().contains("F16"));
    m.mmproj = mm.first().map(|f| FileSpec { file: f.path.clone(), bytes: f.size, sha256: f.sha256.clone() });
    Ok((m, files))
}

fn generic_manifest(name: &str, quants: Vec<Quant>) -> Manifest {
    Manifest {
        schema: 1, name: name.to_string(), stage: None, mission: None,
        llama_cpp: DEFAULT_LLAMA_TAG.into(), llama_repo: None, quants, mtp: None, context: 32768, max_context: None,
        ctx_bytes_per_token: Default::default(), ctx_bytes_per_token_per_gpu: None, stretch: None,
        sampling: Default::default(), // llama-server uses the model's own recommended sampling from the GGUF when present
        loop_cfg: None,
        formats: Default::default(),
        engines: Default::default(),
        engram: Some(EngramSpec::default()),
        harness: None,
        adapters: vec![],
        host_tensors: vec![],
        mmproj: None,
        kv_means: None,
        kv_basis: None,
        kv_auto: vec![],
        kv_host: None,
    }
}

fn quant_of(stem: &str) -> Option<String> {
    let up = stem.to_uppercase();
    let pats = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL",
        "Q2_K_L", "Q2_K_XL", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q3_K_XL", "Q4_K_S", "Q4_K_M", "Q4_K_L", "Q4_K_XL", "Q4_0", "Q4_1",
        "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q5_K_XL", "Q5_0", "Q6_K_L", "Q6_K_XL", "Q6_K", "Q8_K_XL", "Q8_0", "MXFP4", "BF16", "F16", "F32"];
    let mut best: Option<&str> = None;
    for p in pats {
        if up.contains(p) && best.is_none_or(|b| p.len() > b.len()) {
            best = Some(p);
        }
    }
    best.map(|b| if up.contains(&format!("UD-{b}")) { format!("UD-{b}") } else { b.to_string() })
}

/// Best quant that fits: on a GPU the best one that fits in VRAM with ~1.5 GB for KV/compute, else Q4_K_M (hybrid/CPU);
/// on CPU Q4_K_M (decode speed tracks bytes) when RAM allows, else the largest that fits half the RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtxArg {
    Tokens(u32),
    Max,
}

fn check_ctx(s: &str) -> std::result::Result<String, String> {
    parse_ctx(s).map(|_| s.to_string())
}

fn is_auto(s: &str) -> bool {
    s.trim().eq_ignore_ascii_case("auto")
}

fn check_ledger_window(s: &str) -> std::result::Result<String, String> {
    if is_auto(s) { Ok(s.to_string()) } else { check_ctx(s) }
}

fn check_ledger_run_window(s: &str) -> std::result::Result<String, String> {
    if s.trim().eq_ignore_ascii_case("off") {
        return Ok(s.to_string());
    }
    match parse_ctx(s)? {
        CtxArg::Tokens(_) => Ok(s.to_string()),
        CtxArg::Max => Err(format!("--ledger-run-window {s}: use a number of tokens, 128K or 2M, or off")),
    }
}

pub fn parse_ctx(s: &str) -> std::result::Result<CtxArg, String> {
    let t = s.trim().to_ascii_lowercase();
    if t == "max" {
        return Ok(CtxArg::Max);
    }
    let (num, mul) = match t.chars().last() {
        Some('k') => (&t[..t.len() - 1], 1024f64),
        Some('m') => (&t[..t.len() - 1], 1_048_576f64),
        _ => (t.as_str(), 1f64),
    };
    let v: f64 = num.parse().map_err(|_| format!("--ctx {s}: a number of tokens, 128K, 2M or max"))?;
    let n = (v * mul).round();
    if !(n >= 512.0 && n <= u32::MAX as f64) {
        return Err(format!("--ctx {s}: out of range"));
    }
    Ok(CtxArg::Tokens(n as u32))
}

/// What runs: the quant, the context and the KV cache type (None = llama.cpp's default, f16), and a line explaining it.
#[derive(Debug)]
pub struct Fit<'a> {
    pub quant: &'a Quant,
    pub ctx: u32,
    pub kv: Option<String>,
    pub note: Option<String>,
    /// the KV cache in system RAM (manifest kv_host)
    pub host: bool,
}

const NATIVE_CTX: u32 = 131_072;
const CTX_STEP: u64 = 65_536;

/// Memory terrabeam may plan with, MiB: free VRAM (all GPUs) less ~1 GiB per GPU for the CUDA context and compute buffers and
/// a 5% margin; without a GPU, 80% of the available RAM less 2 GiB. 0 = unknown (Vulkan reports no VRAM).
fn budget_mib(h: &hw::Hw) -> (u64, String) {
    if !h.gpus.is_empty() {
        let free = h.vram_free_mib();
        let what = if h.gpu_free_mib.len() == h.gpus.len() { "free" } else { "total" };
        return ((free * 95 / 100).saturating_sub(1024 * h.gpus.len() as u64), format!("{:.1} GB {what} VRAM", free as f64 / 1024.0));
    }
    let avail = if h.ram_avail_mib > 0 { h.ram_avail_mib } else { h.ram_mib };
    ((avail * 80 / 100).saturating_sub(2048), format!("{:.0} GB available RAM", avail as f64 / 1024.0))
}

/// The quant, the KV cache type and the context, fitted to this machine when the manifest gives the memory per token of
/// context. `want` None = the longest context that fits (up to the manifest's max_context), with the quant that reaches it
/// (the better quant on ties; Lite-Beam rungs only when no other quant reaches the native 128K) and an f16 cache when that
/// still fits, else q8_0. `want` Some(n) = n tokens with the best quant and cache type that fit; when nothing does, n is kept
/// and llama.cpp keeps part of the model in RAM. `fixed` = the user's quant, `kv_user` = the user's cache type.
pub fn plan_fit<'a>(m: &'a Manifest, h: &hw::Hw, want: Option<u32>, fixed: Option<&'a Quant>, kv_user: Option<&str>) -> Fit<'a> {
    plan_fit_slots(m, h, want, fixed, kv_user, 1)
}

fn plan_fit_slots<'a>(m: &'a Manifest, h: &hw::Hw, want: Option<u32>, fixed: Option<&'a Quant>, kv_user: Option<&str>, slots: u32) -> Fit<'a> {
    let slots = slots.max(1) as u64;
    // fitting freely stays inside the native window; a longer context asked for may use the manifest's stretch
    let maxc = match want {
        Some(n) if n > m.unstretched() => m.longest(),
        _ => m.unstretched(),
    };
    let base = |ctx: u32, note: Option<String>| Fit {
        quant: fixed.unwrap_or_else(|| pick_quant(m, h)), ctx, kv: kv_user.map(String::from), note, host: false,
    };
    let (budget, what) = budget_mib(h);
    // per token of context: the KV cache etc. (split across the GPUs) plus, on every GPU after the first, its own copy of the
    // per-GPU work buffers
    let extra_gpus = h.gpus.len().saturating_sub(1) as u64;
    let per_gpu = m.ctx_bytes_per_token_per_gpu.unwrap_or(0);
    let per = |kv: &str| crate::kvcache::bytes_per_token(&m.ctx_bytes_per_token, kv).map(|p| p + extra_gpus * per_gpu);
    if m.ctx_bytes_per_token.get("f16").is_none() || budget == 0 {
        return base(want.unwrap_or(m.context), None);
    }
    let mib = |b: u64| b / (1024 * 1024);
    // the user's cache type, else the manifest's candidates best first (f16, q8_0 by default); the TurboQuant caches only on
    // an NVIDIA machine (their fast kernels are CUDA; elsewhere llama.cpp computes them on its generic CPU paths)
    let cuda = matches!(h.accel, hw::Accel::Cuda { .. });
    let kvs: Vec<String> = match kv_user {
        Some(k) => vec![k.to_string()],
        None => {
            let auto: Vec<String> = m.kv_auto.iter().filter(|k| crate::kvcache::parse(k).is_ok() && (cuda || !crate::kvcache::is_turbo(k))).cloned().collect();
            if auto.is_empty() { vec!["f16".into(), "q8_0".into()] } else { auto }
        }
    };
    let lite = |q: &Quant| q.name.contains("LB");
    // what goes to the device: on a GPU machine the manifest's host tensors stay in system RAM, and the vision projector
    // (loaded by default) takes its size on the GPU too; a GPU that shares system memory (Apple, GB10, Jetson, Snapdragon)
    // holds the whole file in the same pool
    let vision = if h.gpus.is_empty() { 0 } else { m.mmproj.as_ref().map(|v| v.bytes).unwrap_or(0) };
    let dev = |q: &Quant| (if h.gpus.is_empty() || h.unified() { q.bytes } else { q.gpu_bytes() }) + vision;
    let (tier1, tier2): (Vec<&Quant>, Vec<&Quant>) = match fixed {
        Some(q) => (vec![q], vec![]),
        None => m.quants.iter().filter(|q| q.auto).partition(|q| !lite(q)),
    };
    // Use 64K steps for auto-selection. An explicit request can use any context within the budget.
    let context_limit = |tokens: u64| {
        let tokens = if want.is_none() { (tokens / CTX_STEP) * CTX_STEP } else { tokens };
        tokens.min(maxc as u64) as u32
    };
    let cap = |q: &Quant, kv: &str| -> u32 {
        let room = budget.saturating_sub(mib(dev(q))) * 1024 * 1024;
        let t = room / per(kv).unwrap_or(u64::MAX).max(1);
        context_limit(t / slots)
    };
    let used = |q: &Quant, tokens: u64, kv: &str| (mib(dev(q)) + mib(per(kv).unwrap_or(0) * tokens)) as f64 / 1024.0;
    // with the manifest's kv_host the cache may live in system RAM instead: the GPU keeps kv_host.gpu_bytes_per_token of each
    // token next to the model, RAM the cache (ctx_bytes_per_token) next to the model's host tensors
    // (only CUDA reads host memory in place: on other GPUs the fork keeps the cache in VRAM)
    let kv_host = m.kv_host.as_ref().filter(|_| cuda && !h.gpus.is_empty() && !h.unified());
    let ram_budget = {
        let avail = if h.ram_avail_mib > 0 { h.ram_avail_mib } else { h.ram_mib };
        (avail * 80 / 100).saturating_sub(2048)
    };
    let per_ram = |kv: &str| crate::kvcache::bytes_per_token(&m.ctx_bytes_per_token, kv);
    let cap_host = |q: &Quant, kv: &str| -> u32 {
        let Some(kh) = kv_host else { return 0 };
        let t_gpu = budget.saturating_sub(mib(dev(q))) * 1024 * 1024 / kh.gpu_bytes_per_token.max(1);
        let t_ram = ram_budget.saturating_sub(mib(q.host_bytes)) * 1024 * 1024 / per_ram(kv).unwrap_or(u64::MAX).max(1);
        context_limit(t_gpu.min(t_ram) / slots)
    };
    let cap_in = |q: &Quant, kv: &str, host: bool| if host { cap_host(q, kv) } else { cap(q, kv) };
    let modes: &[bool] = if kv_host.is_some() { &[false, true] } else { &[false] };
    let how = "change with --ctx 2M|3M|max, --quant <name>, --kv f16|q8_0|q4_0|tbq4_0|tbq2_0|tbqg1_0:tbq1_0 (add --save to keep them)";
    // (quant, cache type, context, cache in RAM): on equal contexts the better quant, then the better cache, then VRAM
    let chosen = match want {
        None => {
            let best = |qs: &[&'a Quant]| -> Option<(&'a Quant, String, u32, bool)> {
                let mut b: Option<(&'a Quant, String, u32, bool)> = None;
                for &q in qs {
                    for kv in &kvs {
                        for &host in modes {
                            let c = cap_in(q, kv, host);
                            if b.as_ref().is_none_or(|x| c > x.2) {
                                b = Some((q, kv.clone(), c, host));
                            }
                        }
                    }
                }
                b
            };
            match best(&tier1) {
                Some(b) if b.2 >= NATIVE_CTX => Some(b),
                b1 => best(&tier2).filter(|b2| b2.2 > b1.as_ref().map(|x| x.2).unwrap_or(0)).or(b1),
            }
            .filter(|b| b.2 >= 16_384)
        }
        // the best quant that fits, with the best cache type that fits it, in VRAM before RAM
        Some(n) => {
            let fits = tier1.iter().chain(tier2.iter()).find_map(|&q| {
                kvs.iter().find_map(|kv| modes.iter().find(|&&host| cap_in(q, kv, host) >= n).map(|&host| (q, kv.clone(), n, host)))
            });
            if fits.is_some() || slots == 1 {
                fits
            } else {
                // Preserve the requested per-slot context when it fits. If N copies do not, use the largest context that
                // fits across the available cache types and quant rungs rather than launching an over-budget cache.
                let mut best: Option<(&'a Quant, String, u32, bool)> = None;
                for &q in tier1.iter().chain(tier2.iter()) {
                    for kv in &kvs {
                        for &host in modes {
                            let c = cap_in(q, kv, host).min(n);
                            if c >= 512 && best.as_ref().is_none_or(|x| c > x.2) {
                                best = Some((q, kv.clone(), c, host));
                            }
                        }
                    }
                }
                best
            }
        }
    };
    match chosen {
        Some((q, kv, ctx, host)) => {
            let total_ctx = ctx as u64 * slots;
            let ctx_desc = if slots > 1 {
                format!("{ctx} tokens per slot ({total_ctx} across {slots} slots)")
            } else {
                format!("{ctx} tokens of context")
            };
            let mut note = if host {
                let kh = kv_host.expect("host mode needs kv_host");
                format!("fitted to {what}: {} with {ctx_desc}, {kv} KV cache in system RAM (~{:.1} GB RAM, ~{:.1} GB on the GPU)",
                    q.name, (per_ram(&kv).unwrap_or(0) * total_ctx) as f64 / (1u64 << 30) as f64,
                    (mib(dev(q)) + mib(kh.gpu_bytes_per_token * total_ctx)) as f64 / 1024.0)
            } else {
                format!("fitted to {what}: {} with {ctx_desc}, {kv} KV cache (~{:.1} GB)", q.name, used(q, total_ctx, &kv))
            };
            if slots > 1 && want.is_some_and(|n| ctx < n) {
                note.push_str(&format!("; reduced from the requested {} tokens per slot to fit all {slots} caches", want.unwrap()));
            }
            // (a GPU that shares system memory holds the whole file in its pool: nothing extra in RAM)
            if q.host_bytes > 0 && !h.gpus.is_empty() && !h.unified() {
                let which = if m.host_tensors.is_empty() { String::new() } else { format!(" ({})", m.host_tensors.join(", ")) };
                note.push_str(&format!(" + {:.1} GB in system RAM{which}", q.host_bytes as f64 / 1e9));
            }
            if let Some(s) = m.stretch_at(ctx as u64) {
                note.push_str(&format!("; {} x{} past the native {} tokens", s.method, s.factor, s.native));
            }
            if want.is_none() && ctx < m.longest() {
                note.push_str(&format!("; the model supports {}{}", m.longest(),
                    m.stretch.as_ref().map(|s| format!(" ({} x{} past {})", s.method, s.factor, s.native)).unwrap_or_default()));
            }
            note.push_str(&format!("; {how}"));
            Fit { quant: q, ctx, kv: (kv != "f16" || kv_user.is_some()).then_some(kv), note: Some(note), host }
        }
        None => {
            let n = want.unwrap_or(NATIVE_CTX.min(maxc));
            let mut f = base(n, None);
            // the least of the model in RAM: the smallest quant above the Lite-Beam rungs
            if fixed.is_none() {
                if let Some(q) = tier1.last() {
                    f.quant = q;
                }
            }
            // the smallest cache the manifest lists (q8_0 without a list), in system RAM when the model allows it: the least
            // of the context on the GPU leaves the most room for the model
            if f.kv.is_none() {
                f.kv = Some(kvs.last().cloned().unwrap_or_else(|| "q8_0".into()));
            }
            f.host = kv_host.is_some();
            let total_ctx = n as u64 * slots;
            let ctx_desc = if slots > 1 {
                format!("{n} tokens per slot ({total_ctx} across {slots} slots)")
            } else {
                format!("{n} tokens of context")
            };
            f.note = Some(if f.host {
                // with the cache in RAM only ~200 B/token stay on the GPU: terrabeam's margin (5% + 1 GB) may be all that is short
                format!("{ctx_desc} are past what terrabeam plans for in {what} next to {} (it keeps ~1 GB spare); \
                         starting with the {} cache in system RAM anyway; if llama-server runs out of GPU memory, lower --ctx; {how}",
                    f.quant.name, f.kv.as_deref().unwrap_or("q8_0"))
            } else {
                format!("{ctx_desc} do not fit {what} next to {}; llama.cpp will keep part of the model in RAM (slower); {how}",
                    f.quant.name)
            });
            f
        }
    }
}

/// Per-model choices kept between runs ($TERRABEAM_HOME/settings.json, by the model argument): --ctx / --quant / --kv given on
/// the command line win; `--save` stores the ones given now (none = forget, back to fitting).
fn apply_settings(home: &Path, a: &mut RunArgs) -> Result<()> {
    let p = home.join("settings.json");
    let mut all: serde_json::Map<String, serde_json::Value> =
        std::fs::read_to_string(&p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    if a.save {
        let mut e = serde_json::Map::new();
        if let Some(c) = &a.ctx {
            e.insert("ctx".into(), c.clone().into());
        }
        if let Some(q) = &a.quant {
            e.insert("quant".into(), q.clone().into());
        }
        if let Some(k) = &a.kv {
            e.insert("kv".into(), k.clone().into());
        }
        if e.is_empty() {
            all.remove(&a.model);
            eprintln!("terrabeam: forgot the saved settings for {} (fitting to this machine again)", a.model);
        } else {
            eprintln!("terrabeam: saved {} for {} in {}", serde_json::Value::Object(e.clone()), a.model, p.display());
            all.insert(a.model.clone(), e.into());
        }
        std::fs::create_dir_all(home)?;
        std::fs::write(&p, serde_json::to_string_pretty(&all)?)?;
        return Ok(());
    }
    if let Some(e) = all.get(&a.model) {
        let mut used = vec![];
        if a.ctx.is_none() {
            if let Some(c) = e["ctx"].as_str() {
                parse_ctx(c).map_err(|e| anyhow::anyhow!("{} in {}", e, p.display()))?;
                a.ctx = Some(c.to_string());
                used.push(format!("ctx {c}"));
            }
        }
        if a.quant.is_none() {
            if let Some(q) = e["quant"].as_str() {
                a.quant = Some(q.to_string());
                used.push(format!("quant {q}"));
            }
        }
        if a.kv.is_none() {
            if let Some(k) = e["kv"].as_str() {
                a.kv = Some(k.to_string());
                used.push(format!("kv {k}"));
            }
        }
        if !used.is_empty() {
            eprintln!("terrabeam: using saved settings ({}) from {}; `terrabeam run {} --save` forgets them", used.join(", "), p.display(), a.model);
        }
    }
    Ok(())
}

fn pick_quant<'a>(m: &'a Manifest, h: &hw::Hw) -> &'a Quant {
    let mib = |b: u64| b / (1024 * 1024);
    let q4 = m.quants.iter().find(|q| q.name.ends_with("Q4_K_M"));
    let in_ram = |b: u64| mib(b) * 2 <= h.ram_mib;
    if h.vram_mib() > 0 {
        let budget = (h.vram_mib() * 85 / 100).saturating_sub(1536);
        if let Some(q) = m.quants.iter().filter(|q| q.auto).find(|q| mib(q.gpu_bytes()) <= budget) {
            return q;
        }
    }
    if let Some(q) = q4.filter(|q| in_ram(q.bytes)) {
        return q;
    }
    m.quants.iter().filter(|q| q.auto).find(|q| in_ram(q.bytes)).unwrap_or_else(|| m.quants.last().expect("no quants"))
}

async fn ensure_llama(c: &reqwest::Client, home: &Path, h: &hw::Hw, repo: &str, tag: &str) -> Result<PathBuf> {
    let mut assets = hw::llama_assets(h, tag);
    let base = if repo == DEFAULT_LLAMA_REPO { home.join("llama.cpp") } else { home.join("llama.cpp").join(repo.replace('/', "--")) };
    let exe_in = |a: &[String]| -> (PathBuf, PathBuf) {
        let dir = base.join(a[0].trim_end_matches(".tar.gz").trim_end_matches(".zip"));
        let exe = dir.join(if h.os == "windows" { "llama-server.exe" } else { "llama-server" });
        (dir, exe)
    };
    let (mut dir, mut exe) = exe_in(&assets);
    if exe.exists() {
        return Ok(exe);
    }
    let api = format!("https://api.github.com/repos/{repo}/releases/tags/{tag}");
    let digests: HashMap<String, (u64, Option<String>)> = match c.get(&api).send().await.and_then(|r| r.error_for_status()) {
        Ok(r) => r.json::<Value>().await.ok().and_then(|v| v["assets"].as_array().cloned()).unwrap_or_default().iter()
            .map(|x| (x["name"].as_str().unwrap_or_default().to_string(), (x["size"].as_u64().unwrap_or(0), x["digest"].as_str().map(String::from))))
            .collect(),
        Err(_) => HashMap::new(),
    };
    // A release without this machine's exact build (e.g. a fork with fewer targets): take the first fallback it has.
    if !digests.is_empty() && !assets.iter().all(|a| digests.contains_key(a)) {
        if let Some(fb) = hw::llama_asset_fallbacks(h, tag).into_iter().find(|s| s.iter().all(|a| digests.contains_key(a))) {
            eprintln!("terrabeam: {repo}@{tag} has no {}; using {}", assets[0], fb[0]);
            assets = fb;
            (dir, exe) = exe_in(&assets);
            if exe.exists() {
                return Ok(exe);
            }
        }
    }
    eprintln!("terrabeam: fetching llama.cpp {repo}@{tag} ({})", assets.join(" + "));
    for asset in &assets {
        let url = format!("https://github.com/{repo}/releases/download/{tag}/{asset}");
        let (size, dig) = digests.get(asset).cloned().map(|(s, d)| (Some(s).filter(|s| *s > 0), d)).unwrap_or((None, None));
        let arc = fetch::download(c, &url, &home.join("downloads").join(asset), size, dig.as_deref()).await?;
        fetch::extract(&arc, &dir)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for e in std::fs::read_dir(&dir)? {
            let p = e?.path();
            if p.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.starts_with("llama-")) {
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755))?;
            }
        }
    }
    anyhow::ensure!(exe.exists(), "llama-server not found in {}", dir.display());
    Ok(exe)
}

/// Like fetch_aux, for files in a Hugging Face dataset repo.
pub async fn fetch_aux_dataset(c: &reqwest::Client, home: &Path, (repo, rev): (&str, &str), files: &[&str]) -> Result<PathBuf> {
    let dir = home.join("aux").join(repo.replace('/', "--")).join(rev);
    for f in files {
        fetch::download(c, &fetch::hf_url(repo, true, rev, f), &dir.join(f), None, None).await?;
    }
    Ok(dir)
}

pub async fn fetch_aux(c: &reqwest::Client, home: &Path, (repo, rev): (&str, &str), files: &[&str]) -> Result<PathBuf> {
    let dir = home.join("aux").join(repo.replace('/', "--")).join(rev);
    for f in files {
        fetch::download(c, &fetch::hf_url(repo, false, rev, f), &dir.join(f), None, None).await?;
    }
    Ok(dir)
}

fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

pub async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await.ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_source_defaults_and_loop_override() {
        let m = generic_manifest("x", vec![]);
        assert_eq!(llama_src(&m), (DEFAULT_LLAMA_REPO.to_string(), DEFAULT_LLAMA_TAG.to_string()));
        let looped: Manifest = serde_json::from_str(
            r#"{"schema":2,"name":"mb2","llama_cpp":"mbloop-b1","llama_repo":"chadstthomas-svg/llama.cpp",
                "loop":{"band":[12,20],"passes":2,"reenter":true}}"#).unwrap();
        assert_eq!(llama_src(&looped), ("chadstthomas-svg/llama.cpp".to_string(), "mbloop-b1".to_string()));
        assert!(looped.loop_cfg.is_some());
    }

    #[test]
    fn reads_quant_names_from_file_names() {
        assert_eq!(quant_of("Qwen3-8B-Q4_K_M").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_of("gemma-4-26b-UD-Q4_K_XL").as_deref(), Some("UD-Q4_K_XL"));
        assert_eq!(quant_of("Moon-Beam-8B-A1B-IQ2_XXS").as_deref(), Some("IQ2_XXS"));
        assert_eq!(quant_of("model-bf16").as_deref(), Some("BF16"));
    }

    #[test]
    fn expands_split_gguf_parts() {
        assert_eq!(
            split_parts("Q4/m-Q4_K_M-00001-of-00003.gguf"),
            vec!["Q4/m-Q4_K_M-00001-of-00003.gguf", "Q4/m-Q4_K_M-00002-of-00003.gguf", "Q4/m-Q4_K_M-00003-of-00003.gguf"]
        );
        assert_eq!(split_parts("m-Q8_0.gguf"), vec!["m-Q8_0.gguf"]);
    }
}

/// True when the upstream is this machine or a private network: loopback, RFC 1918, CGNAT 100.64/10 (Tailscale), link-local,
/// IPv6 ULA, or a local-only name (localhost, *.local, *.lan, *.internal, *.home.arpa, *.ts.net, single-label hosts).
/// Port of Rig's private-tool guard: personal data never goes to a paid or cloud backend by default.
pub fn is_private_upstream(url: &str) -> bool {
    let rest = url.split_once("://").map(|(_, r)| r).unwrap_or(url);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority.rsplit_once('@').map(|(_, h)| h).unwrap_or(authority);
    let host = if let Some(h) = hostport.strip_prefix('[') { h.split(']').next().unwrap_or("") } else { hostport.rsplit_once(':').map(|(h, p)| if p.chars().all(|c| c.is_ascii_digit()) { h } else { hostport }).unwrap_or(hostport) };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v) => {
                let o = v.octets();
                v.is_loopback() || v.is_private() || v.is_link_local() || v.is_unspecified() || (o[0] == 100 && (o[1] & 0xc0) == 64)
            }
            std::net::IpAddr::V6(v) => {
                let s0 = v.segments()[0];
                v.is_loopback() || v.is_unspecified() || (s0 & 0xfe00) == 0xfc00 || (s0 & 0xffc0) == 0xfe80
                    || v.to_ipv4_mapped().map(|m| m.is_loopback() || m.is_private()).unwrap_or(false)
            }
        };
    }
    !host.is_empty()
        && (host == "localhost" || !host.contains('.')
            || [".localhost", ".local", ".lan", ".internal", ".home.arpa", ".ts.net"].iter().any(|s| host.ends_with(s)))
}

#[cfg(test)]
mod private_upstream_tests {
    use super::is_private_upstream as p;
    #[test]
    fn local_and_private() {
        for u in ["http://127.0.0.1:8080", "http://localhost:11434/v1", "http://192.168.1.20:1234", "http://10.0.0.5", "http://172.20.1.1:8000",
                  "http://100.101.2.3:8080", "http://[::1]:8080", "http://[fd12::1]:9000", "http://gpu-box:8000", "http://rig.tail9467e2.ts.net:8443",
                  "http://nas.local:8080", "https://user:pw@127.0.0.1:8443/v1"] {
            assert!(p(u), "{u} should be private");
        }
    }
    #[test]
    fn remote() {
        for u in ["https://api.openai.com", "https://openrouter.ai/api", "http://8.8.8.8:8080", "http://172.32.0.1", "http://100.128.0.1",
                  "https://example.com:8443/v1", "http://[2001:db8::1]:80"] {
            assert!(!p(u), "{u} should be remote");
        }
    }
}

#[cfg(test)]
mod spec_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct T {
        #[command(flatten)]
        h: HarnessArgs,
    }

    #[test]
    fn manifest_harness_fills_what_flags_leave_open() {
        let spec: HarnessSpec = serde_json::from_value(serde_json::json!({
            "ledger": {"mode": "auto", "k": 8, "hops": 3}, "tools": ["conversation"], "mem_k": 5})).unwrap();
        let none = T::parse_from(["t"]).h;
        let o = with_spec(&none, Some(&spec));
        assert_eq!(o.ledger, Some(ledger::Mode::Auto));
        assert_eq!((o.ledger_k, o.ledger_hops, o.ledger_k_doc, o.mem_k), (Some(8), Some(3), None, Some(5)));
        assert_eq!(o.tools.as_deref(), Some(&["conversation".to_string()][..]));
        let flags = T::parse_from(["t", "--ledger", "off", "--ledger-k", "4", "--tools", "library"]).h;
        let o = with_spec(&flags, Some(&spec));
        assert_eq!((o.ledger, o.ledger_k), (Some(ledger::Mode::Off), Some(4)), "flags win");
        assert_eq!(o.tools.as_deref(), Some(&["library".to_string()][..]));
        assert!(with_spec(&none, None).ledger.is_none());
        let perf = T::parse_from(["t", "--no-ledger-rerank", "--ledger-cand", "16", "--ledger-window-cpt", "4"]).h;
        assert!(perf.no_ledger_rerank);
        assert_eq!(perf.ledger_cand, Some(16));
        assert_eq!(perf.ledger_window_cpt, Some(4));
        let run_off = T::parse_from(["t", "--ledger-run-window", "off"]).h;
        assert_eq!(run_off.ledger_run_window.as_deref(), Some("off"));
        let run_tokens = T::parse_from(["t", "--ledger-run-window", "64K"]).h;
        assert_eq!(run_tokens.ledger_run_window.as_deref(), Some("64K"));
        assert!(T::try_parse_from(["t", "--ledger-run-window", "max"]).is_err());
    }
}

#[cfg(test)]
mod fit_tests {
    use super::*;

    fn mb2() -> Manifest {
        let gb = |x: f64| (x * 1e9) as u64;
        let q = |n: &str, b: f64, auto: bool| serde_json::json!({"name": n, "file": format!("{n}.gguf"), "bytes": gb(b), "auto": auto});
        serde_json::from_value(serde_json::json!({
            "schema": 2, "name": "mb2", "llama_cpp": "x", "context": 2_097_152, "max_context": 3_145_728,
            "ctx_bytes_per_token": {"f16": 10240, "q8_0": 7072},
            "quants": [q("Q8_0-LOOP", 8.42, true), q("Q4_K_M-LOOP", 4.83, true), q("LB2.1-IQ2_M-LOOP", 3.24, true),
                       q("LB2.1-IQ1_S-Ultra-LOOP", 2.08, true), q("BF16", 15.8, false)]
        }))
        .unwrap()
    }

    fn gpu(gb: u64) -> hw::Hw {
        hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Cuda { cuda: (12, 8) }, gpus: vec![("GPU".into(), gb * 1024)],
            ram_mib: 128 * 1024, gpu_free_mib: vec![gb * 1024], ram_avail_mib: 0 }
    }

    fn fit(m: &Manifest, h: &hw::Hw, want: Option<u32>) -> (String, u32, Option<String>) {
        let f = plan_fit(m, h, want, None, None);
        (f.quant.name.clone(), f.ctx, f.kv)
    }

    #[test]
    fn slot_fit_budgets_all_caches_and_reports_per_slot_context() {
        let m = mb2();
        let h = gpu(12);
        let wanted = Some(1_048_576);
        let regular = plan_fit(&m, &h, wanted, None, None);
        let one_slot = plan_fit_slots(&m, &h, wanted, None, None, 1);
        assert_eq!((regular.quant.name.as_str(), regular.ctx, regular.kv.as_deref(), regular.note.as_deref()),
            (one_slot.quant.name.as_str(), one_slot.ctx, one_slot.kv.as_deref(), one_slot.note.as_deref()));

        let f = plan_fit_slots(&m, &h, wanted, None, None, 4);
        assert!(f.ctx < wanted.unwrap(), "each slot must shrink when four caches do not fit at the requested context");
        let kv = f.kv.as_deref().unwrap_or("f16");
        let cache = crate::kvcache::bytes_per_token(&m.ctx_bytes_per_token, kv).unwrap() * f.ctx as u64 * 4;
        let (budget, _) = budget_mib(&h);
        let room = budget.saturating_sub(f.quant.gpu_bytes() / (1024 * 1024)) * 1024 * 1024;
        assert!(cache <= room, "the fitted KV cache for all slots must fit the planned GPU budget");
        assert!(f.note.unwrap().contains(&format!("{} tokens per slot ({} across 4 slots)", f.ctx, f.ctx as u64 * 4)));
    }

    #[test]
    fn kv_disk_rejects_multiple_slots_at_argument_validation() {
        assert!(check_slot_args(true, 1).is_ok());
        assert_eq!(check_slot_args(true, 4).unwrap_err().to_string(),
            "--kv-disk keeps one conversation's cache on disk; it cannot be used with --slots 4");
    }

    #[test]
    fn non_llama_engines_get_a_slots_note() {
        assert_eq!(slots_note(engine::Engine::Vllm, 4).as_deref(),
            Some("--slots applies to llama.cpp; vllm batches requests on its own"));
        assert_eq!(slots_note(engine::Engine::Sglang, 4).as_deref(),
            Some("--slots applies to llama.cpp; sglang batches requests on its own"));
        assert_eq!(slots_note(engine::Engine::Custom, 4).as_deref(),
            Some("--slots applies to llama.cpp; custom batches requests on its own"));
        assert_eq!(slots_note(engine::Engine::LlamaCpp, 4), None);
        assert_eq!(slots_note(engine::Engine::Vulkan, 4), None);
        assert_eq!(slots_note(engine::Engine::Vllm, 1), None);
    }

    #[test]
    fn moe_reserve_includes_only_the_extra_slot_caches() {
        let m = mb2();
        assert_eq!(moe_reserve_mib(&m, 65_536, None, false, 1), 2048);
        assert_eq!(moe_reserve_mib(&m, 65_536, None, false, 4), 3968);
    }

    #[test]
    fn tbq4_auto_selection_requires_first_preference_and_verified_metal_row() {
        let mut m = mb2();
        m.kv_auto = vec!["tbq4_0".into(), "q8_0".into()];
        assert!(manifest_prefers_tbq4(&m));
        assert!(metal_tbq4_auto_eligible(&m, &m, 131_072));
        let mut seeing = m.clone();
        seeing.mmproj = Some(crate::manifest::FileSpec { file: "mmproj.gguf".into(), bytes: 1_000_000, sha256: None });
        assert!(metal_tbq4_auto_eligible(&seeing, &seeing, 65_536));
        assert!(!metal_tbq4_auto_eligible(&seeing, &seeing, 131_072));
        assert!(metal_tbq4_auto_eligible(&seeing, &m, 131_072)); // --no-vision clears planned.mmproj
        m.kv_auto = vec!["q8_0".into(), "tbq4_0".into()];
        assert!(!manifest_prefers_tbq4(&m));
        assert!(is_symmetric_tbq4("tbq4_0"));
        assert!(is_symmetric_tbq4("tbq4_0:TBQ4_0"));
        assert!(!is_symmetric_tbq4("tbq4_0:tbq3_0"));
        assert!(has_metal_tbq4_feature("  MTL0: Apple M4; features: KV_CACHE_TBQ4=1 EMBED_LIBRARY=1"));
        assert!(has_metal_tbq4_feature(" Metal0: Apple M4; features: KV_CACHE_TBQ4=1"));
        assert!(!has_metal_tbq4_feature("CUDA0: NVIDIA; features: KV_CACHE_TBQ4=1"));
        assert!(!has_metal_tbq4_feature("MTL0: Apple M4; features: KV_CACHE_TBQ4=0"));
    }

    #[test]
    fn ctx_arguments() {
        assert_eq!(parse_ctx("2M"), Ok(CtxArg::Tokens(2_097_152)));
        assert_eq!(parse_ctx("3m"), Ok(CtxArg::Tokens(3_145_728)));
        assert_eq!(parse_ctx("128K"), Ok(CtxArg::Tokens(131_072)));
        assert_eq!(parse_ctx("1048576"), Ok(CtxArg::Tokens(1_048_576)));
        assert_eq!(parse_ctx("max"), Ok(CtxArg::Max));
        assert!(parse_ctx("lots").is_err());
    }

    #[test]
    fn the_longest_context_that_fits_by_default() {
        let m = mb2();
        let s = |x: &str| x.to_string();
        // 48 GB: the best quant reaches the model's 3M with an f16 cache
        assert_eq!(fit(&m, &gpu(48), None), (s("Q8_0-LOOP"), 3_145_728, None));
        // 24 GB: Q4_K_M with a q8_0 cache reaches further (2.62M) than Q8_0 can (2.10M)
        assert_eq!(fit(&m, &gpu(24), None), (s("Q4_K_M-LOOP"), 2_621_440, Some(s("q8_0"))));
        // 12 GB: still Q4_K_M (a Lite-Beam rung only when nothing else reaches 128K)
        assert_eq!(fit(&m, &gpu(12), None), (s("Q4_K_M-LOOP"), 851_968, Some(s("q8_0"))));
        // other programs on the GPU: only free memory counts
        let busy = hw::Hw { gpu_free_mib: vec![12 * 1024], ..gpu(24) };
        assert_eq!(fit(&m, &busy, None), fit(&m, &gpu(12), None));
        // CPU only: available RAM
        let cpu = hw::Hw { gpus: vec![], gpu_free_mib: vec![], accel: hw::Accel::Cpu, ..gpu(0) };
        assert_eq!(fit(&m, &cpu, None), (s("Q8_0-LOOP"), 3_145_728, None));
        let note = plan_fit(&m, &gpu(24), None, None, None).note.unwrap();
        assert!(note.contains("the model supports 3145728") && note.contains("--save"), "{note}");
    }

    #[test]
    fn explicit_short_context_fits_below_the_first_auto_step() {
        let mut m = mb3(false);
        let mac = hw::Hw {
            os: "macos", arch: "aarch64", accel: hw::Accel::Metal,
            gpus: vec![("Apple GPU (unified)".into(), 11_468)],
            ram_mib: 16_384, gpu_free_mib: vec![], ram_avail_mib: 0,
        };
        m.quants[0].bytes = 8 * (1 << 30) + 768 * (1 << 20);
        m.quants[0].host_bytes = 0;
        let fits = plan_fit(&m, &mac, Some(16_384), None, Some("f16"));
        assert!(fits.note.unwrap().starts_with("fitted to"));
        let exceeds_budget = plan_fit(&m, &mac, Some(65_536), None, Some("f16"));
        assert!(!exceeds_budget.note.unwrap().starts_with("fitted to"));
    }

    #[test]
    fn explicit_choices_are_kept() {
        let m = mb2();
        let s = |x: &str| x.to_string();
        // --ctx 2M: the best quant and cache type that hold it
        assert_eq!(fit(&m, &gpu(24), Some(2_097_152)), (s("Q8_0-LOOP"), 2_097_152, Some(s("q8_0"))));
        // --ctx 3M on 12 GB: kept (llama.cpp then keeps part of the model in RAM), with a q8_0 cache and a note
        let f = plan_fit(&m, &gpu(12), Some(3_145_728), None, None);
        assert_eq!((f.quant.name.as_str(), f.ctx, f.kv.as_deref()), ("Q4_K_M-LOOP", 3_145_728, Some("q8_0")));
        assert!(f.note.unwrap().contains("do not fit"));
        // --quant BF16 --kv q8_0 on 48 GB: both kept, the context fitted
        let f = plan_fit(&m, &gpu(48), None, m.quant("BF16"), Some("q8_0"));
        assert_eq!((f.quant.name.as_str(), f.ctx, f.kv.as_deref()), ("BF16", 3_145_728, Some("q8_0")));
        // a manifest without memory figures: as before
        let mut plain = mb2();
        plain.ctx_bytes_per_token.clear();
        assert_eq!(fit(&plain, &gpu(24), None).1, 2_097_152);
    }

    #[test]
    fn saved_settings_round_trip() {
        let home = std::env::temp_dir().join(format!("tb-settings-{}", std::process::id()));
        let args = |v: &[&str]| -> RunArgs {
            #[derive(clap::Parser)]
            struct T {
                #[command(flatten)]
                a: RunArgs,
            }
            <T as clap::Parser>::parse_from(std::iter::once("t").chain(v.iter().copied())).a
        };
        apply_settings(&home, &mut args(&["m/x", "--ctx", "2M", "--kv", "q8_0", "--save"])).unwrap();
        let mut a = args(&["m/x"]);
        apply_settings(&home, &mut a).unwrap();
        assert_eq!((a.ctx.as_deref(), a.kv.as_deref(), a.quant.as_deref()), (Some("2M"), Some("q8_0"), None));
        let mut b = args(&["m/x", "--ctx", "1M"]);
        apply_settings(&home, &mut b).unwrap();
        assert_eq!(b.ctx.as_deref(), Some("1M"), "the command line wins");
        apply_settings(&home, &mut args(&["m/x", "--save"])).unwrap();
        let mut c = args(&["m/x"]);
        apply_settings(&home, &mut c).unwrap();
        assert!(c.ctx.is_none() && c.kv.is_none(), "--save alone forgets");
        std::fs::remove_dir_all(&home).ok();
    }
    /// Qwen4-35B-A3B / CTRL-35B-A3B shape: the n-gram table (per_layer_token_embd) stays in system RAM, so only the rest of each
    /// quant counts against VRAM
    fn qwen4() -> Manifest {
        let gb = |x: f64| (x * 1e9) as u64;
        let q = |n: &str, b: f64, host: f64, auto: bool| serde_json::json!({"name": n, "file": format!("{n}.gguf"), "bytes": gb(b), "host_bytes": gb(host), "auto": auto});
        serde_json::from_value(serde_json::json!({
            "schema": 1, "name": "q4", "llama_cpp": "b13002", "context": 262_144, "max_context": 1_048_576,
            "ctx_bytes_per_token": {"f16": 24576, "q8_0": 13312}, "host_tensors": ["per_layer_token_embd"],
            "mmproj": {"file": "mmproj-F16.gguf", "bytes": gb(0.9)},
            "quants": [q("BF16", 112.8, 41.0, false), q("Q8_0", 59.99, 21.0, true), q("LB-Q4_K_XL", 36.24, 11.5, true), q("LB-IQ1_S", 21.27, 11.5, true)]
        }))
        .unwrap()
    }

    // MB3-like: 1M native, YaRN to 10M, low-bit caches, a QSA model whose cache can live in RAM
    fn mb3(host: bool) -> Manifest {
        let mut m: Manifest = serde_json::from_value(serde_json::json!({
            "schema": 2, "name": "mb3", "llama_cpp": "x", "context": 1_048_576, "max_context": 10_485_760,
            "stretch": {"method": "yarn", "factor": 10.0, "native": 1_048_576},
            "ctx_bytes_per_token": {"f16": 24000}, "kv_auto": ["tbq4_0", "tbq2_0", "tbq1_0"],
            "quants": [{"name": "LB-IQ1_S", "file": "x.gguf", "bytes": 19_500_000_000u64, "host_bytes": 11_000_000_000u64, "auto": true}]
        }))
        .unwrap();
        if host {
            m.kv_host = Some(crate::manifest::KvHost {
                gpu_bytes_per_token: 200,
                env: [("LLAMA_KV_HOST".to_string(), "1".to_string()), ("LLAMA_QSA_IDX_HOST".to_string(), "1".to_string())].into_iter().collect(),
            });
        }
        m
    }

    #[test]
    fn says_when_the_weights_stream_from_disk() {
        let q = |gb: u64| Quant { name: "Q4_K_M".into(), file: "m.gguf".into(), bytes: gb << 30, sha256: None, auto: true, host_bytes: 0 };
        let cpu = hw::Hw { os: "linux", arch: "aarch64", accel: hw::Accel::Cpu, gpus: vec![], ram_mib: 16 * 1024, gpu_free_mib: vec![], ram_avail_mib: 12 * 1024 };
        assert!(past_ram_note(&cpu, &q(8), Path::new("/nonexistent/m.gguf"), false, &[]).is_none(), "8 GB fits 12 GB free");
        let n = past_ram_note(&cpu, &q(40), Path::new("/nonexistent/m.gguf"), false, &["--mlock".into()]).unwrap();
        assert!(n.contains("40.0 GB") || n.contains("42.9 GB"), "{n}");
        assert!(n.contains("--ssd chooses this") && n.contains("drop them"), "{n}");
        // on a 12 GB GPU, 20 GB of weights leave ~8 GB for RAM: fits 12 GB free
        let gpu = hw::Hw { accel: hw::Accel::Cuda { cuda: (13, 0) }, gpus: vec![("NVIDIA RTX A2000 12GB".into(), 12282)], gpu_free_mib: vec![12000], ..cpu.clone() };
        assert!(past_ram_note(&gpu, &q(20), Path::new("/x"), true, &[]).is_none());
        assert!(past_ram_note(&gpu, &q(30), Path::new("/x"), true, &[]).is_some_and(|n| !n.contains("--ssd chooses")));
        let m = Manifest { quants: vec![Quant { name: "Q8_0".into(), ..q(8) }, Quant { name: "UD-Q4_K_M".into(), ..q(5) }], ..mb3(false) };
        assert_eq!(ssd_quant(&m).name, "UD-Q4_K_M");
    }

    #[test]
    fn turboquant_caches_only_on_nvidia() {
        // MB3's kv_auto lists only TurboQuant caches; a Mac, a CPU or a Vulkan machine plans with f16 / q8_0 instead
        let m = mb3(false);
        let mac = hw::Hw { os: "macos", arch: "aarch64", accel: hw::Accel::Metal, gpus: vec![("Apple GPU (unified)".into(), 89_600)],
            ram_mib: 131_072, gpu_free_mib: vec![], ram_avail_mib: 0 };
        let cpu = hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Cpu, gpus: vec![], ram_mib: 256 * 1024, gpu_free_mib: vec![], ram_avail_mib: 0 };
        let vk = hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Vulkan, gpus: vec![("AMD Radeon".into(), 16_384)], ram_mib: 65_536,
            gpu_free_mib: vec![], ram_avail_mib: 0 };
        for h in [&mac, &cpu, &vk] {
            let f = plan_fit(&m, h, None, None, None);
            // None = llama.cpp's default f16 cache
            assert!(matches!(f.kv.as_deref(), None | Some("f16" | "q8_0")), "{:?}: {:?} {} {:?}", h.accel, f.kv, f.ctx, f.note);
        }
        // the user's choice is kept (at launch terrabeam notes when the build has no CUDA device)
        assert_eq!(plan_fit(&m, &cpu, None, None, Some("tbq4_0")).kv.as_deref(), Some("tbq4_0"));
        assert!(sees_cuda("Available devices:\n  CUDA0: NVIDIA RTX A2000 12GB (11904 MiB, 11757 MiB free)\n"));
        assert!(!sees_cuda("Available devices:\n  (none)\n"));
        assert!(!sees_cuda("Available devices:\n  Vulkan0: AMD Radeon (RADV) (16384 MiB, 16000 MiB free)\n"));
    }

    #[test]
    fn the_cache_moves_to_ram_when_vram_is_short() {
        let (m, plain) = (mb3(true), mb3(false));
        // 12 GB: 10M asked for fits only with the cache in RAM, and then with the best cache type (tbq4_0, ~62 GB of RAM)
        let f = plan_fit(&m, &gpu(12), Some(10_485_760), None, None);
        assert_eq!((f.ctx, f.kv.as_deref(), f.host), (10_485_760, Some("tbq4_0"), true));
        assert!(f.note.unwrap().contains("in system RAM"));
        assert!(!plan_fit(&plain, &gpu(12), Some(10_485_760), None, None).note.unwrap().contains("fitted"));
        // fitting freely: the native 1M fits in VRAM only with the 1-bit cache, in RAM with the best one
        let f = plan_fit(&m, &gpu(12), None, None, None);
        assert_eq!((f.ctx, f.kv.as_deref(), f.host), (1_048_576, Some("tbq4_0"), true));
        let f = plan_fit(&plain, &gpu(12), None, None, None);
        assert_eq!((f.ctx, f.kv.as_deref(), f.host), (1_048_576, Some("tbq1_0"), false));
        // what fits in VRAM stays there
        let f = plan_fit(&m, &gpu(48), Some(262_144), None, None);
        assert_eq!((f.ctx, f.kv.as_deref(), f.host), (262_144, Some("tbq4_0"), false));
        // no GPU: no host mode
        let cpu = hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Cpu, gpus: vec![], ram_mib: 256 * 1024, gpu_free_mib: vec![], ram_avail_mib: 0 };
        assert!(!plan_fit(&m, &cpu, Some(1_048_576), None, None).host);
        // DGX Spark (GB10, 128 GB shared): one pool, so never the RAM tier, and the whole file (host tensors too) counts:
        // ~94 GB of budget - 19.5 GB of model holds 10M with the 4-bit cache (~6.2 KB/token); with 40 GB free only tbq2 does
        let spark = hw::Hw { os: "linux", arch: "aarch64", accel: hw::Accel::Cuda { cuda: (13, 0) }, gpus: vec![("NVIDIA GB10 (unified)".into(), 111_411)],
            ram_mib: 131_072, gpu_free_mib: vec![102_000], ram_avail_mib: 120_000 };
        let f = plan_fit(&m, &spark, Some(10_485_760), None, None);
        assert_eq!((f.ctx, f.kv.as_deref(), f.host), (10_485_760, Some("tbq4_0"), false));
        let busy = hw::Hw { gpu_free_mib: vec![60_000], ..spark.clone() };
        let f = plan_fit(&m, &busy, Some(10_485_760), None, None);
        assert_eq!((f.kv.as_deref(), f.host), (Some("tbq2_0"), false));
        let f = plan_fit(&m, &spark, None, None, None);
        assert!(!f.host && f.ctx == 1_048_576, "{:?}", (f.ctx, f.host));
    }

    #[test]
    fn mb3_plans_on_small_and_non_nvidia_gpus() {
        let m = mb3(true);
        // nothing fits (8 GB: the model alone is over the budget): the smallest listed cache, in RAM, not a q8_0 cache in VRAM
        let f = plan_fit(&m, &gpu(8), Some(10_485_760), None, None);
        assert_eq!((f.ctx, f.kv.as_deref(), f.host), (10_485_760, Some("tbq1_0"), true));
        assert!(f.note.unwrap().contains("tbq1_0 cache in system RAM anyway"));
        // a model without a cache list keeps the old fallback
        let mut plain = mb3(false);
        plain.kv_auto.clear();
        assert_eq!(plan_fit(&plain, &gpu(8), Some(10_485_760), None, None).kv.as_deref(), Some("q8_0"));
        // only CUDA reads host memory in place: a Vulkan GPU of the same size never plans the cache in RAM
        let vk = hw::Hw { accel: hw::Accel::Vulkan, ..gpu(12) };
        assert!(!plan_fit(&m, &vk, Some(1_048_576), None, None).host);
        assert!(!plan_fit(&m, &vk, None, None, None).host);
        // the vision projector counts against VRAM when the manifest has one (run plans without it under --no-vision)
        let mut seeing = mb3(true);
        seeing.mmproj = Some(crate::manifest::FileSpec { file: "mmproj.gguf".into(), bytes: 2_000_000_000, sha256: None });
        assert!(plan_fit(&seeing, &gpu(10), None, None, None).ctx < plan_fit(&m, &gpu(10), None, None, None).ctx);
    }

    #[test]
    fn host_tensors_stay_out_of_the_vram_budget() {
        let m = qwen4();
        assert_eq!(m.quant("Q8_0").unwrap().gpu_bytes(), 38_990_000_000);
        // 48 GB: Q8_0 (39 GB on the GPU) holds a 256K context in f16 because the 21 GB table is in RAM
        let (q, ctx, kv) = fit(&m, &gpu(48), Some(262_144));
        assert_eq!((q.as_str(), ctx, kv), ("Q8_0", 262_144, None));
        // without host bytes the same request no longer fits Q8_0
        let mut whole = m.clone();
        whole.quants.iter_mut().for_each(|q| q.host_bytes = 0);
        assert_ne!(fit(&whole, &gpu(48), Some(262_144)).0, "Q8_0");
        // fitting freely: with the table in RAM the full Q8_0 reaches far past 128K; counted on the GPU, only a Lite-Beam rung does
        let (qa, ca, _) = fit(&m, &gpu(48), None);
        assert_eq!(qa, "Q8_0");
        assert!(ca >= 524_288, "{ca}");
        assert!(fit(&whole, &gpu(48), None).0.starts_with("LB-"));
        // on a CPU machine everything is in RAM: the full file counts
        let cpu = hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Cpu, gpus: vec![], ram_mib: 256 * 1024, gpu_free_mib: vec![], ram_avail_mib: 0 };
        let f = plan_fit(&m, &cpu, Some(262_144), m.quant("Q8_0"), None);
        assert!(f.note.unwrap_or_default().contains("Q8_0") && !matches!(f.kv.as_deref(), Some("q4_0")));
    }

    #[test]
    fn stretch_only_past_the_native_window() {
        let mut m = qwen4();
        m.context = 1_048_576;
        m.max_context = Some(1_048_576);
        m.ctx_bytes_per_token = [("f16".to_string(), 30720u64), ("q8_0".to_string(), 21504u64)].into_iter().collect();
        m.stretch = Some(crate::manifest::Stretch { method: "yarn".into(), factor: 3.0, native: 1_048_576 });
        assert_eq!((m.longest(), m.unstretched()), (3_145_728, 1_048_576));
        assert!(m.stretch_at(1_048_576).is_none() && m.stretch_at(1_048_577).is_some());
        // the least whole factor that reaches the context, at most the manifest's
        let f = |ctx: u64| m.stretch_at(ctx).map(|s| s.factor);
        assert_eq!((f(1_048_577), f(2_097_152), f(2_097_153), f(3_145_728), f(9_000_000)), (Some(2.0), Some(2.0), Some(3.0), Some(3.0), Some(3.0)));
        let l40s = |n: usize| hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Cuda { cuda: (13, 0) }, gpus: vec![("NVIDIA L40S".into(), 46068); n],
            ram_mib: 1024 * 1024, gpu_free_mib: vec![45000; n], ram_avail_mib: 0 };
        // fitting freely on 4 x L40S stops at the native 1M even though more would fit
        let (_, ctx, _) = fit(&m, &l40s(4), None);
        assert_eq!(ctx, 1_048_576);
        // 3M asked for: Q8_0 + an f16 cache fit 4 x L40S (~137 of ~175 GB), and the note names the stretch
        let f = plan_fit(&m, &l40s(4), Some(3_145_728), None, None);
        assert_eq!((f.quant.name.as_str(), f.ctx, f.kv.as_deref()), ("Q8_0", 3_145_728, None));
        assert!(f.note.unwrap().contains("yarn x3 past the native 1048576"));
        // the per-GPU work buffers count once per GPU: with 4.4 KB/token of them f16 no longer fits, the q8_0 cache does
        m.ctx_bytes_per_token_per_gpu = Some(4400);
        let f = plan_fit(&m, &l40s(4), Some(3_145_728), None, None);
        assert_eq!((f.ctx, f.kv.as_deref()), (3_145_728, Some("q8_0")));
        // on one GPU they count once: nothing changes there
        let one = plan_fit(&m, &l40s(1), Some(262_144), None, None);
        assert_eq!(one.ctx, 262_144);
        // without a stretch the manifest's max_context is the limit, as before
        m.stretch = None;
        assert_eq!(m.longest(), 1_048_576);
    }

    #[test]
    fn low_bit_caches_from_the_manifest_fit_a_long_context() {
        let mut m = qwen4();
        m.context = 1_048_576;
        m.max_context = Some(1_048_576);
        m.stretch = Some(crate::manifest::Stretch { method: "yarn".into(), factor: 10.0, native: 1_048_576 });
        m.ctx_bytes_per_token = [("f16", 30720u64), ("q8_0", 21504), ("tbq4_0", 6720), ("tbqg1_0:tbq1_0", 2840)]
            .into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let l40s = hw::Hw { os: "linux", arch: "x86_64", accel: hw::Accel::Cuda { cuda: (13, 0) }, gpus: vec![("NVIDIA L40S".into(), 46068)],
            ram_mib: 1024 * 1024, gpu_free_mib: vec![45000], ram_avail_mib: 0 };
        let iq1 = m.quant("LB-IQ1_S").cloned();
        let iq1 = iq1.as_ref();
        // without candidates the planner knows only f16 / q8_0: 10M does not fit one GPU
        let f = plan_fit(&m, &l40s, Some(10_485_760), iq1, None);
        assert!(f.note.unwrap().contains("do not fit"));
        // with them the best cache that reaches 10M is chosen: tbq4_0 is too big, the 1-bit pair fits (~27 GB + 9.8 GB)
        m.kv_auto = ["f16", "q8_0", "tbq4_0", "tbqg1_0:tbq1_0", "nonsense"].iter().map(|s| s.to_string()).collect();
        let f = plan_fit(&m, &l40s, Some(10_485_760), iq1, None);
        assert_eq!((f.ctx, f.kv.as_deref()), (10_485_760, Some("tbqg1_0:tbq1_0")));
        // a shorter context keeps the better cache
        let f = plan_fit(&m, &l40s, Some(4_194_304), iq1, None);
        assert_eq!((f.ctx, f.kv.as_deref()), (4_194_304, Some("tbq4_0")));
        // and the user's --kv still wins
        let f = plan_fit(&m, &l40s, Some(1_048_576), iq1, Some("q8_0"));
        assert_eq!(f.kv.as_deref(), Some("q8_0"));
    }

    #[test]
    fn host_tensor_override_and_vision_projector() {
        assert_eq!(host_ot(&["per_layer_token_embd".into()]).as_deref(), Some("per_layer_token_embd=CPU"));
        assert_eq!(host_ot(&["a".into(), "b".into()]).as_deref(), Some("a=CPU,b=CPU"));
        assert_eq!(host_ot(&[]), None);
        assert_eq!(qwen4().mmproj.unwrap().file, "mmproj-F16.gguf");
    }

    #[test]
    fn ssd_offload_args_respects_overrides_and_low_ram() {
        let a = ssd_offload_args(16 * 1024, &hw::Accel::Adreno, &[], &[]);
        assert_eq!(a, vec!["--load-mode", "mmap", "--lazy-mode", "on", "--no-repack", "-np", "1", "--cache-ram", "512", "-ngl", "0"]);
        let b = ssd_offload_args(64 * 1024, &hw::Accel::Cpu, &["--cache-ram".into(), "4096".into()], &["--no-repack".into()]);
        assert_eq!(b, vec!["--load-mode", "mmap", "--lazy-mode", "on", "-np", "1"]);
        // Long context (>= 1M) with SSD offload keeps the bounded SSD cache allowance rather than long_ctx_args's 16 GiB cap
        let c = launch_mem_args(1_048_576, 64 * 1024, &hw::Accel::Cpu, true, &[], &[]);
        assert_eq!(c, vec!["--load-mode", "mmap", "--lazy-mode", "on", "--no-repack", "-np", "1", "--cache-ram", "4096"]);
        let d = launch_mem_args(1_048_576, 64 * 1024, &hw::Accel::Cpu, false, &[], &[]);
        assert_eq!(d, vec!["-np", "1", "--cache-ram", "16384"]);
        let slots = launch_mem_args(524_288, 64 * 1024, &hw::Accel::Cpu, false,
            &["-np".into(), "4".into()], &[]);
        assert_eq!(slots, vec!["--cache-ram", "16384"], "long-context memory args must keep the requested slot count");
        assert_eq!(metal_tbq4_batch_args_with_env(&[], &[], false, false), vec!["-b", "512", "-ub", "64"]);
        assert_eq!(metal_tbq4_batch_args_with_env(&[], &[], false, true), vec!["-b", "512"]);
        assert_eq!(metal_tbq4_batch_args_with_env(&[], &[], true, false), vec!["-ub", "64"]);
        assert_eq!(metal_tbq4_batch_args_with_env(&["-b".into(), "256".into()], &["--ubatch-size=32".into()], false, false), Vec::<String>::new());
    }

    #[test]
    fn gguf_mtp_detection_checks_nextn_metadata() {
        fn write_gguf(path: &Path, kvs: &[(&str, u32, &[u8])], tensors: &[&str]) {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for (k, ty, val) in kvs {
                buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
                buf.extend_from_slice(k.as_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(val);
            }
            for t in tensors {
                buf.extend_from_slice(&(t.len() as u64).to_le_bytes());
                buf.extend_from_slice(t.as_bytes());
                buf.extend_from_slice(&1u32.to_le_bytes());
                buf.extend_from_slice(&4u64.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&0u64.to_le_bytes());
            }
            std::fs::write(path, buf).unwrap();
        }
        let dir = std::env::temp_dir().join(format!("tb-gguf-mtp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gstr = |s: &str| {
            let mut v = (s.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(s.as_bytes());
            v
        };
        let mut sarr = Vec::new();
        sarr.extend_from_slice(&8u32.to_le_bytes());
        sarr.extend_from_slice(&64u64.to_le_bytes());
        for i in 0..64 {
            sarr.extend_from_slice(&gstr(&format!("tok_{i}")));
        }

        // Complete Qwen4 model with string array + required NextN tensors -> enabled
        let q4 = dir.join("qwen4.gguf");
        write_gguf(
            &q4,
            &[("general.architecture", 8, &gstr("qwen4exp")), ("tokenizer.ggml.tokens", 9, &sarr), ("qwen4exp.nextn_predict_layers", 4, &1u32.to_le_bytes())],
            &["blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight"],
        );
        assert!(gguf_has_nextn_mtp(&q4));
        assert_eq!(builtin_mtp_args(false, false, &q4, &[]), vec!["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3"]);
        // Vision projector or any external draft alias must suppress built-in draft-mtp
        assert!(builtin_mtp_args(false, true, &q4, &[]).is_empty());
        assert!(builtin_mtp_args(true, false, &q4, &[]).is_empty());
        for flag in ["-mm", "--mmproj", "-mmu", "--mmproj-url", "-md", "--model-draft", "--spec-draft-model", "--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"] {
            assert!(builtin_mtp_args(false, false, &q4, &[flag.into(), "val".into()]).is_empty(), "{flag} must suppress built-in MTP");
            assert!(builtin_mtp_args(false, false, &q4, &[format!("{flag}=val")]).is_empty(), "{flag}=val must suppress built-in MTP");
        }

        // Trunk-only Qwen4 retaining nextn_predict_layers without NextN tensors -> disabled
        let trunk = dir.join("qwen4-trunk.gguf");
        write_gguf(&trunk, &[("general.architecture", 8, &gstr("qwen4exp")), ("qwen4exp.nextn_predict_layers", 4, &1u32.to_le_bytes())], &["blk.0.attn_q.weight"]);
        assert!(!gguf_has_nextn_mtp(&trunk));

        // Split GGUF with NextN tensors on shard 2 -> detected across splits
        let s1 = dir.join("split-00001-of-00002.gguf");
        let s2 = dir.join("split-00002-of-00002.gguf");
        write_gguf(&s1, &[("general.architecture", 8, &gstr("qwen4exp")), ("qwen4exp.nextn_predict_layers", 4, &1u32.to_le_bytes())], &["blk.0.attn_q.weight"]);
        write_gguf(&s2, &[], &["blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight"]);
        assert!(gguf_has_nextn_mtp(&s1));

        // Unsupported architecture (GLM4 / Gemma3n) -> disabled even with metadata/tensors
        let glm4 = dir.join("glm4.gguf");
        write_gguf(&glm4, &[("general.architecture", 8, &gstr("glm4")), ("glm4.nextn_predict_layers", 4, &1u32.to_le_bytes())], &["blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight"]);
        assert!(!gguf_has_nextn_mtp(&glm4));

        let g3n = dir.join("gemma3n.gguf");
        write_gguf(&g3n, &[("general.architecture", 8, &gstr("gemma3n")), ("gemma3n.block_count", 4, &30u32.to_le_bytes())], &[]);
        assert!(!gguf_has_nextn_mtp(&g3n));
        assert!(!gguf_has_nextn_mtp(&dir.join("missing.gguf")));
        std::fs::remove_dir_all(dir).ok();
    }
}
