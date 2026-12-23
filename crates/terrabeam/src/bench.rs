//! `terrabeam bench <model>`: how fast each engine that can run the model serves it here, measured through terrabeam's own
//! proxy (the stack a user gets), saved to `<home>/engines.json` so `terrabeam run --engine auto` picks the fastest.
//!
//! Per engine: `terrabeam run <model> --engine E` on a spare port (library, memory and ledger off), one full-length warm-up, then
//! `repeats` standard turns, each a fresh prompt of about `prompt_tokens` tokens (no cache hit) answered with `gen` tokens at
//! temperature 0, plus a follow-up on the same conversation (the ledger's case: the prefix must come from the cache). Reported:
//! prefill tokens/s (prompt tokens / time to first token), decode tokens/s, turn tokens/s (all tokens / turn time; the ranking
//! figure) and the follow-up's time to first token. Medians over the repeats.

use crate::{engine, fetch};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(clap::Args, Clone, Debug)]
pub struct BenchArgs {
    /// the model, as for `terrabeam run`
    pub model: String,
    /// engines to measure (default: every one that can run the model here)
    #[arg(long, value_delimiter = ',')]
    pub engines: Vec<String>,
    /// prompt length of a standard turn, in tokens (approximate)
    #[arg(long, default_value_t = 4096)]
    pub prompt_tokens: usize,
    /// tokens generated per turn
    #[arg(long, default_value_t = 256)]
    pub gen: usize,
    #[arg(long, default_value_t = 3)]
    pub repeats: usize,
    /// passed to `terrabeam run`
    #[arg(long)]
    pub quant: Option<String>,
    #[arg(long)]
    pub ctx: Option<String>,
    #[arg(long)]
    pub hf_repo: Option<String>,
    /// KV cache type to use (llama.cpp and Vulkan only)
    #[arg(long, value_parser = crate::kvcache::parse)]
    pub kv: Option<String>,
    /// use this llama-server binary instead of the pinned release (llama.cpp only)
    #[arg(long, env = "TERRABEAM_LLAMA_SERVER")]
    pub llama_server: Option<String>,
    /// do not load the vision projector (llama.cpp and Vulkan only)
    #[arg(long)]
    pub no_vision: bool,
    /// first port to try for the engines under test
    #[arg(long, default_value_t = 18990)]
    pub port: u16,
}

const WORDS: &[&str] = &["harbor", "ledger", "invoice", "quarter", "budget", "renewal", "contract", "vendor", "region", "policy",
    "approval", "schedule", "pipeline", "forecast", "storage", "network", "backup", "cluster", "ticket", "release", "account",
    "customer", "partner", "campaign", "channel", "summary", "review", "deadline", "capacity", "latency"];

/// A deterministic prompt of about `n` tokens, different for each `seed` (so turns never hit each other's cache).
fn prompt(n: usize, seed: u64) -> String {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut s = String::from("Here is a list of notes from our operations log, one per line:\n");
    let mut line = 0;
    // about 1.3 tokens per word for these words, plus the line numbers
    for i in 0..(n * 10 / 16) {
        if i % 12 == 0 {
            line += 1;
            s.push_str(&format!("\n{line}. "));
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.push_str(WORDS[(x % WORDS.len() as u64) as usize]);
        s.push(' ');
    }
    s.push_str("\n\nWrite a long numbered summary of these notes, one line per note.");
    s
}

struct Turn {
    prompt_tokens: u64,
    gen_tokens: u64,
    ttft: f64,
    total: f64,
}

/// One streamed chat request: time to first content token, total time, token counts (usage when the server reports it,
/// else streamed chunks for the output and the prompt's estimate).
async fn turn(c: &reqwest::Client, base: &str, messages: &Value, gen: usize, est_prompt: usize) -> Result<(Turn, String)> {
    let body = json!({"messages": messages, "max_tokens": gen, "temperature": 0, "stream": true, "ignore_eos": true,
        "stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false}});
    let t0 = Instant::now();
    let r = c.post(format!("{base}/v1/chat/completions")).header("X-Ledger", "off").json(&body).send().await?;
    if !r.status().is_success() {
        bail!("HTTP {}: {}", r.status(), r.text().await.unwrap_or_default().chars().take(300).collect::<String>());
    }
    let mut stream = r.bytes_stream();
    let (mut buf, mut text, mut chunks) = (String::new(), String::new(), 0u64);
    let mut ttft: Option<f64> = None;
    let (mut pt, mut ct) = (None, None);
    while let Some(b) = stream.next().await {
        buf.push_str(&String::from_utf8_lossy(&b?));
        while let Some(i) = buf.find('\n') {
            let line = buf[..i].trim().to_string();
            buf.drain(..=i);
            let Some(d) = line.strip_prefix("data:").map(str::trim) else { continue };
            if d == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(d) else { continue };
            if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                pt = u["prompt_tokens"].as_u64().or(pt);
                ct = u["completion_tokens"].as_u64().or(ct);
            }
            // a reasoning model whose thinking cannot be switched off (no enable_thinking in its template) streams it as
            // reasoning_content: those are generated tokens too, timed the same; only the answer goes into the follow-up
            let delta = &v["choices"][0]["delta"];
            let piece = delta["content"].as_str().unwrap_or("");
            let thought = delta["reasoning_content"].as_str().or(delta["reasoning"].as_str()).unwrap_or("");
            if !piece.is_empty() || !thought.is_empty() {
                ttft.get_or_insert(t0.elapsed().as_secs_f64());
                chunks += 1;
                text.push_str(piece);
            }
        }
    }
    let total = t0.elapsed().as_secs_f64();
    let ttft = ttft.context("no tokens came back")?;
    Ok((Turn { prompt_tokens: pt.unwrap_or(est_prompt as u64), gen_tokens: ct.unwrap_or(chunks), ttft, total }, text))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn free_port(from: u16) -> u16 {
    (from..from + 200).find(|p| std::net::TcpListener::bind(("127.0.0.1", *p)).is_ok()).unwrap_or(from)
}

fn override_args(a: &BenchArgs) -> Vec<String> {
    let mut args = vec![];
    if let Some(kv) = &a.kv {
        args.extend(["--kv".into(), kv.clone()]);
    }
    if let Some(server) = &a.llama_server {
        args.extend(["--llama-server".into(), server.clone()]);
    }
    if a.no_vision {
        args.push("--no-vision".into());
    }
    args
}

fn engine_applies_overrides(e: engine::Engine, a: &BenchArgs) -> bool {
    if a.llama_server.is_some() && e != engine::Engine::LlamaCpp {
        return false;
    }
    !(a.kv.is_some() || a.no_vision) || matches!(e, engine::Engine::LlamaCpp | engine::Engine::Vulkan)
}

fn reject_custom_engine_command(value: Option<&std::ffi::OsStr>) -> Result<()> {
    if value.is_some() {
        bail!("terrabeam bench cannot run while TERRABEAM_ENGINE_CMD is set; unset it to benchmark the ranked engines");
    }
    Ok(())
}

pub async fn bench(a: BenchArgs) -> Result<()> {
    reject_custom_engine_command(std::env::var_os("TERRABEAM_ENGINE_CMD").as_deref())?;
    let exe = std::env::current_exe()?;
    let home = fetch::home();
    let mut pass: Vec<String> = vec![];
    for (k, v) in [("--quant", &a.quant), ("--ctx", &a.ctx), ("--hf-repo", &a.hf_repo)] {
        if let Some(v) = v {
            pass.extend([k.to_string(), v.clone()]);
        }
    }
    let overrides = override_args(&a);
    let persist = overrides.is_empty();
    pass.extend(overrides);
    if !persist {
        eprintln!("terrabeam bench: custom runtime, cache, or vision settings active. Printing measurements only");
    }
    // the candidates, from the same ranking `run` uses
    let out = std::process::Command::new(&exe).args(["engines", &a.model, "--json"]).args(&pass).output()?;
    let list: Vec<Value> = serde_json::from_slice(&out.stdout).with_context(|| format!("terrabeam engines: {}", String::from_utf8_lossy(&out.stderr)))?;
    let want: Vec<String> = a.engines.iter().map(|e| e.to_ascii_lowercase()).collect();
    let todo: Vec<&Value> = list
        .iter()
        .filter(|c| c["ok"] == true)
        .filter(|c| c["engine"].as_str().and_then(engine::Engine::parse).is_some_and(|e| engine_applies_overrides(e, &a)))
        .filter(|c| want.is_empty() || want.iter().any(|w| engine::Engine::parse(w).map(|e| e.name()) == c["engine"].as_str()))
        .collect();
    if todo.is_empty() {
        if !persist {
            bail!("no eligible engine for the requested benchmark overrides");
        }
        bail!("no engine to measure (terrabeam engines {} shows why)", a.model);
    }
    let c = reqwest::Client::builder().timeout(Duration::from_secs(3600)).build()?;
    let mut rows: Vec<(String, engine::Measured)> = vec![];
    for cand in todo {
        let name = cand["engine"].as_str().unwrap_or("").to_string();
        let e = engine::Engine::parse(&name).context("engine")?;
        let port = free_port(a.port);
        let log = home.join("logs").join(format!("bench-{name}.log"));
        std::fs::create_dir_all(home.join("logs"))?;
        let f = std::fs::File::create(&log)?;
        eprintln!("terrabeam bench: {name}: starting (log {})", log.display());
        let mut cmd = tokio::process::Command::new(&exe);
        cmd.args(["run", &a.model, "--engine", &name, "--port", &port.to_string(), "--no-engram", "--memory", "off", "--ledger", "off"])
            .args(&pass)
            .stdout(f.try_clone()?)
            .stderr(f)
            .kill_on_drop(true);
        engine::own_group(&mut cmd);
        let mut child = cmd.spawn()?;
        let base = format!("http://127.0.0.1:{port}");
        let t0 = Instant::now();
        let limit = if e.is_hf() { 3 * 3600 } else { 1800 };
        let ready = loop {
            if let Some(st) = child.try_wait()? {
                eprintln!("terrabeam bench: {name} exited ({st}) while loading; see {}", log.display());
                break false;
            }
            if c.get(format!("{base}/health")).timeout(Duration::from_secs(2)).send().await.map(|r| r.status().is_success()).unwrap_or(false) {
                break true;
            }
            if t0.elapsed() > Duration::from_secs(limit) {
                break false;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        };
        if !ready {
            stop(&mut child).await;
            continue;
        }
        let res: Result<engine::Measured> = async {
            // warm-up at full length: first-use costs (Vulkan compiles its large-batch shaders, CUDA graphs) stay out of the timing
            let warm = json!([{"role": "user", "content": prompt(a.prompt_tokens, 999)}]);
            turn(&c, &base, &warm, 16, a.prompt_tokens).await?;
            let (mut pre, mut dec, mut tps, mut cached) = (vec![], vec![], vec![], vec![]);
            for r in 0..a.repeats.max(1) {
                let p = prompt(a.prompt_tokens, 1000 + r as u64);
                let msgs = json!([{"role": "user", "content": p}]);
                let (t, text) = turn(&c, &base, &msgs, a.gen, a.prompt_tokens).await?;
                pre.push(t.prompt_tokens as f64 / t.ttft);
                dec.push((t.gen_tokens.saturating_sub(1)) as f64 / (t.total - t.ttft).max(1e-6));
                tps.push((t.prompt_tokens + t.gen_tokens) as f64 / t.total);
                // the follow-up: the whole first turn should come from the prefix cache
                let follow = json!([{"role": "user", "content": p}, {"role": "assistant", "content": text}, {"role": "user", "content": "Which note number mentions a deadline first?"}]);
                let (f2, _) = turn(&c, &base, &follow, 16, a.prompt_tokens + a.gen).await?;
                cached.push(f2.ttft);
                eprintln!("terrabeam bench: {name} turn {}: prefill {:.0} tok/s, decode {:.1} tok/s, follow-up first token {:.2} s", r + 1, pre[r], dec[r], f2.ttft);
            }
            let version = std::fs::read_to_string(&log).ok().and_then(|l| l.lines().find(|x| x.contains("terrabeam: engine")).map(|x| x.trim().to_string())).unwrap_or_default();
            Ok(engine::Measured {
                turn_tps: median(tps),
                prefill_tps: median(pre),
                decode_tps: median(dec),
                cached_ttft_s: median(cached),
                version,
                when: chrono_now(),
            })
        }
        .await;
        stop(&mut child).await;
        match res {
            Ok(m) => {
                if persist {
                    let key = cand["key"].as_str().unwrap_or("");
                    engine::save_measurement(&home, key, e, m.clone())?;
                }
                rows.push((name, m));
            }
            Err(err) => eprintln!("terrabeam bench: {name}: {err:#}"),
        }
    }
    rows.sort_by(|x, y| y.1.turn_tps.total_cmp(&x.1.turn_tps));
    println!("{:<10} {:>12} {:>12} {:>12} {:>20}", "engine", "turn tok/s", "prefill/s", "decode/s", "follow-up 1st token");
    for (n, m) in &rows {
        println!("{n:<10} {:>12.0} {:>12.0} {:>12.1} {:>18.2} s", m.turn_tps, m.prefill_tps, m.decode_tps, m.cached_ttft_s);
    }
    if persist {
        // the pick uses every measurement saved for this model here, from this run and earlier ones
        let saved: Vec<(engine::Engine, String)> = list
            .iter()
            .filter_map(|c| Some((engine::Engine::parse(c["engine"].as_str()?)?, c["key"].as_str()?.to_string())))
            .collect();
        let best = engine::measured_for(&home, &saved).into_iter().max_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((e, tps)) = best {
            println!("saved to {}; `terrabeam run {}` now picks {} ({tps:.0} tok/s)", home.join("engines.json").display(), a.model, e.name());
        }
    }
    Ok(())
}

/// Stop a `terrabeam run` under test and everything it started (terrabeam stops its engine on SIGTERM), then give the GPU a
/// moment to free its memory.
async fn stop(child: &mut tokio::process::Child) {
    engine::stop_group(child).await;
    tokio::time::sleep(Duration::from_secs(3)).await;
}

fn chrono_now() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("unix {s}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args() -> BenchArgs {
        BenchArgs {
            model: "test/model".into(), engines: vec![], prompt_tokens: 10, gen: 2, repeats: 1,
            quant: None, ctx: None, hf_repo: None, kv: None, llama_server: None, no_vision: false, port: 1234,
        }
    }

    #[test]
    fn prompts_differ_by_seed_and_scale_with_length() {
        let a = super::prompt(4096, 1);
        let b = super::prompt(4096, 2);
        assert_ne!(a, b);
        let words = a.split_whitespace().count();
        assert!((2400..3400).contains(&words), "{words}");
        assert!(super::prompt(1024, 1).len() < a.len() / 3);
    }

    #[test]
    fn comparison_overrides_propagate_filter_and_disable_saving() {
        let mut a = args();
        a.kv = Some("q8_0".into());
        a.llama_server = Some("/tmp/llama server".into());
        a.no_vision = true;
        assert_eq!(override_args(&a), ["--kv", "q8_0", "--llama-server", "/tmp/llama server", "--no-vision"]);
        assert!(!engine_applies_overrides(engine::Engine::Vulkan, &a));
        assert!(engine_applies_overrides(engine::Engine::LlamaCpp, &a));
        assert!(!engine_applies_overrides(engine::Engine::Vllm, &a));

        a.llama_server = None;
        assert!(engine_applies_overrides(engine::Engine::Vulkan, &a));
        assert!(!engine_applies_overrides(engine::Engine::Vllm, &a));
        a.kv = None;
        assert_eq!(override_args(&a), ["--no-vision"]);
        assert!(!engine_applies_overrides(engine::Engine::Vllm, &a));
        a.no_vision = false;
        assert!(override_args(&a).is_empty());
        assert!(engine_applies_overrides(engine::Engine::Vllm, &a));
    }

    #[test]
    fn bench_rejects_inherited_custom_engine_command() {
        use std::ffi::OsStr;
        assert!(reject_custom_engine_command(None).is_ok());
        let err = reject_custom_engine_command(Some(OsStr::new("my-wrapper --model {model}"))).unwrap_err();
        assert!(err.to_string().contains("TERRABEAM_ENGINE_CMD"));
    }
}
