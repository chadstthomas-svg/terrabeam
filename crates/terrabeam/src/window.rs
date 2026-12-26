//! `--ledger-window auto`: the sliding window sized from the model that is running.
//!
//! A window that is too small throws context away and makes the server read the rest again at every move; one that is too
//! large overflows. So auto asks the server for its real context, measures the conversation with the server's own tokenizer,
//! and reads from the GGUF header how the model keeps its context:
//!
//! - **Attention layers** keep every token (KV cache). A sparse indexer (`attention.indexer.top_k`) limits how many of them
//!   one lookup uses, not how many are kept.
//! - **State layers** (Mamba, gated delta nets; `head_count_kv` 0 in a hybrid) and sliding-window attention keep a summary
//!   that cannot be taken back to an arbitrary earlier point.
//! - **Expert layers** keep nothing per token: they do not limit the window.
//!
//! While everything fits, the messages go out untouched and each request only extends the one before it. When it does not,
//! one cut runs through the history and the current agent run together, so the end of a run does not move it. Models with
//! state layers get longer, rarer moves: half the window instead of a quarter (after a move about half the window is read
//! again per half window of new text, not three quarters per quarter).

use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long the server's answers are kept: a model swap behind the same address is noticed after this.
const REFRESH: Duration = Duration::from_secs(60);
/// Tokens the chat template adds around a message, about.
const PER_MESSAGE: usize = 8;
/// Room for the ledger's excerpts and the note about dropped steps.
const NOTES: usize = 4_096;
const MAX_SESSIONS: usize = 64;

/// How a model keeps its context, from its GGUF header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layers {
    pub attention: usize,
    pub state: usize,
    /// tokens one lookup of a sparse-attention layer uses
    pub top_k: Option<usize>,
    /// some layers attend to the last tokens only
    pub sliding: bool,
}

impl Layers {
    /// The context cannot be taken back to an arbitrary earlier point.
    pub fn no_rewind(&self) -> bool {
        self.state > 0 || self.sliding
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    pub ctx: usize,
    pub layers: Option<Layers>,
}

impl Facts {
    fn describe(&self) -> String {
        let l = match &self.layers {
            Some(l) => format!(
                "{} attention layers{}, {} state layers",
                l.attention,
                l.top_k.map(|k| format!(" (each lookup uses up to {k} tokens)")).unwrap_or_default(),
                l.state
            ),
            None => "layers unknown".to_string(),
        };
        format!("context {} tokens, {l}; the window moves by 1/{} of its size", self.ctx, self.moves())
    }

    /// The window moves by 1/n of its size.
    fn moves(&self) -> usize {
        if self.layers.as_ref().is_some_and(Layers::no_rewind) { 2 } else { 4 }
    }
}

#[derive(Clone, Copy)]
struct Measured {
    /// characters per token, in tenths
    tenths: usize,
    /// size of the conversation when it was measured
    chars: usize,
    /// something was dropped: from here on a new value would move the cut
    cut: bool,
}

#[derive(Default)]
pub struct Auto {
    facts: Mutex<Option<(Instant, Option<Facts>)>>,
    sessions: Mutex<HashMap<String, Measured>>,
}

/// What to drop: `start` characters from the start of the conversation (system message not counted), for a window of `size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub start: usize,
    pub size: usize,
    /// the window moves by 1/n of its size
    pub moves: usize,
}

/// The cut for a conversation of `total` characters in a window of `size`; None when all of it fits. It only moves forward,
/// `size / moves` at a time.
pub fn cut(total: usize, size: usize, moves: usize) -> Option<Cut> {
    if total <= size {
        return None;
    }
    let block = (size / moves.max(1)).max(1);
    Some(Cut { start: (total - size).div_ceil(block) * block, size, moves })
}

/// Tokens the conversation may use: the context less the answer, the tool list, the ledger's notes and 1/8 for estimates and
/// the opening message of a cut run.
fn budget(ctx: usize, tools_chars: usize) -> usize {
    let answer = (ctx / 8).min(32_768);
    let rest = ctx.saturating_sub(answer + tools_chars / 3 + NOTES.min(ctx / 8));
    rest - rest / 8
}

impl Auto {
    /// The server's context and the model's layers; None when the server does not say.
    async fn facts(&self, http: &reqwest::Client, upstream: &str) -> Option<Facts> {
        let old = self.facts.lock().unwrap().clone();
        if let Some((at, facts)) = &old {
            if at.elapsed() < REFRESH {
                return facts.clone();
            }
        }
        let known = old.and_then(|(_, f)| f);
        // a server that is busy or restarting keeps the last answer
        let now = ask(http, upstream).await.or_else(|| known.clone());
        if now != known || known.is_none() {
            match &now {
                Some(f) => eprintln!("terrabeam: window auto: {}", f.describe()),
                None => eprintln!("terrabeam: window auto: the server does not report its context size, so the whole history is sent; give --ledger-window a number of tokens"),
            }
        }
        *self.facts.lock().unwrap() = Some((Instant::now(), now.clone()));
        now
    }

    /// The cut for this request, before anything is added to it. `first` is the first message after the system message.
    pub async fn plan(&self, http: &reqwest::Client, upstream: &str, session: &str, body: &Value, first: usize, chars: &[usize]) -> Option<Cut> {
        let facts = self.facts(http, upstream).await?;
        let tools = body.get("tools").filter(|t| !t.is_null()).map_or(0, |t| t.to_string().len());
        let system: usize = chars[..first].iter().sum();
        let tokens = budget(facts.ctx, tools + system);
        let total: usize = chars[first..].iter().sum();
        // no text has more than about one token per character, so a short conversation needs no measuring
        if total + PER_MESSAGE * chars.len() <= tokens {
            return None;
        }
        let plan = |m: Measured| cut(total, tokens * m.tenths / 10, facts.moves());
        let mut m = self.measure(http, upstream, session, body, first, total, false).await;
        if plan(m).is_some() && !m.cut {
            // the first cut: on this conversation as it is now, not on how it began
            if m.chars != total {
                m = self.measure(http, upstream, session, body, first, total, true).await;
            }
            if plan(m).is_some() {
                if let Some(kept) = self.sessions.lock().unwrap().get_mut(session) {
                    kept.cut = true;
                }
            }
        }
        plan(m)
    }

    /// Characters per token of this conversation. Kept per session; once something was dropped it is only ever lowered,
    /// because a new value moves the cut.
    #[allow(clippy::too_many_arguments)]
    async fn measure(&self, http: &reqwest::Client, upstream: &str, session: &str, body: &Value, first: usize, total: usize, again: bool) -> Measured {
        let old = self.sessions.lock().unwrap().get(session).copied().filter(|m| total >= m.chars / 2);
        if let Some(m) = old.filter(|m| !again && total <= m.chars + m.chars / 8) {
            return m;
        }
        let texts: Vec<String> = body["messages"].as_array().into_iter().flatten().skip(first).map(message_text).collect();
        // the older half may be prose and the newer half, which stays, dense tables: the denser one counts
        let half = texts.len() / 2;
        let whole = density(http, upstream, &texts).await;
        let newer = density(http, upstream, &texts[half..]).await;
        let new = match (whole, newer) {
            (Some(a), Some(b)) => a.min(b),
            // no tokenizer: the same careful 2 as --ledger-window-cpt
            _ => old.map_or(20, |m| m.tenths),
        };
        let cut = old.is_some_and(|m| m.cut);
        let tenths = old.filter(|m| m.cut).map_or(new, |m| m.tenths.min(new));
        let measured = Measured { tenths, chars: total, cut };
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.len() >= MAX_SESSIONS && !sessions.contains_key(session) {
            sessions.clear();
        }
        sessions.insert(session.to_string(), measured);
        measured
    }
}

/// Everything of a message that reaches the prompt and that `message_chars` counts.
fn message_text(m: &Value) -> String {
    let mut out = crate::history::text_of(m);
    for call in m["tool_calls"].as_array().into_iter().flatten() {
        for part in ["name", "arguments"] {
            out.push_str(call["function"][part].as_str().unwrap_or(""));
        }
    }
    out.push_str(m["reasoning_content"].as_str().or_else(|| m["reasoning"].as_str()).unwrap_or(""));
    out
}

/// Characters per token in tenths, rounded down, with the chat template's share; from llama.cpp's `/tokenize`.
async fn density(http: &reqwest::Client, upstream: &str, texts: &[String]) -> Option<usize> {
    let text = texts.concat();
    if text.is_empty() {
        return None;
    }
    let r = http.post(format!("{upstream}/tokenize")).timeout(Duration::from_secs(30)).json(&serde_json::json!({"content": text})).send().await.ok()?;
    let v: Value = r.error_for_status().ok()?.json().await.ok()?;
    let tokens = v["tokens"].as_array()?.len() + PER_MESSAGE * texts.len();
    Some((text.len() * 10 / tokens.max(1)).clamp(5, 60))
}

async fn ask(http: &reqwest::Client, upstream: &str) -> Option<Facts> {
    let get = |path: &'static str| async move {
        let r = http.get(format!("{upstream}{path}")).timeout(Duration::from_secs(5)).send().await.ok()?;
        r.error_for_status().ok()?.json::<Value>().await.ok()
    };
    // llama.cpp: the context of one slot, and the file it runs
    if let Some(p) = get("/props").await {
        if let Some(ctx) = p["default_generation_settings"]["n_ctx"].as_u64().filter(|n| *n > 0) {
            let layers = p["model_path"].as_str().and_then(|m| layers(Path::new(m)));
            return Some(Facts { ctx: ctx as usize, layers });
        }
    }
    // vLLM and SGLang: max_model_len
    let m = get("/v1/models").await?;
    let ctx = m["data"][0]["max_model_len"].as_u64().filter(|n| *n > 0)?;
    Some(Facts { ctx: ctx as usize, layers: None })
}

/// The layers of a local GGUF; None when the file is not here or not readable.
pub fn layers(path: &Path) -> Option<Layers> {
    let mut r = BufReader::with_capacity(1 << 16, std::fs::File::open(path).ok()?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || u32_(&mut r)? < 2 {
        return None;
    }
    let (_tensors, n_kv) = (u64_(&mut r)?, u64_(&mut r)?);
    let mut kv: HashMap<String, Vec<u64>> = HashMap::new();
    let mut arch = None;
    for _ in 0..n_kv.min(1 << 16) {
        let key = string(&mut r)?;
        let ty = u32_(&mut r)?;
        if key == "general.architecture" && ty == 8 {
            arch = Some(string(&mut r)?);
            continue;
        }
        // the tokenizer's long lists come after the model's own keys
        if key.starts_with("tokenizer.") && arch.as_ref().is_some_and(|a| kv.contains_key(&format!("{a}.block_count"))) {
            break;
        }
        let v = numbers(&mut r, ty)?;
        kv.insert(key, v);
    }
    let arch = arch?;
    let get = |k: &str| kv.get(&format!("{arch}.{k}"));
    let one = |k: &str| get(k).and_then(|v| v.first()).copied().filter(|n| *n > 0);
    let mtp = one("nextn_predict_layers").unwrap_or(0);
    let blocks = one("block_count")?.saturating_sub(mtp) as usize;
    let state_model = kv.keys().any(|k| k.starts_with(&format!("{arch}.ssm.")) || k.starts_with(&format!("{arch}.wkv.")));
    let attention = match get("attention.head_count_kv") {
        Some(v) if v.len() > 1 => v.iter().take(blocks).filter(|n| **n > 0).count(),
        // state layers without a per-layer list (Mamba, RWKV)
        _ if state_model => 0,
        _ => blocks,
    };
    Some(Layers {
        attention,
        state: blocks - attention.min(blocks),
        top_k: one("attention.indexer.top_k").map(|n| n as usize),
        sliding: one("attention.sliding_window").is_some(),
    })
}

fn u32_(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn u64_(r: &mut impl Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn string(r: &mut impl Read) -> Option<String> {
    let n = u64_(r)?;
    if n > 1 << 24 {
        return None;
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b).ok()?;
    Some(String::from_utf8_lossy(&b).into_owned())
}

/// A value as whole numbers: a scalar is a list of one; strings, floats and lists of them are read past and come back empty.
fn numbers(r: &mut impl Read, ty: u32) -> Option<Vec<u64>> {
    let width = |t: u32| match t {
        0 | 1 | 7 => Some(1usize),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    let (ty, n) = if ty == 9 { (u32_(r)?, u64_(r)?) } else { (ty, 1) };
    let mut out = vec![];
    for _ in 0..n {
        if ty == 8 {
            string(r)?;
            continue;
        }
        let mut b = [0u8; 8];
        r.read_exact(&mut b[..width(ty)?]).ok()?;
        if ty != 6 && ty != 12 && n <= 4_096 {
            out.push(u64::from_le_bytes(b));
        }
    }
    Some(out)
}

/// `Px` holds one for the life of the server.
pub fn new() -> Arc<Auto> {
    Arc::new(Auto::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gguf(arch: &str, kv: &[(&str, &[u32])]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        let s = |b: &mut Vec<u8>, t: &str| {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((kv.len() as u64 + 1).to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, arch);
        for (k, v) in kv {
            s(&mut b, &format!("{arch}.{k}"));
            if v.len() == 1 {
                b.extend(4u32.to_le_bytes());
            } else {
                b.extend(9u32.to_le_bytes());
                b.extend(4u32.to_le_bytes());
                b.extend((v.len() as u64).to_le_bytes());
            }
            v.iter().for_each(|n| b.extend(n.to_le_bytes()));
        }
        b
    }

    fn read(name: &str, bytes: Vec<u8>) -> Option<Layers> {
        let p = std::env::temp_dir().join(format!("terrabeam-window-{}-{name}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        let l = layers(&p);
        std::fs::remove_file(&p).unwrap();
        l
    }

    #[test]
    fn layers_come_from_the_gguf_header() {
        let hybrid = read("hybrid", gguf("nemochonk", &[
            ("block_count", &[6]), ("nextn_predict_layers", &[1]), ("attention.head_count_kv", &[0, 0, 1, 0, 1, 1]),
            ("attention.indexer.top_k", &[2048]), ("ssm.state_size", &[128]),
        ])).unwrap();
        assert_eq!(hybrid, Layers { attention: 2, state: 3, top_k: Some(2048), sliding: false });
        assert!(hybrid.no_rewind());
        let dense = read("dense", gguf("llama", &[("block_count", &[32]), ("attention.head_count_kv", &[8])])).unwrap();
        assert_eq!(dense, Layers { attention: 32, state: 0, top_k: None, sliding: false });
        assert!(!dense.no_rewind());
        assert!(read("sliding", gguf("g", &[("block_count", &[4]), ("attention.sliding_window", &[1024])])).unwrap().no_rewind());
        assert_eq!(read("mamba", gguf("mamba", &[("block_count", &[4]), ("ssm.state_size", &[16])])).unwrap().state, 4);
        assert_eq!(read("broken", b"GGUF\x03\0\0\0".to_vec()), None);
    }

    #[test]
    fn the_cut_moves_forward_rarely_and_never_leaves_too_much() {
        for moves in [2, 4] {
            let (mut last, mut changed) = (0, 0);
            for total in (0..100_000).step_by(100) {
                let start = cut(total, 10_000, moves).map_or(0, |c| c.start);
                assert!(start >= last && total - start <= 10_000, "{total} {start}");
                assert!(total <= 10_000 || total - start >= 10_000 - 10_000 / moves, "{total} {start}");
                changed += usize::from(start != last);
                last = start;
            }
            assert_eq!(changed, 9 * moves, "one move per 1/{moves} of the window");
        }
        assert_eq!(cut(10_000, 10_000, 2), None);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dense_start_does_not_shrink_the_window_for_good() {
        // '#' is one token, everything else four characters per token
        fn tokens(t: &str) -> usize {
            let dense = t.matches('#').count();
            dense + (t.len() - dense) / 4
        }
        use axum::routing::{get, post};
        let up = axum::Router::new()
            .route("/props", get(|| async { axum::Json(serde_json::json!({"default_generation_settings":{"n_ctx":16384}})) }))
            .route("/tokenize", post(|axum::Json(v): axum::Json<Value>| async move {
                axum::Json(serde_json::json!({"tokens": vec![1; tokens(v["content"].as_str().unwrap())]}))
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, up).await.ok() });

        let (auto, http) = (Auto::default(), reqwest::Client::new());
        let mut messages = vec![serde_json::json!({"role":"user","content":"#".repeat(6_000)})];
        let (mut whole, mut last) = (0, 0);
        for _ in 0..60 {
            let texts: Vec<String> = messages.iter().map(message_text).collect();
            let chars: Vec<usize> = texts.iter().map(String::len).collect();
            let total: usize = chars.iter().sum();
            match auto.plan(&http, &upstream, "s", &serde_json::json!({"messages": messages}), 0, &chars).await {
                None => {
                    assert_eq!(last, 0, "never back to the whole conversation");
                    assert!(tokens(&texts.concat()) <= budget(16_384, 0));
                    whole = total;
                }
                Some(c) => {
                    assert!(c.start >= last, "{} {last}", c.start);
                    last = c.start;
                }
            }
            messages.push(serde_json::json!({"role":"assistant","content":"a".repeat(800)}));
        }
        // 6,000 dense tokens leave room for about 19,000 more characters; by the first measurement it would be 10,000
        assert!(whole >= 22_000, "{whole}");
        assert!(last > 0);
    }

    #[test]
    fn the_budget_leaves_room_for_the_answer() {
        assert!(budget(524_288, 0) + 32_768 + NOTES <= 524_288);
        assert!(budget(8_192, 0) > 5_000);
        assert_eq!(budget(4_096, 1_000_000), 0);
    }
}
