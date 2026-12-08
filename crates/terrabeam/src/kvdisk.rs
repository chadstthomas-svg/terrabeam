//! Conversation caches on disk (terrabeam 0.7.1, `--kv-disk`): the tier under VRAM and RAM. After a long turn llama-server
//! writes its slot (the KV cache of everything it just read) to a file; when that conversation comes back after another one
//! took the slot, or after a restart, terrabeam reads the file back before the request, and llama-server only processes what
//! is new. A 1M-token conversation then resumes in seconds instead of a full prefill (~27 min for MB3 on an RTX A2000).
//! One slot (`-np 1`); files in `<home>/kv/<model, quant, cache, context>/`, the oldest removed past the size cap.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Characters per token for the "long enough to keep" test (conservative: CSV ~1.6, prose ~4.5)
const CHARS_PER_TOKEN: usize = 3;

pub struct KvDisk {
    /// llama-server's --slot-save-path
    pub dir: PathBuf,
    /// keep conversations from this many tokens (estimated from characters)
    pub min_tokens: usize,
    /// cap on the directory, bytes
    pub max_bytes: u64,
    /// the conversation the slot holds now (None after a start)
    current: tokio::sync::Mutex<Option<String>>,
}

/// `<home>/kv/<model>-<quant>-<cache>-<ctx>`: a saved slot only loads into the same model, cache type and a context at least as
/// long, so each setup keeps its own files.
pub fn dir_for(home: &Path, model: &str, quant: &str, kv: &str, ctx: u64) -> PathBuf {
    let s: String = format!("{model}-{quant}-{kv}-{ctx}").chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '-' }).collect();
    home.join("kv").join(s)
}

/// A conversation's file name: a hash of what starts its prompt (the tools and the messages up to the first user turn), so
/// every later request of the conversation finds it. Two conversations that start alike share a file; llama-server then keeps
/// only the part of the restored cache that matches.
pub fn conv_key(v: &Value) -> Option<String> {
    let msgs = v.get("messages")?.as_array()?;
    let first_user = msgs.iter().position(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))?;
    let mut h = Sha256::new();
    h.update(serde_json::to_vec(v.get("tools").unwrap_or(&Value::Null)).unwrap_or_default());
    for m in &msgs[..=first_user] {
        h.update(serde_json::to_vec(m).unwrap_or_default());
    }
    Some(hex::encode(&h.finalize()[..12]))
}

fn chars(v: &Value) -> usize {
    v.get("messages").and_then(|m| m.as_array()).into_iter().flatten().map(|m| match m.get("content") {
        Some(Value::String(s)) => s.len(),
        Some(Value::Array(p)) => p.iter().filter_map(|x| x.get("text").and_then(|t| t.as_str())).map(str::len).sum(),
        _ => 0,
    }).sum()
}

impl KvDisk {
    pub fn new(dir: PathBuf, min_tokens: usize, max_bytes: u64) -> std::io::Result<KvDisk> {
        std::fs::create_dir_all(&dir)?;
        Ok(KvDisk { dir, min_tokens, max_bytes, current: tokio::sync::Mutex::new(None) })
    }

    fn file(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.bin"))
    }

    /// Before a request: when the slot holds another conversation and this one has a file, load it into the slot. Returns the
    /// conversation's key when the request is long enough to keep after it.
    pub async fn before(&self, http: &reqwest::Client, upstream: &str, v: &Value) -> Option<String> {
        let key = conv_key(v)?;
        let mut cur = self.current.lock().await;
        if cur.as_deref() != Some(key.as_str()) {
            if self.file(&key).is_file() {
                let t = Instant::now();
                match slot(http, upstream, "restore", &format!("{key}.bin")).await {
                    Ok(r) => eprintln!("terrabeam: kv-disk: conversation {key} back from disk ({} tokens, {:.2} GB) in {:.1} s",
                        r["n_restored"].as_u64().unwrap_or(0), r["n_read"].as_u64().unwrap_or(0) as f64 / 1e9, t.elapsed().as_secs_f64()),
                    Err(e) => eprintln!("terrabeam: kv-disk: could not restore {key} ({e}); the prompt is read again"),
                }
            }
            *cur = Some(key.clone());
        }
        (chars(v) >= self.min_tokens * CHARS_PER_TOKEN).then_some(key)
    }

    /// After a long request: publish a complete slot file, then keep the directory under its cap.
    /// Atomic publication only, not fsync durability; the tracked key still does not serialize concurrent requests.
    pub async fn save(&self, http: &reqwest::Client, upstream: &str, key: &str) {
        let cur = self.current.lock().await;
        if cur.as_deref() != Some(key) {
            return;
        }
        let t = Instant::now();
        let saved = async {
            let mut nonce = [0u8; 16];
            getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
            let temp = format!("{key}-{}.tmp", hex::encode(nonce));
            // ponytail: failed temporaries can exceed the cap; reclaim only once the backend is known to be idle.
            // A timed-out backend may still be writing, so leave them outside restoration and .bin pruning.
            let r = slot(http, upstream, "save", &temp).await?;
            // Never unlink the old file to make replacement work (including on Windows).
            std::fs::rename(self.dir.join(temp), self.file(key)).map_err(|e| e.to_string())?;
            Ok::<_, String>(r)
        }.await;
        match saved {
            Ok(r) => {
                eprintln!("terrabeam: kv-disk: conversation {key} saved ({} tokens, {:.2} GB) in {:.1} s",
                    r["n_saved"].as_u64().unwrap_or(0), r["n_written"].as_u64().unwrap_or(0) as f64 / 1e9, t.elapsed().as_secs_f64());
                prune(&self.dir, self.max_bytes, Some(&self.file(key)));
            }
            Err(e) => eprintln!("terrabeam: kv-disk: could not save {key}: {e}"),
        }
    }
}

/// POST /slots/0?action=save|restore {"filename": "<filename>"}
async fn slot(http: &reqwest::Client, upstream: &str, action: &str, filename: &str) -> Result<Value, String> {
    let r = http.post(format!("{upstream}/slots/0?action={action}")).json(&json!({"filename": filename}))
        .timeout(std::time::Duration::from_secs(1800)).send().await.map_err(|e| e.to_string())?;
    let ok = r.status().is_success();
    let v: Value = r.json().await.map_err(|e| e.to_string())?;
    if ok { Ok(v) } else { Err(v["error"]["message"].as_str().unwrap_or("error").to_string()) }
}

/// Remove the oldest files until the directory holds at most `max` bytes (never `keep`).
pub fn prune(dir: &Path, max: u64, keep: Option<&Path>) -> Vec<PathBuf> {
    let mut fs: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "bin"))
        .filter_map(|e| { let m = e.metadata().ok()?; Some((m.modified().ok()?, m.len(), e.path())) })
        .collect();
    fs.sort();
    let mut total: u64 = fs.iter().map(|f| f.1).sum();
    let mut gone = vec![];
    for (_, n, p) in fs {
        if total <= max {
            break;
        }
        if Some(p.as_path()) == keep {
            continue;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= n;
            gone.push(p);
        }
    }
    gone
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_keeps_its_key_as_it_grows() {
        let a = json!({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "doc..."}]});
        let b = json!({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "doc..."},
            {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]});
        let other = json!({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "another doc"}]});
        assert_eq!(conv_key(&a), conv_key(&b));
        assert_ne!(conv_key(&a), conv_key(&other));
        let tools = json!({"tools": [{"type": "function"}], "messages": a["messages"]});
        assert_ne!(conv_key(&a), conv_key(&tools), "the tool list is part of the prompt");
        assert_eq!(conv_key(&a).unwrap().len(), 24);
        assert!(conv_key(&json!({"messages": [{"role": "system", "content": "s"}]})).is_none());
        assert!(dir_for(Path::new("/h"), "CTRL-35B-A3B", "LB-IQ1_S", "tbqg1_0:tbq1_0", 1 << 20).ends_with("CTRL-35B-A3B-LB-IQ1_S-tbqg1_0-tbq1_0-1048576"));
    }

    #[tokio::test]
    async fn save_publishes_only_after_backend_success() {
        use axum::{extract::OriginalUri, http::StatusCode, routing::post, Json, Router};
        use std::sync::{Arc, Mutex};

        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).unwrap();
        let d = std::env::temp_dir().join(format!("tb-kvdisk-save-{}", hex::encode(nonce)));
        std::fs::create_dir(&d).unwrap();
        let mut kd = KvDisk::new(d.clone(), 0, 0).unwrap(); // Any pruning on failure would delete the unrelated cache.
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let s2 = seen.clone();
        let dir = d.clone();
        let up = Router::new().route("/slots/0", post(move |OriginalUri(uri): OriginalUri, Json(v): Json<Value>| {
            let seen = s2.clone();
            let dir = dir.clone();
            async move {
                assert_eq!(uri.query(), Some("action=save"));
                let filename = v["filename"].as_str().unwrap();
                let fail = {
                    let mut seen = seen.lock().unwrap();
                    seen.push(filename.to_string());
                    seen.len() == 1
                };
                std::fs::write(dir.join(filename), if fail { b"partial".as_slice() } else { b"complete cache".as_slice() }).unwrap();
                if fail {
                    (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "incomplete save"}})))
                } else {
                    (StatusCode::OK, Json(json!({"n_saved": 42, "n_written": 14})))
                }
            }
        }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}", l.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(l, up).await.unwrap() });
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let key = kd.before(&http, &upstream, &json!({"messages": [{"role": "user", "content": "doc"}]})).await.unwrap();
        std::fs::write(kd.file(&key), b"old cache").unwrap();
        std::fs::write(d.join("unrelated.bin"), b"other cache").unwrap();
        std::fs::write(d.join("note.txt"), b"keep").unwrap();
        let files = || std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().path()).collect::<std::collections::BTreeSet<_>>();

        kd.save(&http, &upstream, &key).await;
        assert_eq!(std::fs::read(kd.file(&key)).unwrap(), b"old cache");
        assert_eq!(std::fs::read(d.join("unrelated.bin")).unwrap(), b"other cache");
        assert_eq!(std::fs::read(d.join("note.txt")).unwrap(), b"keep");
        let failed = seen.lock().unwrap()[0].clone();
        assert_eq!(Path::new(&failed).components().count(), 1);
        assert_eq!(Path::new(&failed).extension().unwrap(), "tmp");
        assert_eq!(std::fs::read(d.join(&failed)).unwrap(), b"partial");
        let expected = [kd.file(&key), d.join("unrelated.bin"), d.join("note.txt"), d.join(&failed)].into_iter().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(files(), expected, "only the quarantined partial file may be added");

        kd.max_bytes = 1024;
        kd.save(&http, &upstream, &key).await;
        assert_eq!(std::fs::read(kd.file(&key)).unwrap(), b"complete cache");
        assert_eq!(std::fs::read(d.join("unrelated.bin")).unwrap(), b"other cache");
        assert_eq!(std::fs::read(d.join("note.txt")).unwrap(), b"keep");
        assert_eq!(std::fs::read(d.join(&failed)).unwrap(), b"partial");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_ne!(seen[0], seen[1], "each save needs its own temporary filename");
        assert_eq!(Path::new(&seen[1]).components().count(), 1);
        assert_eq!(Path::new(&seen[1]).extension().unwrap(), "tmp");
        assert_eq!(files(), expected, "the successful temporary must be renamed, not left behind");
        server.abort();
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_oldest_files_go_first() {
        let d = std::env::temp_dir().join(format!("tb-kvdisk-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (i, n) in ["a", "b", "c"].iter().enumerate() {
            std::fs::write(d.join(format!("{n}.bin")), vec![0u8; 100]).unwrap();
            let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + i as u64);
            std::fs::File::options().write(true).open(d.join(format!("{n}.bin"))).unwrap().set_modified(t).unwrap();
        }
        std::fs::write(d.join("note.txt"), "x").unwrap();
        // "a" is the oldest but just saved: kept; "b" goes
        let gone = prune(&d, 200, Some(&d.join("a.bin")));
        assert_eq!(gone, vec![d.join("b.bin")]);
        assert!(d.join("a.bin").exists() && d.join("c.bin").exists() && d.join("note.txt").exists());
        std::fs::remove_dir_all(&d).ok();
    }
}
