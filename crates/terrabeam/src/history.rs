//! Canonical history: what the model actually produced, put back when a client sends a trimmed copy.
//!
//! Many clients drop `reasoning_content` from earlier assistant turns, and none of them can know about the library tool steps
//! terrabeam ran on their behalf. Beam models are trained with preserved thinking (Ling-3.0-tiny's template keeps earlier
//! reasoning), and without it multi-turn agent work collapses (Moon-Beam tau2 airline: 0.711 with reasoning kept, 0.045 as
//! clients send it). For every answer the proxy stores the canonical messages (hidden library-tool steps + the final assistant
//! message with its reasoning) under keys taken from what the client received: each tool-call id and a hash of the visible
//! content. On the next request every assistant message that matches a key is replaced by its canonical messages.
//! In memory only, per user + conversation, bounded.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// Keys kept in total. Whole conversations are evicted, least recently used first, and never the one being written: dropping
/// single old keys would make a long conversation's early turns revert to the client's trimmed form mid-history, which
/// changes the prompt prefix (a full re-prefill for a hybrid model with a multi-million-token context).
const CAP: usize = 262_144;

/// insertion-ordered map with a size cap: (entries, keys oldest first)
pub type Lru<V> = Mutex<(HashMap<String, V>, VecDeque<String>)>;

#[derive(Default)]
struct Scopes {
    /// scope -> (key -> canonical messages)
    map: HashMap<String, HashMap<String, Vec<Value>>>,
    /// scopes, least recently used first
    order: VecDeque<String>,
    keys: usize,
}

#[derive(Default)]
pub struct History {
    map: Mutex<Scopes>,
}

fn touch(order: &mut VecDeque<String>, scope: &str) {
    if let Some(p) = order.iter().rposition(|s| s == scope) {
        order.remove(p);
    }
    order.push_back(scope.to_string());
}

fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn h(s: &str) -> String {
    hex::encode(&Sha256::digest(s.as_bytes())[..12])
}

pub(crate) fn text_cow(m: &Value) -> Cow<'_, str> {
    match m.get("content") {
        Some(Value::String(s)) => Cow::Borrowed(s.as_str()),
        Some(Value::Array(p)) => {
            Cow::Owned(p.iter().filter_map(|x| x.get("text").and_then(|t| t.as_str())).collect::<Vec<_>>().join("\n"))
        }
        _ => Cow::Borrowed(""),
    }
}

pub(crate) fn text_of(m: &Value) -> String {
    text_cow(m).into_owned()
}

/// Keys of an assistant message as a client would send it back.
/// Keys of an assistant message: its tool-call ids, and its text together with the user turn it answers (`prev_user`). The
/// user turn is part of the key because short answers repeat: in a long conversation "Noted." or "Conference Room C." can
/// answer many turns, and matching by text alone put a new answer's reasoning into an earlier turn, which changed the prompt
/// millions of tokens before its end (and forced llama.cpp to re-read all of it).
pub fn keys(scope: &str, m: &Value, prev_user: &str) -> Vec<String> {
    let mut k = vec![];
    for tc in m.get("tool_calls").and_then(|t| t.as_array()).into_iter().flatten() {
        if let Some(id) = tc.get("id").and_then(|i| i.as_str()).filter(|s| !s.is_empty()) {
            k.push(format!("{scope}|id|{id}"));
        }
    }
    let c = norm(&text_of(m));
    if !c.is_empty() {
        k.push(format!("{scope}|c|{}|{}", h(&c), h(&norm(prev_user))));
    }
    k
}

impl History {
    /// `visible` = the assistant message the client received; `canonical` = the messages that really happened (hidden tool
    /// steps first, the final assistant message with reasoning last).
    pub fn store(&self, scope: &str, visible: &Value, canonical: Vec<Value>, prev_user: &str) {
        let ks = keys(scope, visible, prev_user);
        if ks.is_empty() || canonical.is_empty() {
            return;
        }
        let mut g = self.map.lock().unwrap();
        let g = &mut *g;
        let sc = g.map.entry(scope.to_string()).or_default();
        for k in ks {
            if sc.insert(k, canonical.clone()).is_none() {
                g.keys += 1;
            }
        }
        touch(&mut g.order, scope);
        while g.keys > CAP && g.order.len() > 1 {
            let Some(old) = g.order.pop_front() else { break };
            if let Some(m) = g.map.remove(&old) {
                g.keys -= m.len();
            }
        }
    }

    /// Replace each matching assistant message with its canonical messages. Returns how many were restored.
    pub fn restore(&self, scope: &str, msgs: &mut Vec<Value>) -> usize {
        let mut g = self.map.lock().unwrap();
        let g = &mut *g;
        let Some(sc) = g.map.get(scope) else { return 0 };
        let mut out = Vec::with_capacity(msgs.len());
        let mut n = 0;
        let mut prev = String::new();
        for m in msgs.drain(..) {
            let role = m.get("role").and_then(|r| r.as_str());
            if role == Some("user") {
                prev = text_of(&m);
            }
            let found = if role == Some("assistant") { keys(scope, &m, &prev).iter().find_map(|k| sc.get(k)).cloned() } else { None };
            match found {
                Some(canon) => {
                    n += 1;
                    out.extend(canon);
                }
                None => out.push(m),
            }
        }
        *msgs = out;
        if n > 0 {
            touch(&mut g.order, scope);
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn restores_reasoning_and_hidden_steps() {
        let hst = History::default();
        let visible = json!({"role": "assistant", "content": "Paris."});
        let canon = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "search_library", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": "[1] ..."}),
            json!({"role": "assistant", "content": "Paris.", "reasoning_content": "The passage says Paris."}),
        ];
        hst.store("u|s", &visible, canon.clone(), "Capital?");
        // client sends the answer back with different whitespace and no reasoning
        let mut msgs = vec![json!({"role": "user", "content": "Capital?"}), json!({"role": "assistant", "content": " Paris. "}), json!({"role": "user", "content": "And Spain?"})];
        assert_eq!(hst.restore("u|s", &mut msgs), 1);
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[3]["reasoning_content"], "The passage says Paris.");
        // other conversations never see it
        let mut other = vec![json!({"role": "assistant", "content": "Paris."})];
        assert_eq!(hst.restore("u|other", &mut other), 0);
    }

    #[test]
    fn the_same_answer_to_another_turn_is_left_alone() {
        let hst = History::default();
        let visible = json!({"role": "assistant", "content": "Noted."});
        hst.store("u|s", &visible, vec![json!({"role": "assistant", "content": "Noted.", "reasoning_content": "r"})], "Book the room for Friday.");
        let mut msgs = vec![
            json!({"role": "user", "content": "My flight is KL 2115."}),
            json!({"role": "assistant", "content": "Noted."}),
            json!({"role": "user", "content": "Book the room for Friday."}),
            json!({"role": "assistant", "content": "Noted."}),
            json!({"role": "user", "content": "Which room?"}),
        ];
        let before = msgs.clone();
        assert_eq!(hst.restore("u|s", &mut msgs), 1, "only the answer to its own turn");
        assert_eq!(msgs[1], before[1], "an earlier identical answer keeps its bytes");
        assert_eq!(msgs[3]["reasoning_content"], "r");
    }

    #[test]
    fn matches_tool_calls_by_id() {
        let hst = History::default();
        let v = json!({"role": "assistant", "content": null, "tool_calls": [{"id": "abc", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]});
        let mut c = v.clone();
        c["reasoning_content"] = json!("need weather");
        hst.store("s", &v, vec![c], "");
        let mut msgs = vec![json!({"role": "assistant", "tool_calls": [{"id": "abc", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]})];
        assert_eq!(hst.restore("s", &mut msgs), 1);
        assert_eq!(msgs[0]["reasoning_content"], "need weather");
    }
}
