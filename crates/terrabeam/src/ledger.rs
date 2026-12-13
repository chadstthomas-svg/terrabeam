//! Session ledger: a working memory for very long conversations (Moon-Beam 2's 3M-token window).
//!
//! Long-context models see every earlier turn but often fail to *use* a fact stated hundreds of thousands of tokens back, and
//! pick the old value of a fact that was later updated. The ledger indexes every turn of the conversation it is sent (once:
//! later requests only add the new turns; a conversation that diverges at turn i is cut back to i and re-indexed from
//! there), retrieves the excerpts that answer the new question (BM25 + static embeddings, re-ranked by the cross-encoder,
//! with a small recency bias) and the proxy writes them into the last user turn, where a Tablinum-trained model looks for
//! the answer. Updates: a later user turn that restates an earlier one with an update cue ("Update: ... instead") is shown as
//! the latest value and the earlier one is marked as replaced.
//!
//! Invariants: excerpts only ever come from the request being answered (the index holds nothing else for that conversation),
//! the question itself is never indexed, and nothing is written to disk.

use crate::history;
use engram::embed::StaticEmbed;
use engram::memindex::{self, MemIndex};
use engram::rerank::CrossEncoder;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// no ledger
    #[default]
    Off,
    /// excerpts are added to the last user turn automatically
    Auto,
    /// only the recall_conversation tool (with the tool loop on)
    Tool,
    /// both
    Both,
}

/// The instruction under excerpts of the conversation (when no library passage is in the block).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Tail {
    /// the V1 library wording the Beam models are trained on ("use a passage only if it states the answer ...")
    #[default]
    Library,
    /// for the user's own conversation: the latest of two disagreeing excerpts is current, combine several when needed
    Conversation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Supersede {
    /// show both, the earlier one marked as replaced and the later one as the latest value
    #[default]
    Mark,
    /// drop the replaced excerpt
    Drop,
    Off,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Cfg {
    pub mode: Mode,
    /// excerpts per question (conversation)
    pub k: usize,
    /// excerpts per question when the context is one long document
    pub k_doc: usize,
    /// the ledger only acts on requests with at least this many characters of text
    pub min_chars: usize,
    /// cross-encoder logit an excerpt needs
    pub min_score: f32,
    pub supersede: Supersede,
    /// retrieval hops for documents (2: facts about the entities found in the first hop)
    pub hops: usize,
    /// total characters of excerpts
    pub max_chars: usize,
    /// the instruction under excerpts of the conversation alone: Library (the trained V1 wording) or Conversation
    pub tail: Tail,
    /// sliding window: upstream gets the system message, the most recent ~window tokens of history and the last user turn
    /// with excerpts from the whole conversation (None = the full history)
    pub window: Option<usize>,
    /// the evidence ledger: current values of the conversation's records (tables, documents, diagrams, changes) ahead of the
    /// excerpts, with sums and rankings computed by terrabeam (see `evidence`)
    pub evidence: bool,
    /// score and filter candidate excerpts with the cross-encoder (false skips ORT cross-encoder inference for low-latency BM25+static+evidence recall)
    pub rerank: bool,
    /// maximum candidate chunks per sub-question sent to the cross-encoder after RRF pre-ranking across BM25/exact-id/static lists (0 = uncapped)
    pub cand_rerank: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { mode: Mode::Off, k: 6, k_doc: 12, min_chars: MIN_CHARS, min_score: 0.0, supersede: Supersede::Mark, hops: 2, max_chars: 4000, tail: Tail::Library, window: None, evidence: true, rerank: true, cand_rerank: 24 }
    }
}

/// A turn up to this many bytes is one chunk (a planted "Quick note for later: ..." stays whole).
const WHOLE: usize = 600;
/// Longer turns are cut into sentence windows of about this many bytes.
const CHUNK: usize = 300;
/// Candidates per sub-question and retriever.
const CAND: usize = 32;
const MAX_SESS: usize = 6;
const MAX_BYTES: usize = 1 << 30;
/// Words that mark a later statement as replacing an earlier one.
const UPDATE_CUES: &[&str] = &["update", "updated", "instead", "actually", "correction", "changed", "change", "no longer", "now", "moved", "rescheduled", "replaced"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    /// the body of the long last user message (a pasted document)
    Doc,
}

struct Chunk {
    /// message index in the request
    turn: u32,
    role: Role,
    /// sentence ordinal of the chunk's first sentence (global, in conversation order)
    ord: u32,
    off: usize,
    len: u32,
}

#[derive(Default)]
struct Sess {
    turn_hash: Vec<u64>,
    turn_msg: Vec<u32>,
    turn_first_chunk: Vec<u32>,
    turn_first_sent: Vec<u32>,
    chunks: Vec<Chunk>,
    arena: String,
    ix: MemIndex,
    next_sent: u32,
    ev: crate::evidence::Evidence,
}

impl Sess {
    fn text(&self, c: &Chunk) -> &str {
        &self.arena[c.off..c.off + c.len as usize]
    }
    fn bytes(&self) -> usize {
        self.arena.len() + self.chunks.len() * 32 + self.ix.bytes() + self.ev.bytes()
    }
}

#[derive(Clone, Debug)]
pub struct Excerpt {
    pub turn: u32,
    pub role: Role,
    pub ord: u32,
    pub text: String,
    pub score: f32,
    /// this excerpt was restated later (message index of the newer one)
    pub replaced_by: Option<u32>,
    /// this excerpt restates an earlier one (message index of the older one)
    pub replaces: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Recall {
    pub hits: Vec<Excerpt>,
    pub chunks: usize,
    pub turns: usize,
    pub new_turns: usize,
    pub ingest_ms: u64,
    pub recall_ms: u64,
    /// total sentences indexed (for "sentence i of n" labels)
    pub sentences: u32,
    /// message count of the conversation (for "turn i of n" labels)
    pub messages: u32,
    /// evidence lines: current values, computed sums and rankings (ahead of the excerpts)
    pub facts: Vec<String>,
}

impl Recall {
    pub fn header(&self) -> String {
        let turns: Vec<String> = self.hits.iter().map(|h| (h.turn + 1).to_string()).collect();
        format!(
            "chunks={};turns={};new_turns={};hits={};hit_turns={};facts={};ingest_ms={};recall_ms={}",
            self.chunks, self.turns, self.new_turns, self.hits.len(), turns.join(","), self.facts.len(), self.ingest_ms, self.recall_ms
        )
    }
}

pub struct Ledger {
    pub cfg: Cfg,
    embed: Option<Arc<StaticEmbed>>,
    ce: Option<Arc<CrossEncoder>>,
    /// sessions, least recently used first
    sessions: Mutex<Vec<(String, Arc<Mutex<Sess>>)>>,
}

fn take_unique_units_by_text(
    ranked: Vec<(f32, u64)>,
    limit: usize,
    mut unit_text: impl FnMut(u64) -> String,
) -> Vec<(f32, u64)> {
    let mut seen = HashSet::new();
    ranked
        .into_iter()
        .filter(|&(_, unit)| seen.insert(unit_text(unit)))
        .take(limit)
        .collect()
}

/// The turns of a request the ledger indexes: user and assistant messages before the last user message (the question),
/// as (role, message index, text). System and tool messages are left out.
pub fn turns_borrowed<'a>(msgs: &'a [Value], last_user: usize) -> Vec<(Role, u32, Cow<'a, str>)> {
    msgs[..last_user.min(msgs.len())]
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let role = match m.get("role").and_then(|r| r.as_str()) {
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                _ => return None,
            };
            let t = history::text_cow(m);
            (!t.trim().is_empty()).then_some((role, i as u32, t))
        })
        .collect()
}

/// Owned variant of [`turns_borrowed`] preserved for existing callers and tests.
#[allow(dead_code)]
pub fn turns_of(msgs: &[Value], last_user: usize) -> Vec<(Role, u32, String)> {
    turns_borrowed(msgs, last_user).into_iter().map(|(r, i, t)| (r, i, t.into_owned())).collect()
}

/// The conversation a request holds, borrowing message strings when they are JSON string values (no per-turn heap copy):
/// every user/assistant turn before the last user turn, plus the body of that turn when it is a long pasted document.
pub fn conversation_borrowed<'a>(msgs: &'a [Value]) -> (Vec<(Role, u32, Cow<'a, str>)>, u32) {
    let Some(i) = msgs.iter().rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user")) else {
        return (turns_borrowed(msgs, msgs.len()), msgs.len() as u32);
    };
    let mut t = turns_borrowed(msgs, i);
    let text = history::text_cow(&msgs[i]);
    if text.len() > crate::inject::LONG {
        let start = match crate::inject::block_start(&text) {
            Some(b) => b,
            None => crate::inject::question_of(&text).0,
        };
        if start > 0 {
            let doc = match text {
                Cow::Borrowed(s) => Cow::Borrowed(s[..start].trim_end()),
                Cow::Owned(mut s) => {
                    s.truncate(start);
                    let len = s.trim_end().len();
                    s.truncate(len);
                    Cow::Owned(s)
                }
            };
            t.push((Role::Doc, i as u32, doc));
        }
    }
    (t, (i + 1) as u32)
}

/// The conversation a request holds, as owned ledger turns.
pub fn conversation_of(msgs: &[Value]) -> (Vec<(Role, u32, String)>, u32) {
    let (t, n) = conversation_borrowed(msgs);
    (t.into_iter().map(|(r, i, s)| (r, i, s.into_owned())).collect(), n)
}

fn hash(role: Role, s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (role as u8).hash(&mut h);
    s.hash(&mut h);
    h.finish()
}

/// Byte ranges of sentences: a sentence ends after `.`, `!` or `?` followed by whitespace, or at a newline.
fn sentences(t: &str) -> Vec<(usize, usize)> {
    let b = t.as_bytes();
    let mut out = vec![];
    let mut s = 0;
    let mut i = 0;
    while i < b.len() {
        let end = if b[i] == b'\n' {
            Some(i + 1)
        } else if matches!(b[i], b'.' | b'!' | b'?') && (i + 1 == b.len() || b[i + 1].is_ascii_whitespace()) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(e) = end {
            if t[s..e].trim().len() > 1 {
                out.push((s, e));
            }
            s = e;
        }
        i += 1;
    }
    if t[s..].trim().len() > 1 {
        out.push((s, t.len()));
    }
    out
}

/// Sentences of running prose (documents): a sentence ends after `.`, `!` or `?` (and any closing quotes or brackets) followed by
/// whitespace, or at a blank line; a single newline (hard-wrapped text) is just a space.
fn prose_sentences(t: &str) -> Vec<(usize, usize)> {
    let b = t.as_bytes();
    let mut out = vec![];
    let (mut s, mut i) = (0, 0);
    while i < b.len() {
        let mut end = None;
        if b[i] == b'\n' && i + 1 < b.len() && b[i + 1] == b'\n' {
            end = Some(i + 2);
        } else if matches!(b[i], b'.' | b'!' | b'?') {
            let mut j = i + 1;
            loop {
                if j < b.len() && matches!(b[j], b'"' | b'\'' | b')' | b']') {
                    j += 1;
                } else if j + 3 <= b.len() && b[j] == 0xE2 && b[j + 1] == 0x80 && matches!(b[j + 2], 0x9D | 0x99) {
                    j += 3;
                } else {
                    break;
                }
            }
            if j == b.len() || b[j].is_ascii_whitespace() {
                end = Some(j);
            }
        }
        match end {
            Some(e) => {
                if t[s..e].trim().len() > 1 {
                    out.push((s, e));
                }
                s = e;
                i = e;
            }
            None => i += 1,
        }
    }
    if t[s..].trim().len() > 1 {
        out.push((s, t.len()));
    }
    out
}

/// Chunks of one turn: (byte start, byte end, sentences in the chunk). Short turns are one chunk; longer ones sentence windows
/// of about CHUNK bytes; a very long sentence is cut at whitespace. `prose`: a document (see [`prose_sentences`]).
pub(crate) fn chunk_turn(t: &str, prose: bool) -> Vec<(usize, usize, u32)> {
    if t.len() <= WHOLE {
        return vec![(0, t.len(), 1)];
    }
    let mut out: Vec<(usize, usize, u32)> = vec![];
    let mut cur: Option<(usize, usize, u32)> = None;
    for (s, e) in if prose { prose_sentences(t) } else { sentences(t) } {
        let mut parts = vec![];
        if e - s > 2 * CHUNK {
            let mut a = s;
            while a < e {
                let mut z = (a + CHUNK).min(e);
                while z < e && !t.is_char_boundary(z) {
                    z += 1;
                }
                if z < e {
                    // cut after the whitespace character (it may be several bytes: U+200A hair space is three)
                    if let Some((w, ch)) = t[a..z].char_indices().rev().find(|(_, c)| c.is_whitespace()).filter(|&(w, _)| w > CHUNK / 2) {
                        z = a + w + ch.len_utf8();
                    }
                }
                parts.push((a, z));
                a = z;
            }
        } else {
            parts.push((s, e));
        }
        for (ps, pe) in parts {
            match cur {
                Some((cs, ce, n)) if pe - cs <= CHUNK || ce == cs => cur = Some((cs, pe, n + 1)),
                Some(c) => {
                    out.push(c);
                    cur = Some((ps, pe, 1));
                }
                None => cur = Some((ps, pe, 1)),
            }
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
    out
}

/// Sub-questions: the sentences that end in "?" (at most 4); the whole question when there are none.
pub(crate) fn sub_questions(q: &str) -> Vec<String> {
    let qs: Vec<String> = sentences(q).into_iter().map(|(s, e)| q[s..e].trim().to_string()).filter(|s| s.ends_with('?')).take(4).collect();
    if qs.is_empty() {
        vec![q.trim().to_string()]
    } else {
        qs
    }
}

/// A question naming two or more multi-word entities ("the combined fee of the Brightline Energy and Lumen Telecom contracts")
/// also gets one query per entity (the question with the other entities taken out), so each one's facts are retrieved on
/// their own budget. At most 4 queries in all.
pub(crate) fn entity_queries(subs: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for sq in &subs {
        out.push(sq.clone());
        let mut names: Vec<String> = phrases(sq).into_iter().collect();
        names.sort();
        if names.len() < 2 {
            continue;
        }
        for keep in &names {
            let mut q = sq.clone();
            for other in names.iter().filter(|n| *n != keep) {
                if let Some(i) = q.to_lowercase().find(other.as_str()) {
                    q.replace_range(i..i + other.len(), "");
                }
            }
            let q = q.split_whitespace().collect::<Vec<_>>().join(" ").replace(" and ", " ").replace(" , ", ", ");
            if !out.contains(&q) {
                out.push(q);
            }
        }
    }
    out.truncate(4.max(subs.len()));
    out
}

pub(crate) fn content_set(a: &mut memindex::TextAnalyzer, t: &str) -> HashSet<String> {
    memindex::terms(a, t).into_iter().filter(|w| !w.chars().any(|c| c.is_ascii_digit())).collect()
}

fn has_cue(t: &str) -> bool {
    let l = t.to_lowercase();
    let words: HashSet<&str> = l.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    UPDATE_CUES.iter().any(|c| if c.contains(' ') { l.contains(c) } else { words.contains(c) })
}

/// `later` restates `earlier`: most of the earlier statement's content words come back, with an update cue (or nearly all of
/// them without one).
/// Item codes: tokens mixing letters and digits (Q4, PO-25766, SKU-9190), plus a quarter with its year ("q2 2028"), lowercased.
pub(crate) fn codes(t: &str) -> HashSet<String> {
    let toks: Vec<String> = t
        .split(|c: char| !(c.is_alphanumeric() || c == '-'))
        .map(|w| w.trim_matches('-').to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    let mut out = HashSet::new();
    for (i, w) in toks.iter().enumerate() {
        if w.chars().any(|c| c.is_ascii_digit()) && w.chars().any(|c| c.is_alphabetic()) {
            out.insert(w.clone());
            let quarter = w.len() == 2 && w.starts_with('q') && w[1..].chars().all(|c| c.is_ascii_digit());
            if let Some(y) = toks.get(i + 1).filter(|y| quarter && y.len() == 4 && y.chars().all(|c| c.is_ascii_digit())) {
                out.insert(format!("{w} {y}"));
            }
        }
    }
    out
}

/// Names of two or more capitalised words ("Brightline Packaging", "Aaliyah Kowalczyk"), lowercased.
pub(crate) fn phrases(t: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut cur: Vec<String> = vec![];
    let flush = |cur: &mut Vec<String>, out: &mut HashSet<String>| {
        if cur.len() >= 2 {
            out.insert(cur.join(" ").to_lowercase());
        }
        cur.clear();
    };
    for raw in t.split_whitespace() {
        let w = raw.trim_matches(|c: char| !c.is_alphanumeric());
        let cap = w.len() > 1 && w.chars().next().is_some_and(|c| c.is_uppercase()) && w.chars().all(|c| c.is_alphabetic() || c == '\'' || c == '-');
        if cap {
            cur.push(w.to_string());
        } else {
            flush(&mut cur, &mut out);
        }
        if raw.ends_with(|c: char| ".,:;!?)|".contains(c)) {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// What a question names: its codes, its multi-word names and its other capitalised words (not question words), lowercased.
fn ids_of(q: &str) -> Vec<String> {
    const COMMON: &[&str] = &["what", "where", "who", "whom", "whose", "when", "which", "how", "why", "is", "are", "was", "the", "a",
        "an", "question", "answer", "in", "on", "of", "and", "for", "to", "my", "our", "your", "please", "do", "does", "did", "can"];
    let mut v: Vec<String> = codes(q).into_iter().chain(phrases(q)).collect();
    for w in q.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '-')) {
        let lw = w.to_lowercase();
        if w.len() > 1 && w.chars().next().is_some_and(|c| c.is_uppercase()) && !COMMON.contains(&lw.as_str()) && !v.iter().any(|x| x.split(' ').any(|p| p == lw)) {
            v.push(lw);
        }
    }
    v.sort();
    v.dedup();
    v
}

/// How much of what the question names appears in `text` (0..1).
fn id_match(ids: &[String], text: &str) -> f32 {
    if ids.is_empty() {
        return 0.0;
    }
    let t = text.to_lowercase();
    ids.iter().filter(|i| t.contains(i.as_str())).count() as f32 / ids.len() as f32
}

/// Score added to a candidate holding everything the question names (cross-encoder logits span roughly -10..10).
const ID_BOOST: f32 = 3.0;

/// The exact record identifiers a question names (hyphenated codes such as `OPP-28456`, `or2-sql07`, `REQ-6481`), lowercased.
fn exact_ids(q: &str) -> Vec<String> {
    let mut v: Vec<String> = codes(q).into_iter().filter(|c| c.len() >= 5 && c.contains('-') && !c.contains(' ')).collect();
    v.sort();
    v
}

/// A candidate holding one of the question's exact identifiers is kept whatever the cross-encoder says: it under-scores table
/// rows and log lines for instruction-like requests ("give me the rows for OPP-28456 as CSV").
fn holds_id(ids: &[String], text: &str) -> bool {
    !ids.is_empty() && {
        let t = text.to_lowercase();
        ids.iter().any(|i| t.contains(i.as_str()))
    }
}

/// `later` restates `earlier`: the same item (its codes come back; when both name multi-word entities, they share one) and
/// most of its content words, with an update cue (or nearly all of them without one).
pub(crate) fn restates(earlier: &HashSet<String>, later: &HashSet<String>, earlier_text: &str, later_text: &str) -> bool {
    if earlier.len() < 2 {
        return false;
    }
    if !codes(earlier_text).is_subset(&codes(later_text)) {
        return false;
    }
    let (pe, pl) = (phrases(earlier_text), phrases(later_text));
    if !pe.is_empty() && !pl.is_empty() && pe.is_disjoint(&pl) {
        return false;
    }
    let c = earlier.intersection(later).count() as f32 / earlier.len() as f32;
    (c >= 0.5 && has_cue(later_text)) || c >= 0.8
}

impl Ledger {
    pub fn new(cfg: Cfg, embed: Option<Arc<StaticEmbed>>, ce: Option<Arc<CrossEncoder>>) -> Self {
        Ledger { cfg, embed, ce, sessions: Mutex::new(vec![]) }
    }

    pub fn retrievers(&self) -> &'static str {
        let ce = self.cfg.rerank && self.ce.is_some();
        match (&self.embed, ce) {
            (Some(_), true) => "bm25+static+cross-encoder",
            (Some(_), false) => "bm25+static",
            (None, true) => "bm25+cross-encoder",
            (None, false) => "bm25",
        }
    }

    pub fn stats(&self) -> Value {
        let g = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let (mut chunks, mut bytes) = (0usize, 0usize);
        for (_, s) in g.iter() {
            if let Ok(s) = s.try_lock() {
                chunks += s.chunks.len();
                bytes += s.bytes();
            }
        }
        serde_json::json!({"mode": self.cfg.mode, "sessions": g.len(), "chunks": chunks, "mib": bytes >> 20, "retrievers": self.retrievers()})
    }

    fn session(&self, key: &str) -> Arc<Mutex<Sess>> {
        let mut g = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let s = match g.iter().position(|(k, _)| k == key) {
            Some(p) => g.remove(p).1,
            None => Arc::new(Mutex::new(Sess { ix: MemIndex::new(self.embed.as_ref().map(|e| e.dim()).unwrap_or(0)), ..Default::default() })),
        };
        g.push((key.to_string(), s.clone()));
        while g.len() > MAX_SESS || (g.len() > 1 && g.iter().map(|(_, s)| s.try_lock().map(|s| s.bytes()).unwrap_or(0)).sum::<usize>() > MAX_BYTES) {
            g.remove(0);
        }
        s
    }

    /// Bring the session's index in line with `turns` (role, message index, text); returns the number of turns (re)indexed.
    fn sync(&self, s: &mut Sess, turns: &[(Role, u32, Cow<'_, str>)]) -> usize {
        let hashes: Vec<u64> = turns.iter().map(|(r, _, t)| hash(*r, t.as_ref())).collect();
        let mut i = 0;
        while i < s.turn_hash.len() && i < turns.len() && s.turn_hash[i] == hashes[i] && s.turn_msg[i] == turns[i].1 {
            i += 1;
        }
        if i < s.turn_hash.len() {
            // the conversation diverges at turn i: cut back
            let c = s.turn_first_chunk[i] as usize;
            let off = s.chunks.get(c).map(|x| x.off).unwrap_or(s.arena.len());
            s.chunks.truncate(c);
            s.arena.truncate(off);
            s.ix.truncate(c);
            s.next_sent = s.turn_first_sent[i];
            s.turn_hash.truncate(i);
            s.turn_msg.truncate(i);
            s.turn_first_chunk.truncate(i);
            s.turn_first_sent.truncate(i);
        }
        let mut pending: Vec<(u32, Role, u32, String)> = vec![]; // (turn msg, role, ord, text)
        for (k, (role, msg, t)) in turns.iter().enumerate().skip(i) {
            let t = t.as_ref();
            s.turn_hash.push(hashes[k]);
            s.turn_msg.push(*msg);
            s.turn_first_chunk.push((s.chunks.len() + pending.len()) as u32);
            s.turn_first_sent.push(s.next_sent);
            for (a, b, n) in chunk_turn(t, *role == Role::Doc) {
                pending.push((*msg, *role, s.next_sent, t[a..b].trim().to_string()));
                s.next_sent += n;
            }
        }
        if pending.is_empty() {
            return 0;
        }
        let texts: Vec<&str> = pending.iter().map(|p| p.3.as_str()).collect();
        let an = memindex::analyze_many(&texts, self.embed.as_deref());
        // chunks without content words ("Noted.") are not indexed; turn_first_chunk must then point at the next real chunk
        let mut kept_before: Vec<u32> = Vec::with_capacity(pending.len() + 1);
        let base = s.chunks.len() as u32;
        let mut kept = 0u32;
        for ((msg, role, ord, text), (terms, vec)) in pending.into_iter().zip(an) {
            kept_before.push(base + kept);
            if terms.is_empty() {
                continue;
            }
            let off = s.arena.len();
            s.arena.push_str(&text);
            s.ix.push(&terms, vec.as_deref());
            s.chunks.push(Chunk { turn: msg, role, ord, off, len: text.len() as u32 });
            kept += 1;
        }
        kept_before.push(base + kept);
        // remap the first-chunk index of the turns added in this call (they were counted over `pending`)
        for f in s.turn_first_chunk.iter_mut().skip(i) {
            let rel = (*f - base) as usize;
            *f = kept_before[rel.min(kept_before.len() - 1)];
        }
        turns.len() - i
    }

    /// Index the conversation (incrementally) and return the excerpts that answer `question`. `turns` = [`turns_of`], plus
    /// the body of a long last user message as a [`Role::Doc`] turn (then retrieval takes `k_doc` excerpts and `hops` hops).
    pub fn recall(&self, key: &str, turns: &[(Role, u32, &str)], messages: u32, question: &str, k: usize) -> Recall {
        self.recall_with(key, turns, messages, question, k, self.cfg.evidence)
    }

    /// [`Ledger::recall`] with the evidence ledger on or off for this request.
    pub fn recall_with(&self, key: &str, turns: &[(Role, u32, &str)], messages: u32, question: &str, k: usize, evidence: bool) -> Recall {
        let borrowed: Vec<(Role, u32, Cow<'_, str>)> = turns.iter().map(|&(r, i, t)| (r, i, Cow::Borrowed(t))).collect();
        self.recall_with_borrowed(key, &borrowed, messages, question, k, evidence)
    }

    /// [`Ledger::recall_with`] taking borrowed `Cow` turns from [`conversation_borrowed`] to avoid cloning prefix strings.
    pub fn recall_with_borrowed(&self, key: &str, turns: &[(Role, u32, Cow<'_, str>)], messages: u32, question: &str, k: usize, evidence: bool) -> Recall {
        self.recall_scoped(key, turns, messages, question, k, evidence, None)
    }

    /// Tool archives contain observations, never user assertions or superseding corrections.
    pub fn recall_scoped(
        &self,
        key: &str,
        turns: &[(Role, u32, Cow<'_, str>)],
        messages: u32,
        question: &str,
        k: usize,
        evidence: bool,
        focus: Option<&[String]>,
    ) -> Recall {
        let evidence = evidence && focus.is_none();
        let sess = self.session(key);
        // a session whose indexing panicked part-way is rebuilt from scratch, not used half-indexed
        let mut s = sess.lock().unwrap_or_else(|p| {
            let mut g = p.into_inner();
            *g = Sess { ix: MemIndex::new(self.embed.as_ref().map(|e| e.dim()).unwrap_or(0)), ..Default::default() };
            g
        });
        let t0 = Instant::now();
        let new_turns = self.sync(&mut s, turns);
        // the records: the user's own turns and a pasted document (what the assistant said is not a record)
        if evidence {
            let ut: Vec<(u32, &str)> = turns.iter().filter(|t| t.0 != Role::Assistant).map(|t| (t.1, t.2.as_ref())).collect();
            s.ev.sync(&ut);
        }
        let ingest_ms = t0.elapsed().as_millis() as u64;
        let t1 = Instant::now();
        let mut out = Recall { chunks: s.chunks.len(), turns: turns.len(), new_turns, ingest_ms, sentences: s.next_sent, messages, ..Default::default() };
        if s.chunks.is_empty() || question.trim().is_empty() {
            out.recall_ms = t1.elapsed().as_millis() as u64;
            return out;
        }
        let doc = turns.last().is_some_and(|t| t.0 == Role::Doc);
        out.hits = self.search(
            &s,
            question,
            if doc { self.cfg.k_doc } else { k },
            if doc { self.cfg.hops } else { 1 },
            doc,
            focus,
        );
        if evidence {
            out.facts = s.ev.answer(question, messages);
        }
        out.recall_ms = t1.elapsed().as_millis() as u64;
        out
    }

    fn search(
        &self,
        s: &Sess,
        question: &str,
        k: usize,
        hops: usize,
        doc: bool,
        focus: Option<&[String]>,
    ) -> Vec<Excerpt> {
        let mut a = memindex::analyzer();
        // Reserve one lane for the assignment. Raw scores from unrelated queries are not comparable.
        let subs = if let Some(parts) = focus {
            std::iter::once(question.to_owned())
                .chain(
                    parts
                        .iter()
                        .filter(|p| !p.trim().is_empty())
                        .take(3)
                        .cloned(),
                )
                .collect()
        } else {
            entity_queries(sub_questions(question))
        };
        let mut lanes = Vec::new();
        // Numeric rows are easy for a prose reranker to miss. Keep a lexical price-table
        // candidate for cost work, using the active search terms, never a task-specific key.
        let pricing = question.split(|c: char| !c.is_alphabetic()).any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "price" | "pricing" | "cost" | "subtotal" | "budget" | "prices" | "costs"
            )
        });
        if k >= 3 && pricing && focus.is_some() && subs.len() > 1 && !doc {
            let terms = memindex::terms(&mut a, &subs[1]);
            let rows = s.ix.bm25(&terms, CAND, |d| {
                let t = s.text(&s.chunks[d as usize]);
                t.lines()
                    .filter(|line| {
                        line.contains(['$', '€', '£']) && line.chars().any(|c| c.is_ascii_digit())
                    })
                    .take(2)
                    .count()
                    == 2
            });
            if let Some(&(score, d)) = rows.first() {
                lanes.push(vec![(score, unit(d, 0))]);
            }
        }
        let per = (k / subs.len()).max(2);
        let max_ord = s.next_sent.max(1) as f32;
        // in a document the cross-encoder judges single sentences: a planted fact inside a window of unrelated text scores
        // far below the window's other sentences' noise, and the sentence alone is the clearest excerpt
        let floor = if doc { f32::MIN } else { self.cfg.min_score };
        let ce = if self.cfg.rerank { self.ce.as_deref() } else { None };
        let mut best: HashMap<u64, f32> = HashMap::new();
        let mut doc_spans: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
        for sq in &subs {
            let qt = memindex::terms(&mut a, sq);
            let lex = s.ix.bm25(&qt, CAND, |_| true);
            let lex_ids: Vec<u32> = lex.iter().map(|x| x.1).collect();
            let mut bm: HashMap<u32, f32> = lex.into_iter().map(|(sc, d)| (d, sc)).collect();
            // what the question names (PO-90210, Q2 2028, Brightline Energy): the chunks holding those exact words are candidates too
            let ids = ids_of(sq);
            let mut id_chunk_ids: Vec<u32> = vec![];
            if !ids.is_empty() {
                let it = memindex::terms(&mut a, &ids.join(" "));
                for (sc, d) in s.ix.bm25(&it, CAND, |_| true) {
                    id_chunk_ids.push(d);
                    bm.entry(d).or_insert(sc);
                }
            }
            let mut dense_chunk_ids: Vec<u32> = vec![];
            let mut dense_sc: HashMap<u32, f32> = HashMap::new();
            if let Some(e) = &self.embed {
                if let Ok(qv) = e.embed(sq) {
                    for (sc, d) in s.ix.dense(&qv, CAND, |_| true) {
                        dense_chunk_ids.push(d);
                        dense_sc.entry(d).or_insert(sc);
                    }
                }
            }
            let qids = exact_ids(sq);
            let cap = if ce.is_some() { self.cfg.cand_rerank } else { 0 };
            let cand = rrf_cap(&[&lex_ids, &id_chunk_ids, &dense_chunk_ids], s, &qids, cap);
            if cand.is_empty() {
                continue;
            }
            s.ensure_spans(&cand, doc, &mut doc_spans);
            // a document sentence needs two content words ("Mary journeyed to the bathroom." has three; "So it's" none)
            let units: Vec<u64> = s
                .units(&cand, doc, &doc_spans)
                .into_iter()
                .filter(|&u| unit_sent(u) == 0 || memindex::terms(&mut a, s.unit_text(u, &doc_spans)).len() >= 2)
                .collect();
            let scored: Vec<(f32, u64)> = match ce {
                Some(ce) => {
                    let texts: Vec<&str> = units.iter().map(|&u| s.unit_text(u, &doc_spans)).collect();
                    match ce.score(sq, &texts) {
                        Ok(sc) => {
                            let floor = if doc { sc.iter().copied().fold(f32::MIN, f32::max) - DOC_GAP } else { floor };
                            units.iter().zip(sc).filter(|(u, x)| *x >= floor || holds_id(&qids, s.unit_text(**u, &doc_spans))).map(|(&u, x)| (x, u)).collect()
                        }
                        Err(_) => units.iter().filter_map(|&u| bm.get(&unit_chunk(u)).map(|x| (*x, u))).collect(),
                    }
                }
                // BM25 / static dense only (cross-encoder disabled or absent): keep real lexical overlap or strong static similarity
                None => units
                    .iter()
                    .filter_map(|&u| {
                        let d = unit_chunk(u);
                        let ut = s.unit_text(u, &doc_spans);
                        score_no_rerank_unit(unit_sent(u), ut, bm.get(&d).copied(), dense_sc.get(&d).copied(), &qt, &qids, &mut a).map(|sc| (sc, u))
                    })
                    .collect(),
            };
            let mut ranked: Vec<(f32, u64)> =
                scored.into_iter().map(|(x, u)| (x + 0.5 * s.unit_ord(u) as f32 / max_ord + ID_BOOST * id_match(&ids, s.unit_text(u, &doc_spans)), u)).collect();
            ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
            if std::env::var_os("TB_LEDGER_DEBUG").is_some() {
                eprintln!("ledger debug: {sq:?}: {} chunks, {} units, {} kept", cand.len(), units.len(), ranked.len());
                let find = std::env::var("TB_FIND").unwrap_or_default();
                for (i, (x, u)) in ranked.iter().enumerate().filter(|(i, (_, u))| *i < 8 || (!find.is_empty() && s.unit_text(*u, &doc_spans).contains(&find))) {
                    let t = s.unit_text(*u, &doc_spans).replace('\n', " ");
                    eprintln!("  #{i:<3} score {x:7.2} | {}", t.chars().take(150).collect::<String>());
                }
            }
            if focus.is_some() {
                lanes.push(take_unique_units_by_text(ranked, k, |u| {
                    s.unit_text(u, &doc_spans).trim().to_owned()
                }));
                continue;
            }
            for (x, u) in ranked.into_iter().take(per) {
                let e = best.entry(u).or_insert(f32::MIN);
                *e = e.max(x);
            }
        }
        if focus.is_some() {
            // Round robin by rank. Repeated readings of identical rows cannot consume extra slots.
            let mut seen = HashSet::new();
            for rank in 0..k {
                for lane in &lanes {
                    if let Some(&(_, u)) = lane.get(rank) {
                        let unit_text = s.unit_text(u, &doc_spans).trim().to_owned();
                        if seen.insert(unit_text) {
                            best.insert(u, 1.0 / seen.len() as f32);
                        }
                    }
                }
            }
        }
        let mut sel: Vec<(f32, u64)> = best.into_iter().map(|(u, x)| (x, u)).collect();
        sel.sort_by(|x, y| y.0.total_cmp(&x.0));
        sel.truncate(k.max(1));
        // further hops (documents): the entities of the best hits ("Daniel" in "Daniel picked up the football") lead to the facts
        // about them ("Daniel went to the kitchen"); a candidate is scored together with the hit that led to it
        for _ in 1..hops.clamp(1, 3) {
            let found = self.hop(s, &subs, &sel, k, max_ord, doc, &mut a, &mut doc_spans);
            if found.is_empty() {
                break;
            }
            for (x, u) in found {
                if !sel.iter().any(|y| y.1 == u) {
                    sel.push((x, u));
                }
            }
        }
        // updates: for each selected user statement, a later restatement of it (BM25 over its words, later chunks only)
        let mut extra: Vec<(f32, u64)> = vec![];
        if focus.is_none() && self.cfg.supersede != Supersede::Off {
            for &(x, u) in &sel {
                let c = &s.chunks[unit_chunk(u) as usize];
                if c.role != Role::User {
                    continue;
                }
                let et = content_set(&mut a, s.text(c));
                let q: Vec<String> = et.iter().cloned().collect();
                for (_, l) in s.ix.bm25(&q, 8, |o| s.chunks[o as usize].ord > c.ord && s.chunks[o as usize].role == Role::User) {
                    let lt = s.text(&s.chunks[l as usize]);
                    let lu = unit(l, 0);
                    if restates(&et, &content_set(&mut a, lt), s.text(c), lt) && !sel.iter().any(|y| y.1 == lu) && !extra.iter().any(|y| y.1 == lu) {
                        extra.push((x, lu));
                    }
                }
            }
        }
        sel.extend(extra);
        let mut hits: Vec<Excerpt> = sel
            .iter()
            .map(|&(x, u)| {
                let c = &s.chunks[unit_chunk(u) as usize];
                Excerpt { turn: c.turn, role: c.role, ord: s.unit_ord(u), text: s.unit_text(u, &doc_spans).trim().to_string(), score: x, replaced_by: None, replaces: None }
            })
            .collect();
        hits.sort_by_key(|h| h.ord);
        // mark restatements among the selection (older -> newer)
        if focus.is_none() && self.cfg.supersede != Supersede::Off {
            let sets: Vec<HashSet<String>> = hits.iter().map(|h| content_set(&mut a, &h.text)).collect();
            for j in 0..hits.len() {
                for i in 0..j {
                    if hits[i].role == Role::User && hits[j].role == Role::User && hits[i].replaced_by.is_none() && restates(&sets[i], &sets[j], &hits[i].text, &hits[j].text) {
                        hits[i].replaced_by = Some(hits[j].turn);
                        hits[j].replaces = Some(hits[i].turn);
                    }
                }
            }
            if self.cfg.supersede == Supersede::Drop {
                hits.retain(|h| h.replaced_by.is_none());
            }
        }
        // budget: drop the lowest-scoring excerpts until they fit
        let budget = self.cfg.max_chars.max(k * 350);
        while hits.iter().map(|h| h.text.len()).sum::<usize>() > budget && hits.len() > 1 {
            let (w, _) = hits.iter().enumerate().min_by(|x, y| x.1.score.total_cmp(&y.1.score)).unwrap();
            hits.remove(w);
        }
        hits
    }
}

/// The ledger acts on requests with at least this many characters of text (~2K tokens): even at 8K tokens Moon-beam 2 alone
/// confuses similar documents (Staircase 8K: 20-45% alone, 100% with excerpts).
pub const MIN_CHARS: usize = 8_192;

/// In a document, sentences scoring more than this below the best one for a question are not excerpts (a planted fact scores
/// ~5 above the book text around it).
const DOC_GAP: f32 = 4.0;

/// A retrieval unit: a whole chunk (`sent` 0) or sentence `sent` (1-based) of a document chunk.
fn unit(d: u32, sent: u32) -> u64 {
    ((d as u64) << 16) | sent as u64
}

fn unit_chunk(u: u64) -> u32 {
    (u >> 16) as u32
}

fn unit_sent(u: u64) -> u32 {
    (u & 0xffff) as u32
}

/// Fuse ranked chunk lists with Reciprocal Rank Fusion (`1 / (60 + rank)`) and keep at most `cap` chunks
/// (0 = uncapped), while preserving any candidate that carries one of `exact` hyphenated identifiers.
fn rrf_cap(lists: &[&[u32]], s: &Sess, exact: &[String], cap: usize) -> Vec<u32> {
    let mut scores: HashMap<u32, (f32, usize)> = HashMap::new();
    let mut ord = 0usize;
    for list in lists {
        for (rank, &d) in list.iter().enumerate() {
            let w = 1.0 / (60.0 + rank as f32);
            let e = scores.entry(d).or_insert_with(|| {
                let i = ord;
                ord += 1;
                (0.0, i)
            });
            e.0 += w;
        }
    }
    let mut ranked: Vec<(u32, f32, usize, bool)> = scores
        .into_iter()
        .map(|(d, (sc, first))| {
            let pin = !exact.is_empty() && holds_id(exact, s.text(&s.chunks[d as usize]));
            (d, sc, first, pin)
        })
        .collect();
    ranked.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| b.1.total_cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
    if cap > 0 {
        let pinned = ranked.iter().filter(|x| x.3).count();
        ranked.truncate(cap.max(pinned));
    }
    ranked.into_iter().map(|x| x.0).collect()
}

impl Sess {
    /// Populate `prose_sentences` spans once per `Role::Doc` candidate chunk for `search`/`hop`.
    fn ensure_spans(&self, chunks: &[u32], doc: bool, spans: &mut HashMap<u32, Vec<(usize, usize)>>) {
        if !doc {
            return;
        }
        for &d in chunks {
            let c = &self.chunks[d as usize];
            if c.role == Role::Doc {
                spans.entry(d).or_insert_with(|| prose_sentences(self.text(c)));
            }
        }
    }

    /// The units of these chunks: document chunks split into their sentences when `doc`, every other chunk whole.
    fn units(&self, chunks: &[u32], doc: bool, spans: &HashMap<u32, Vec<(usize, usize)>>) -> Vec<u64> {
        let mut out = vec![];
        for &d in chunks {
            let c = &self.chunks[d as usize];
            if doc && c.role == Role::Doc {
                let n = spans.get(&d).map(|v| v.len()).unwrap_or_else(|| prose_sentences(self.text(c)).len()).min(0xfffe) as u32;
                out.extend((1..=n).map(|j| unit(d, j)));
            } else {
                out.push(unit(d, 0));
            }
        }
        out
    }

    fn unit_text<'a>(&'a self, u: u64, spans: &HashMap<u32, Vec<(usize, usize)>>) -> &'a str {
        let d = unit_chunk(u);
        let t = self.text(&self.chunks[d as usize]);
        match unit_sent(u) {
            0 => t,
            j => match spans.get(&d) {
                Some(v) => v.get(j as usize - 1).map(|&(a, b)| &t[a..b]).unwrap_or(t),
                None => prose_sentences(t).get(j as usize - 1).map(|&(a, b)| &t[a..b]).unwrap_or(t),
            },
        }
    }

    /// Sentence ordinal of a unit (its chunk's first sentence + its place in the chunk).
    fn unit_ord(&self, u: u64) -> u32 {
        self.chunks[unit_chunk(u) as usize].ord + unit_sent(u).saturating_sub(1)
    }
}

/// Capitalised words of a text that are not at the start of a sentence-ish position and not common words: entity names.
fn entities(t: &str, skip: &HashSet<String>) -> Vec<String> {
    const COMMON: &[&str] = &["The", "A", "An", "I", "It", "He", "She", "They", "We", "You", "In", "On", "At", "And", "But", "Then", "This", "That", "There", "Quick", "Update", "Please", "What", "Where", "Who", "When", "Which", "How", "Why", "Is", "Was", "My", "Our", "Your", "His", "Her", "Their"];
    let mut out: Vec<String> = vec![];
    for w in t.split(|c: char| !c.is_alphanumeric() && c != '-') {
        let mut ch = w.chars();
        let Some(f) = ch.next() else { continue };
        if !f.is_uppercase() || w.len() < 2 || COMMON.contains(&w) || skip.contains(&w.to_lowercase()) || out.iter().any(|x| x == w) {
            continue;
        }
        out.push(w.to_string());
    }
    out
}

impl Ledger {
    /// One retrieval hop from the current selection: bridge entities of its two best hits, candidates by BM25 over question +
    /// entity words (and the static embedding of the same), scored by the cross-encoder on "bridge hit + candidate". In a
    /// document the candidates are single sentences.
    #[allow(clippy::too_many_arguments)]
    fn hop(&self, s: &Sess, subs: &[String], sel: &[(f32, u64)], k: usize, max_ord: f32, doc: bool, a: &mut memindex::TextAnalyzer, doc_spans: &mut HashMap<u32, Vec<(usize, usize)>>) -> Vec<(f32, u64)> {
        let qwords: HashSet<String> = subs.iter().flat_map(|q| q.split(|c: char| !c.is_alphanumeric()).map(|w| w.to_lowercase())).collect();
        let floor = if doc { f32::MIN } else { self.cfg.min_score };
        let ce = if self.cfg.rerank { self.ce.as_deref() } else { None };
        let mut best: Vec<(f32, u64)> = vec![];
        for &(_, b) in sel.iter().take(2) {
            let bt = s.unit_text(b, doc_spans).trim();
            let ents = entities(bt, &qwords);
            if ents.is_empty() {
                continue;
            }
            for sq in subs {
                let q2 = format!("{sq} {}", ents.join(" "));
                let qt = memindex::terms(a, &q2);
                let lex_ids: Vec<u32> = s.ix.bm25(&qt, CAND, |_| true).into_iter().map(|x| x.1).collect();
                let mut dense_ids: Vec<u32> = vec![];
                if let Some(e) = &self.embed {
                    if let Ok(qv) = e.embed(&q2) {
                        dense_ids = s.ix.dense(&qv, CAND, |_| true).into_iter().map(|x| x.1).collect();
                    }
                }
                // Filter to eligible hop units BEFORE capping candidate chunks so bridge chunks already in `sel`
                // cannot consume `cand_rerank` budget ahead of the linked target facts.
                let ents_l: Vec<String> = ents.iter().map(|e| e.to_lowercase()).collect();
                let has_ent = |t: &str| {
                    let t = t.to_lowercase();
                    ents_l.iter().any(|e| t.split(|c: char| !c.is_alphanumeric() && c != '-').any(|w| w == e))
                };
                let qids = exact_ids(sq);
                let cap = if ce.is_some() { self.cfg.cand_rerank } else { 0 };
                let units = hop_candidates(s, sel, &has_ent, doc, doc_spans, lex_ids, dense_ids, &qids, cap, a);
                if units.is_empty() {
                    continue;
                }
                let scored: Vec<(f32, u64)> = match ce {
                    Some(ce) => {
                        let pairs: Vec<String> = units.iter().map(|&u| format!("{bt} {}", s.unit_text(u, doc_spans).trim())).collect();
                        let refs: Vec<&str> = pairs.iter().map(|p| p.as_str()).collect();
                        match ce.score(sq, &refs) {
                            Ok(sc) => {
                                let floor = if doc { sc.iter().copied().fold(f32::MIN, f32::max) - DOC_GAP } else { floor };
                                units.iter().zip(sc).filter(|(u, x)| *x >= floor || holds_id(&qids, s.unit_text(**u, doc_spans))).map(|(&u, x)| (x, u)).collect()
                            }
                            Err(_) => vec![],
                        }
                    }
                    None => units.iter().map(|&u| (1.0, u)).collect(),
                };
                for (x, u) in scored {
                    let x = x + 0.5 * s.unit_ord(u) as f32 / max_ord;
                    match best.iter_mut().find(|y| y.1 == u) {
                        Some(y) => y.0 = y.0.max(x),
                        None => best.push((x, u)),
                    }
                }
            }
        }
        best.sort_by(|x, y| y.0.total_cmp(&x.0));
        best.truncate((k / 2).max(2));
        best
    }
}

/// Filter candidate chunks to eligible hop units (not already in `sel`, carrying a bridge entity, and >= 2 content
/// words in doc mode) BEFORE applying [`rrf_cap`], so rejected chunks never exhaust `cand_rerank`.
#[allow(clippy::too_many_arguments)]
fn hop_candidates(
    s: &Sess,
    sel: &[(f32, u64)],
    has_ent: &impl Fn(&str) -> bool,
    doc: bool,
    doc_spans: &mut HashMap<u32, Vec<(usize, usize)>>,
    lex_ids: Vec<u32>,
    dense_ids: Vec<u32>,
    qids: &[String],
    cap: usize,
    a: &mut memindex::TextAnalyzer,
) -> Vec<u64> {
    let mut raw = lex_ids.clone();
    raw.extend_from_slice(&dense_ids);
    raw.sort_unstable();
    raw.dedup();
    if raw.is_empty() {
        return vec![];
    }
    s.ensure_spans(&raw, doc, doc_spans);
    let mut cand_units: HashMap<u32, Vec<u64>> = HashMap::new();
    for &d in &raw {
        let kept: Vec<u64> = s
            .units(&[d], doc, doc_spans)
            .into_iter()
            .filter(|&u| !sel.iter().any(|y| y.1 == u) && has_ent(s.unit_text(u, doc_spans)) && (unit_sent(u) == 0 || memindex::terms(a, s.unit_text(u, doc_spans)).len() >= 2))
            .collect();
        if !kept.is_empty() {
            cand_units.insert(d, kept);
        }
    }
    let lex_ok: Vec<u32> = lex_ids.into_iter().filter(|d| cand_units.contains_key(d)).collect();
    let dense_ok: Vec<u32> = dense_ids.into_iter().filter(|d| cand_units.contains_key(d)).collect();
    let cand = rrf_cap(&[&lex_ok, &dense_ok], s, qids, cap);
    cand.into_iter().filter_map(|d| cand_units.remove(&d)).flatten().collect()
}

/// Fallback scoring when cross-encoder reranking is off or unavailable: use passing BM25 first, and always try
/// strong dense similarity even if BM25 was weak or absent.
fn score_no_rerank_unit(
    sent_idx: u32,
    ut: &str,
    bm: Option<f32>,
    dense: Option<f32>,
    qt: &[String],
    qids: &[String],
    a: &mut memindex::TextAnalyzer,
) -> Option<f32> {
    if sent_idx > 0 {
        let ok = memindex::terms(a, ut).iter().any(|t| qt.contains(t)) || holds_id(qids, ut);
        if !ok {
            return None;
        }
        return bm.or_else(|| dense.filter(|&sim| sim >= 0.35).map(|sim| sim * 5.0));
    }
    if let Some(x) = bm.filter(|&x| x > 0.5) {
        return Some(x);
    }
    dense.filter(|&sim| sim >= 0.35).map(|sim| sim * 5.0)
}

/// Excerpts as reference passages (oldest first), labelled with where they come from.
pub fn as_passages(r: &Recall) -> Vec<String> {
    let n = r.messages;
    r.facts
        .iter()
        .cloned()
        .chain(r.hits.iter().map(|h| excerpt_passage(h, r, n)))
        .collect()
}

fn excerpt_passage(h: &Excerpt, r: &Recall, n: u32) -> String {
    let t = h.text.replace('\n', " ");
    match (h.role, h.replaced_by, h.replaces) {
        (Role::Doc, _, _) => format!("From the text above (sentence {} of {}): {t}", h.ord + 1, r.sentences),
        (Role::Assistant, _, _) => format!("Your assistant answered earlier in this conversation (turn {} of {n}): {t}", h.turn + 1),
        (Role::User, Some(by), _) => format!("You said earlier in this conversation (turn {} of {n}; updated at turn {}): {t}", h.turn + 1, by + 1),
        (Role::User, None, Some(old)) => format!("You said later in this conversation (turn {} of {n}; latest, updates turn {}): {t}", h.turn + 1, old + 1),
        (Role::User, None, None) => format!("You said earlier in this conversation (turn {} of {n}): {t}", h.turn + 1),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_exact_identifier_keeps_its_rows() {
        let ids = exact_ids("Give me the current rows for OPP-28456, OPP-49353 and or2-sql07 as CSV for Q3 2026.");
        assert_eq!(ids, vec!["opp-28456", "opp-49353", "or2-sql07"], "hyphenated codes only, no quarter");
        assert!(holds_id(&ids, "| OPP-49353 | Juniper Media | Proposal | 246500 |"));
        assert!(!holds_id(&ids, "| OPP-11111 | Juniper Media | Proposal | 246500 |"));
        assert!(exact_ids("What is the Q3 2026 budget for Marketing?").is_empty());
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn focused_lanes_deduplicate_unit_text_before_top_k() {
        let first_sentence = unit(7, 1);
        let second_sentence = unit(7, 2);
        let selected = take_unique_units_by_text(
            vec![(3.0, first_sentence), (2.0, first_sentence), (1.0, second_sentence)],
            2,
            |u| match unit_sent(u) {
                1 => "[source: file:0:hash]\nvalve,2,USD 9".to_owned(),
                2 => "[source: file:1:hash]\nvalve,2,USD 9".to_owned(),
                _ => String::new(),
            },
        );
        assert_eq!(selected, vec![(3.0, first_sentence), (1.0, second_sentence)]);
    }

    #[test]
    fn focused_recall_preserves_identical_rows_at_distinct_archive_positions() {
        let l = Ledger::new(Cfg::default(), None, None);
        let mut turns = (0..100)
            .map(|i| {
                (
                    Role::User,
                    i as u32,
                    Cow::Owned(format!("balcony tomato gardening note number {i}")),
                )
            })
            .collect::<Vec<_>>();
        turns.extend([
            "[source: abc:00000000:rowhash]\nbudget memo valve,2,USD 9",
            "[source: abc:00000001:rowhash]\nbudget memo valve,2,USD 9",
            "[source: abc:00000002:rowhash]\nbudget memo valve,2,USD 9",
        ]
        .iter()
        .enumerate()
        .map(|(i, text)| (Role::User, (100 + i) as u32, Cow::Borrowed(*text))));
        let r = l.recall_scoped(
            "duplicate-row-archive",
            &turns,
            103,
            "budget memo",
            3,
            false,
            Some(&["budget memo".into()]),
        );
        let rows = r.hits.iter().filter(|h| h.text.contains("valve,2,USD 9")).count();
        assert_eq!(rows, 3, "each source position is a distinct occurrence");
    }

    #[test]
    fn tool_focus_reserves_slots_without_user_facts() {
        let l = Ledger::new(Cfg::default(), None, None);
        let turns = [
            "budget memo schedule",
            "budget memo forecast",
            "valve diameter 15 mm",
        ]
        .iter()
        .enumerate()
        .map(|(i, t)| (Role::User, i as u32, Cow::Borrowed(*t)))
        .collect::<Vec<_>>();
        let r = l.recall_scoped(
            "tools",
            &turns,
            4,
            "budget memo",
            2,
            true,
            Some(&["valve diameter".into()]),
        );
        assert!(r.facts.is_empty());
        assert_eq!(r.hits.len(), 2);
        assert!(r.hits.iter().any(|h| h.turn == 2));
        assert!(r.hits.iter().any(|h| h.turn != 2));
    }

    /// Offline ablation. Input and output may contain private tool results.
    #[test]
    #[ignore]
    fn replay_tool_archive() {
        use std::io::BufRead;
        let aux = std::path::PathBuf::from(std::env::var("TB_AUX").unwrap());
        let rev = |d: &str| {
            std::fs::read_dir(aux.join(d))
                .unwrap()
                .flatten()
                .next()
                .unwrap()
                .path()
        };
        let e = StaticEmbed::open(
            &rev("sentence-transformers--static-retrieval-mrl-en-v1").join("0_StaticEmbedding"),
            256,
        )
        .unwrap();
        let x =
            CrossEncoder::open_with(&rev("cross-encoder--ms-marco-MiniLM-L6-v2"), true, 8).unwrap();
        let hybrid = Ledger::new(Cfg::default(), Some(Arc::new(e)), Some(Arc::new(x)));
        let sparse = Ledger::new(Cfg::default(), None, None);
        let input = std::fs::File::open(std::env::var("TB_REPLAY").unwrap()).unwrap();
        for line in std::io::BufReader::new(input).lines() {
            let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let q = v["question"].as_str().unwrap();
            let focus: Vec<String> = serde_json::from_value(v["focus"].clone()).unwrap();
            for (name, engine, archive, parts) in [
                ("sparse", &sparse, "old", None),
                ("hybrid", &hybrid, "old", None),
                ("clean", &hybrid, "new", Some(&[][..])),
                ("focused", &hybrid, "new", Some(focus.as_slice())),
            ] {
                let turns = v[archive]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (Role::User, i as u32, Cow::Borrowed(t.as_str().unwrap())))
                    .collect::<Vec<_>>();
                let r = engine.recall_scoped(
                    archive,
                    &turns,
                    turns.len() as u32 + 1,
                    q,
                    6,
                    parts.is_none(),
                    parts,
                );
                println!(
                    "RESULT {}",
                    json!({"id":v["id"], "mode":name, "ms":r.recall_ms,
                    "hits":r.hits.iter().map(|h| &h.text).collect::<Vec<_>>(), "facts":r.facts})
                );
            }
        }
    }

    #[test]
    fn pricing_focus_keeps_numeric_rows() {
        let l = Ledger::new(Cfg::default(), None, None);
        let rows = [
            "pump installation manual",
            "pump motor plans",
            "pump inspection",
            "pump  $12\nvalve  $24",
            "cost report",
        ];
        let turns = rows
            .iter()
            .enumerate()
            .map(|(i, t)| (Role::User, i as u32, Cow::Borrowed(*t)))
            .collect::<Vec<_>>();
        let r = l.recall_scoped(
            "price",
            &turns,
            6,
            "cost report",
            3,
            true,
            Some(&["pump".into()]),
        );
        assert!(r.hits.iter().any(|h| h.turn == 3));
        assert!(r.hits.iter().any(|h| h.turn == 4));
    }

    fn conv(n_filler: usize, facts: &[(usize, &str)]) -> Vec<Value> {
        let mut m = vec![json!({"role": "system", "content": "detailed thinking off"})];
        for i in 0..n_filler {
            for (at, f) in facts {
                if *at == i {
                    m.push(json!({"role": "user", "content": f}));
                    m.push(json!({"role": "assistant", "content": "Noted."}));
                }
            }
            m.push(json!({"role": "user", "content": format!("Can you give me tip number {i} for growing tomatoes on a balcony?")}));
            m.push(json!({"role": "assistant", "content": format!("Tip {i}: water deeply in the morning and keep the pots in full sun.")}));
        }
        m
    }

    fn ask(l: &Ledger, key: &str, msgs: &[Value], q: &str) -> Recall {
        let t = turns_of(msgs, msgs.len());
        let tr: Vec<(Role, u32, &str)> = t.iter().map(|(r, i, s)| (*r, *i, s.as_str())).collect();
        l.recall(key, &tr, msgs.len() as u32, q, 6)
    }

    #[test]
    fn chunks_cover_long_turns_in_sentence_windows() {
        let t = "One short sentence. ".repeat(100);
        let ch = chunk_turn(&t, false);
        assert!(ch.len() > 3);
        assert!(ch.iter().all(|&(a, b, _)| b - a <= CHUNK + 30));
        assert_eq!(ch.first().unwrap().0, 0);
        assert!(ch.windows(2).all(|w| w[0].1 == w[1].0), "contiguous");
        assert_eq!(chunk_turn("Quick note for later: the Wi-Fi password is fjord-2163.", false).len(), 1);
    }

    #[test]
    fn finds_planted_facts_and_marks_updates() {
        let l = Ledger::new(Cfg { mode: Mode::Auto, ..Cfg::default() }, None, None);
        let m = conv(300, &[
            (20, "Quick note for later: We booked the Marigold conference room for the quarterly review."),
            (120, "Quick note for later: The guest Wi-Fi password at the branch office is heron-4417."),
            (250, "Update: We booked the Quartz conference room for the quarterly review. Please use this instead of what I told you before."),
        ]);
        let r = ask(&l, "u|s", &m, "Which conference room is booked for the quarterly review? Answer briefly using the details I gave you earlier in this conversation.");
        let texts: Vec<&str> = r.hits.iter().map(|h| h.text.as_str()).collect();
        assert!(texts.iter().any(|t| t.contains("Quartz")), "{texts:?}");
        let old = r.hits.iter().find(|h| h.text.contains("Marigold")).expect("the earlier statement is shown");
        let new = r.hits.iter().find(|h| h.text.contains("Quartz")).unwrap();
        assert_eq!(old.replaced_by, Some(new.turn));
        assert!(as_passages(&r).iter().any(|p| p.contains("latest, updates turn")));
        // two questions in one: both facts
        let r2 = ask(&l, "u|s", &m, "What is the guest Wi-Fi password at the branch office? Which conference room is booked for the quarterly review?");
        let all: String = r2.hits.iter().map(|h| h.text.clone()).collect();
        assert!(all.contains("heron-4417") && all.contains("Quartz"), "{all}");
        assert_eq!(r2.new_turns, 0, "the same conversation is indexed once");
    }

    #[test]
    fn indexes_incrementally_and_rebuilds_on_divergence() {
        let l = Ledger::new(Cfg::default(), None, None);
        let m = conv(50, &[]);
        let r = ask(&l, "k", &m, "tomatoes?");
        assert_eq!(r.new_turns, 100);
        let mut m2 = m.clone();
        m2.push(json!({"role": "user", "content": "Quick note for later: my parking level is 7."}));
        m2.push(json!({"role": "assistant", "content": "Noted."}));
        let r2 = ask(&l, "k", &m2, "Which level did I park on?");
        assert_eq!(r2.new_turns, 2, "only the new turns are indexed");
        assert!(r2.hits.iter().any(|h| h.text.contains("parking level is 7")));
        // a different conversation under the same key: rebuilt from the first differing turn, never leaks the old one
        let mut m3 = m.clone();
        m3[3] = json!({"role": "user", "content": "Something else entirely about bicycles and gears."});
        let r3 = ask(&l, "k", &m3, "Which level did I park on?");
        let req_text: String = m3.iter().map(|x| history::text_of(x)).collect::<Vec<_>>().join("\n");
        assert!(r3.hits.iter().all(|h| req_text.contains(&h.text)), "every excerpt comes from the current request");
        assert!(!r3.hits.iter().any(|h| h.text.contains("parking")));
    }

    #[test]
    fn the_question_is_never_returned() {
        let l = Ledger::new(Cfg::default(), None, None);
        let mut m = conv(20, &[]);
        m.push(json!({"role": "user", "content": "What is the secret xylophone code?"}));
        let t = turns_of(&m, m.len() - 1);
        let tr: Vec<(Role, u32, &str)> = t.iter().map(|(r, i, s)| (*r, *i, s.as_str())).collect();
        let r = l.recall("q", &tr, m.len() as u32, "What is the secret xylophone code?", 6);
        assert!(r.hits.iter().all(|h| !h.text.contains("xylophone")));
    }

    #[test]
    fn hops_from_an_entity_to_its_facts_in_a_document() {
        let l = Ledger::new(Cfg { mode: Mode::Auto, hops: 2, k_doc: 6, ..Cfg::default() }, None, None);
        let noise = "The old ship creaked as the wind rose over the harbour and the gulls wheeled overhead. ";
        let mut body = String::new();
        for i in 0..400 {
            body.push_str(noise);
            match i {
                50 => body.push_str("Daniel picked up the football. "),
                120 => body.push_str("Sandra went to the garden. "),
                300 => body.push_str("Daniel went to the kitchen. "),
                _ => {}
            }
        }
        let turns = vec![(Role::Doc, 0u32, body.as_str())];
        let r = l.recall("d", &turns, 1, "Where is the football?", 6);
        let texts = r.hits.iter().map(|h| h.text.clone()).collect::<Vec<_>>().join(" | ");
        assert!(texts.contains("Daniel picked up the football"), "{texts}");
        assert!(texts.contains("Daniel went to the kitchen"), "hop 2 follows Daniel: {texts}");
        assert!(!texts.contains("Sandra"), "{texts}");
        assert!(r.hits.windows(2).all(|w| w[0].ord <= w[1].ord), "document order");
        assert!(as_passages(&r)[0].starts_with("From the text above (sentence "));
        let one = Ledger::new(Cfg { mode: Mode::Auto, hops: 1, k_doc: 6, ..Cfg::default() }, None, None);
        let r1 = one.recall("d", &turns, 1, "Where is the football?", 6);
        assert!(!r1.hits.iter().any(|h| h.text.contains("kitchen")), "one hop does not reach it");
    }

    /// `TB_AUX=~/.cache/terrabeam/aux TB_ITEM=babilong_32k_qa1.jsonl:0 cargo test -p terrabeam debug_document_item -- --ignored
    /// --nocapture` (with TB_LEDGER_DEBUG=1 for every candidate's score): what the ledger returns for one real item.
    #[test]
    #[ignore]
    fn debug_document_item() {
        let aux = std::path::PathBuf::from(std::env::var("TB_AUX").unwrap());
        let (path, line) = std::env::var("TB_ITEM").unwrap().rsplit_once(':').map(|(a, b)| (a.to_string(), b.parse::<usize>().unwrap())).unwrap();
        let rev = |d: &str| std::fs::read_dir(aux.join(d)).unwrap().flatten().next().unwrap().path();
        let e = StaticEmbed::open(&rev("sentence-transformers--static-retrieval-mrl-en-v1").join("0_StaticEmbedding"), 256).unwrap();
        let x = CrossEncoder::open_with(&rev("cross-encoder--ms-marco-MiniLM-L6-v2"), true, 8).unwrap();
        let hops = std::env::var("TB_HOPS").ok().and_then(|h| h.parse().ok()).unwrap_or(2);
        let min_score = std::env::var("TB_MIN_SCORE").ok().and_then(|h| h.parse().ok()).unwrap_or(0.0);
        let l = Ledger::new(Cfg { mode: Mode::Auto, hops, min_score, ..Cfg::default() }, Some(Arc::new(e)), Some(Arc::new(x)));
        let it: Value = serde_json::from_str(std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(&path).unwrap())).nth(line).unwrap().unwrap().as_str()).unwrap();
        let body = it["context"].as_str().unwrap().to_string();
        let q = format!("Question: {}\nAnswer the question with a single word.", it["question"].as_str().unwrap());
        if let Ok(find) = std::env::var("TB_FIND") {
            let ch = chunk_turn(&body, true);
            let mut a = memindex::analyzer();
            let mut ix = MemIndex::new(0);
            for (cs, ce, _) in &ch {
                ix.push(&memindex::terms(&mut a, &body[*cs..*ce]), None);
            }
            let qt = memindex::terms(&mut a, sub_questions(&q)[0].as_str());
            println!("query terms {qt:?}; {} chunks", ch.len());
            for (rank, (sc, d)) in ix.bm25(&qt, 1000, |_| true).iter().enumerate() {
                let t = &body[ch[*d as usize].0..ch[*d as usize].1];
                if t.contains(&find) {
                    println!("  bm25 rank {rank} score {sc:.2} terms {:?}", memindex::terms(&mut a, t));
                }
            }
        }
        let turns = vec![(Role::Doc, 0u32, body.as_str())];
        let r = l.recall("dbg", &turns, 1, &q, 6);
        println!("gold {} | {}", it["gold"], r.header());
        for p in as_passages(&r) {
            println!("  {}", p.chars().take(220).collect::<String>());
        }
    }

    #[test]
    fn long_sentences_are_cut_at_multibyte_spaces_too() {
        // one long sentence whose spaces are U+200A (3 bytes) and U+3000 (3 bytes): every cut lands after a whole character
        let t = "word\u{200a}".repeat(400) + &"文字\u{3000}".repeat(300) + ".";
        for prose in [false, true] {
            let ch = chunk_turn(&t, prose);
            assert!(ch.len() > 2);
            for (a, b, _) in ch {
                assert!(t.is_char_boundary(a) && t.is_char_boundary(b));
                let _ = &t[a..b];
            }
        }
    }

    #[test]
    fn prose_sentences_ignore_hard_wraps() {
        let t = "He came in at the main\nentrance. \"Have you any news?\" Daniel went to the kitchen. Then\n\nA new paragraph";
        let s: Vec<&str> = prose_sentences(t).into_iter().map(|(a, b)| t[a..b].trim()).collect();
        assert_eq!(s, vec!["He came in at the main\nentrance.", "\"Have you any news?\"", "Daniel went to the kitchen.", "Then", "A new paragraph"]);
    }

    /// `TB_AUX=... TB_STAIR=staircase.jsonl:<step>:<task index> cargo test -p terrabeam debug_staircase_task -- --ignored
    /// --nocapture`: the excerpts the ledger returns for one Staircase task (conversation up to that step).
    #[test]
    #[ignore]
    fn debug_staircase_task() {
        let aux = std::path::PathBuf::from(std::env::var("TB_AUX").unwrap());
        let spec = std::env::var("TB_STAIR").unwrap();
        let mut it = spec.rsplitn(3, ':');
        let (ti, step, path) = (it.next().unwrap().parse::<usize>().unwrap(), it.next().unwrap().to_string(), it.next().unwrap().to_string());
        let rev = |d: &str| std::fs::read_dir(aux.join(d)).unwrap().flatten().next().unwrap().path();
        let e = StaticEmbed::open(&rev("sentence-transformers--static-retrieval-mrl-en-v1").join("0_StaticEmbedding"), 256).unwrap();
        let x = CrossEncoder::open_with(&rev("cross-encoder--ms-marco-MiniLM-L6-v2"), true, 8).unwrap();
        let l = Ledger::new(Cfg { mode: Mode::Auto, ..Cfg::default() }, Some(Arc::new(e)), Some(Arc::new(x)));
        let conv: Value = serde_json::from_str(std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(&path).unwrap())).next().unwrap().unwrap().as_str()).unwrap();
        let mut msgs = vec![serde_json::json!({"role": "system", "content": conv["system"]})];
        let mut task = Value::Null;
        for st in conv["steps"].as_array().unwrap() {
            msgs.extend(st["turns"].as_array().unwrap().iter().cloned());
            if st["step"] == step.as_str() {
                task = st["tasks"][ti].clone();
                break;
            }
        }
        let q = format!("{} Answer briefly.", task["question"].as_str().unwrap());
        msgs.push(serde_json::json!({"role": "user", "content": q}));
        let (t, n) = conversation_of(&msgs);
        let tr: Vec<(Role, u32, &str)> = t.iter().map(|(r, j, s)| (*r, *j, s.as_str())).collect();
        let r = l.recall("dbg", &tr, n, &q, 6);
        println!("{} | gold {} stale {} | {}", task["question"], task["gold"], task["stale"], r.header());
        for p in as_passages(&r) {
            println!("  {}", p.chars().take(240).collect::<String>());
        }
    }

    /// Offline retrieval quality on Staircase files (no model): for every task, is the gold value in the excerpts, and is the
    /// excerpt holding it not marked as replaced? `TB_AUX=... TB_STAIR_ALL=dev.jsonl[:maxstep] cargo test --release -p terrabeam
    /// eval_staircase_retrieval -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn eval_staircase_retrieval() {
        let aux = std::path::PathBuf::from(std::env::var("TB_AUX").unwrap());
        let spec = std::env::var("TB_STAIR_ALL").unwrap();
        let (path, maxstep) = match spec.split_once(':') {
            Some((p, m)) => (p.to_string(), Some(m.to_string())),
            None => (spec.clone(), None),
        };
        let rev = |d: &str| std::fs::read_dir(aux.join(d)).unwrap().flatten().next().unwrap().path();
        let e = Arc::new(StaticEmbed::open(&rev("sentence-transformers--static-retrieval-mrl-en-v1").join("0_StaticEmbedding"), 256).unwrap());
        let x = Arc::new(CrossEncoder::open_with(&rev("cross-encoder--ms-marco-MiniLM-L6-v2"), true, 8).unwrap());
        let norm = |t: &str| t.to_lowercase().replace([',', '$'], "");
        let mut by: std::collections::BTreeMap<(String, String), (u32, u32, u32)> = Default::default();
        let mut steps_seen: Vec<String> = vec![];
        for line in std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(&path).unwrap())) {
            let conv: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let l = Ledger::new(Cfg { mode: Mode::Auto, ..Cfg::default() }, Some(e.clone()), Some(x.clone()));
            let mut msgs = vec![serde_json::json!({"role": "system", "content": conv["system"]})];
            for st in conv["steps"].as_array().unwrap() {
                msgs.extend(st["turns"].as_array().unwrap().iter().cloned());
                let step = st["step"].as_str().unwrap().to_string();
                if !steps_seen.contains(&step) {
                    steps_seen.push(step.clone());
                }
                for t in st["tasks"].as_array().unwrap() {
                    let q = format!("{} Answer briefly.", t["question"].as_str().unwrap());
                    let mut m2 = msgs.clone();
                    m2.push(serde_json::json!({"role": "user", "content": q}));
                    let (tt, n) = conversation_of(&m2);
                    let tr: Vec<(Role, u32, &str)> = tt.iter().map(|(r, j, s)| (*r, *j, s.as_str())).collect();
                    let r = l.recall(conv["cid"].as_str().unwrap(), &tr, n, &q, 6);
                    let ty = t["type"].as_str().unwrap().to_string();
                    let golds: Vec<String> = t["gold"].as_array().unwrap().iter().map(|g| norm(g.as_str().unwrap())).collect();
                    let calc = ty == "calculation";
                    // a calculation needs both fees: the gold sum is never in the text; count it found when the excerpts name both vendors
                    let found = if calc {
                        let qn = t["question"].as_str().unwrap();
                        let names: Vec<&str> = qn.split(" of the ").nth(1).and_then(|z| z.split(" contracts").next()).map(|z| z.split(" and ").collect()).unwrap_or_default();
                        names.iter().all(|nm| r.hits.iter().any(|h| h.text.contains(nm) && (h.text.contains("fee") || h.text.contains('$'))))
                    } else {
                        r.hits.iter().any(|h| golds.iter().any(|g| norm(&h.text).contains(g.as_str())))
                    };
                    let wrongly_replaced = !calc && r.hits.iter().any(|h| h.replaced_by.is_some() && golds.iter().any(|g| norm(&h.text).contains(g.as_str())));
                    let e = by.entry((step.clone(), ty)).or_default();
                    e.0 += 1;
                    e.1 += found as u32;
                    e.2 += wrongly_replaced as u32;
                }
                if maxstep.as_deref() == Some(step.as_str()) {
                    break;
                }
            }
        }
        let (mut n, mut f, mut w) = (0, 0, 0);
        for step in &steps_seen {
            let row: Vec<String> = by.iter().filter(|((s, _), _)| s == step).map(|((_, ty), (a, b, c))| {
                n += a; f += b; w += c;
                format!("{ty} {b}/{a}{}", if *c > 0 { format!(" (gold marked replaced {c})") } else { String::new() })
            }).collect();
            println!("RETRIEVAL {step:5} {}", row.join(" | "));
        }
        println!("RETRIEVAL TOTAL gold in excerpts {f}/{n} = {:.1}% ; gold wrongly marked replaced {w}", 100.0 * f as f64 / n.max(1) as f64);
    }

    #[test]
    fn questions_naming_several_entities_get_one_query_each() {
        let q = "What is the combined monthly fee of the Brightline Energy and Lumen Telecom contracts, with any changes we made since?";
        let qs = entity_queries(vec![q.to_string()]);
        assert_eq!(qs.len(), 3, "{qs:?}");
        assert!(qs[1..].iter().any(|x| x.contains("Brightline Energy") && !x.contains("Lumen")), "{qs:?}");
        assert!(qs[1..].iter().any(|x| x.contains("Lumen Telecom") && !x.contains("Brightline")), "{qs:?}");
        assert_eq!(entity_queries(vec!["Where is Mary?".into()]), vec!["Where is Mary?".to_string()]);
    }

    #[test]
    fn sub_questions_split_on_question_marks() {
        assert_eq!(sub_questions("Who is it? Where is it? Answer briefly."), vec!["Who is it?", "Where is it?"]);
        assert_eq!(sub_questions("Tell me the code"), vec!["Tell me the code"]);
    }

    #[test]
    fn rerank_off_and_rrf_cap_work() {
        let l = Ledger::new(Cfg { mode: Mode::Auto, rerank: false, cand_rerank: 4, ..Cfg::default() }, None, None);
        assert_eq!(l.retrievers(), "bm25");
        let m = conv(40, &[(15, "Quick note for later: The backup valve rating is 438 kPa in sector B.")]);
        let r = ask(&l, "u|rrf", &m, "What is the backup valve rating?");
        assert!(r.hits.iter().any(|h| h.text.contains("438 kPa")), "{:?}", r.hits);

        // Verify rrf_cap caps total candidates and pins exact hyphenated record IDs even if outside top RRF rank.
        let mut s = Sess::default();
        let mut a = memindex::analyzer();
        let mut texts = vec![];
        for i in 0..30 {
            texts.push(format!("Filler chunk number {i} covering general balcony tomato care routines."));
        }
        texts.push("Ticket OPP-99887 belongs to Orion Logistics at dock 4.".to_string());
        for t in &texts {
            let off = s.arena.len();
            s.arena.push_str(t);
            let terms = memindex::terms(&mut a, t);
            s.ix.push(&terms, None);
            s.chunks.push(Chunk { turn: 0, role: Role::User, ord: 0, off, len: t.len() as u32 });
        }
        let bm: Vec<u32> = (0..30).collect();
        let dense: Vec<u32> = vec![5, 2, 10, 30];
        let exact = exact_ids("Show me OPP-99887 status");
        let capped = rrf_cap(&[&bm, &dense], &s, &exact, 6);
        assert_eq!(capped.len(), 6);
        assert!(capped.contains(&30), "exact ID chunk must stay pinned: {capped:?}");
        assert_eq!(capped[0], 30, "pinned chunk leads");
        assert!(capped.contains(&2) && capped.contains(&5), "multi-signal RRF hits rank next: {capped:?}");
    }

    #[test]
    fn doc_spans_and_borrowed_conversation_match() {
        let mut sents = (0..60).map(|i| format!("Filler sentence {i} describes standard maintenance checklists.")).collect::<Vec<_>>();
        sents.insert(27, "The turbine trip limit is 912 RPM according to annex C.".to_string());
        let long_doc = format!("{} ", sents.join(" ")).repeat(18);
        assert!(long_doc.len() > crate::inject::LONG);
        let m = vec![
            json!({"role": "system", "content": "be concise"}),
            json!({"role": "user", "content": "Earlier we logged batch BX-204."}),
            json!({"role": "assistant", "content": "Noted."}),
            json!({"role": "user", "content": format!("{long_doc}\nQuestion: What is the turbine trip limit?")}),
        ];
        let (owned, n1) = conversation_of(&m);
        let (borrowed, n2) = conversation_borrowed(&m);
        assert_eq!(n1, n2);
        assert_eq!(owned.len(), borrowed.len());
        for ((r1, i1, t1), (r2, i2, t2)) in owned.iter().zip(borrowed.iter()) {
            assert_eq!((r1, i1, t1.as_str()), (r2, i2, t2.as_ref()));
        }
        assert!(matches!(borrowed[0].2, Cow::Borrowed(_)), "string messages avoid cloning");
        let l = Ledger::new(Cfg { mode: Mode::Auto, hops: 1, ..Cfg::default() }, None, None);
        let tr: Vec<(Role, u32, &str)> = owned.iter().map(|(r, i, t)| (*r, *i, t.as_str())).collect();
        let r_owned = l.recall_with("u|s1", &tr, n1, "What is the turbine trip limit?", 6, false);
        let r_borrowed = l.recall_with_borrowed("u|s2", &borrowed, n2, "What is the turbine trip limit?", 6, false);
        let h1: Vec<&str> = r_owned.hits.iter().map(|h| h.text.as_str()).collect();
        let h2: Vec<&str> = r_borrowed.hits.iter().map(|h| h.text.as_str()).collect();
        assert_eq!(h1, h2);
        assert!(h2.iter().any(|t| t.contains("912 RPM")), "{h2:?}");
    }

    #[test]
    fn dense_fallback_runs_when_bm25_is_weak_or_absent() {
        let mut a = memindex::analyzer();
        let qt = memindex::terms(&mut a, "lodging receipt");
        let qids: Vec<String> = vec![];
        // Whole chunk with weak BM25 (<= 0.5) must still accept strong dense similarity (>= 0.35).
        assert_eq!(score_no_rerank_unit(0, "hotel folio paid", Some(0.2), Some(0.72), &qt, &qids, &mut a), Some(0.72 * 5.0));
        // Passing BM25 still takes precedence, and weak BM25 + weak dense stays rejected.
        assert_eq!(score_no_rerank_unit(0, "lodging receipt", Some(1.4), Some(0.8), &qt, &qids, &mut a), Some(1.4));
        assert_eq!(score_no_rerank_unit(0, "unrelated line", Some(0.2), Some(0.2), &qt, &qids, &mut a), None);
        // Document sentence requires lexical or ID overlap, then falls back from absent/weak BM25 to dense.
        assert_eq!(score_no_rerank_unit(1, "lodging summary line", None, Some(0.6), &qt, &qids, &mut a), Some(3.0));
    }

    #[test]
    fn hop_filters_ineligible_chunks_before_rrf_cap() {
        let l = Ledger::new(Cfg { mode: Mode::Auto, cand_rerank: 1, ..Cfg::default() }, None, None);
        let mut s = Sess::default();
        let mut a = memindex::analyzer();
        let texts = [
            "Daniel carried the key in sector seven.",
            "Oak vault maintenance checklist only.",
            "Daniel locked the oak vault behind the cedar panel.",
        ];
        for (ord, t) in texts.iter().enumerate() {
            let off = s.arena.len();
            s.arena.push_str(t);
            let terms = memindex::terms(&mut a, t);
            s.ix.push(&terms, None);
            s.chunks.push(Chunk { turn: ord as u32, role: Role::User, ord: ord as u32, off, len: t.len() as u32 });
        }
        let sel = vec![(10.0, unit(0, 0))];
        let subs = vec!["Where is the oak vault?".to_string()];
        let mut doc_spans = HashMap::new();
        let out = l.hop(&s, &subs, &sel, 6, 3.0, false, &mut a, &mut doc_spans);
        assert_eq!(out.len(), 1, "entity bridge must find chunk 2: {out:?}");
        assert_eq!(unit_chunk(out[0].1), 2);

        // Chunks 0 (in sel) and 1 (lacks entity "daniel") outrank chunk 2 in BM25; cap=1 must still return chunk 2.
        let has_ent = |t: &str| t.to_lowercase().contains("daniel");
        let kept = hop_candidates(&s, &sel, &has_ent, false, &mut doc_spans, vec![0, 1, 2], vec![], &[], 1, &mut a);
        assert_eq!(kept, vec![unit(2, 0)]);
    }
}
