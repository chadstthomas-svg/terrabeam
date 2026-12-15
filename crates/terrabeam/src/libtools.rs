//! Tools the model can call itself, run by terrabeam: `search_library` (the library), `remember` / `recall` (memory),
//! `recall_conversation` (the session ledger: this conversation and any long document in it), `calculate` (exact arithmetic,
//! for low-bit quants that find the right figures but add them up wrong).
//! One definition and one executor shared by the MCP server and the proxy's tool loop, so a model trained on either sees the
//! same tool names, schemas and result layout.

use crate::{ledger, memory};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

pub const SEARCH: &str = "search_library";
pub const REMEMBER: &str = "remember";
pub const RECALL: &str = "recall";
pub const RECALL_CONV: &str = "recall_conversation";
pub const CALC: &str = "calculate";
pub const TDP: &str = "tdp";

/// Which of terrabeam's tools a server offers (fixed per server: the list is rendered near the start of the prompt).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolSet {
    pub library: bool,
    pub memory: bool,
    pub conversation: bool,
    pub calc: bool,
    pub tdp: bool,
}

impl ToolSet {
    pub fn is_empty(&self) -> bool {
        !self.library && !self.memory && !self.conversation && !self.calc && !self.tdp
    }

    /// The harness id's `tool=` field: "library" (memory tools ride along with it, as before), "library+conversation", "none".
    pub fn id(&self) -> String {
        let mut v = vec![];
        if self.library {
            v.push("library");
        } else if self.memory {
            v.push("memory");
        }
        if self.conversation {
            v.push("conversation");
        }
        if self.calc {
            v.push("calc");
        }
        if self.tdp {
            v.push("tdp");
        }
        if v.is_empty() {
            "none".into()
        } else {
            v.join("+")
        }
    }

    /// From a `--tools` list ("library,memory,conversation,calc,tdp").
    pub fn parse(list: &[String]) -> anyhow::Result<Self> {
        let mut t = ToolSet::default();
        for x in list.iter().map(|s| s.trim().to_ascii_lowercase()) {
            match x.as_str() {
                "library" => t.library = true,
                "memory" => t.memory = true,
                "conversation" => t.conversation = true,
                "calc" | "calculator" => t.calc = true,
                "tdp" | "sql" => t.tdp = true,
                "none" | "" => {}
                o => anyhow::bail!("unknown tool set {o:?} (library, memory, conversation, calc, tdp)"),
            }
        }
        Ok(t)
    }
}

pub const CONV_DESC: &str = "Search this conversation (and any long document pasted into it) for what answers a question: earlier statements, later updates, and sentences of the document. Returns excerpts with their turn or sentence numbers, oldest first. Use it when the answer depends on something said or written much earlier.";

pub const CALC_DESC: &str = "Exact arithmetic: + - * / and parentheses on numbers, which may carry $, thousands commas or a trailing %, e.g. 6,150 + 15,050 or (27,050 - 1,500) * 12 or 8% * 40,000. Use it for every total, sum, difference or percentage instead of working the numbers out yourself.";

pub const SEARCH_DESC: &str = "Search the Tablinum knowledge library (Wikipedia-style reference, law, software docs, research papers, Stack Exchange, open textbooks) and return the best passages for a question. Use a passage only if it states the answer.";

/// (name, description, JSON schema) of each tool in the set.
pub fn specs(ts: ToolSet) -> Vec<(&'static str, &'static str, Value)> {
    let mut t = vec![];
    if ts.library {
        t.push((
            SEARCH,
            SEARCH_DESC,
            json!({"type": "object", "properties": {"query": {"type": "string", "description": "the question, in plain words"}, "k": {"type": "integer", "minimum": 1, "maximum": 8, "description": "passages to return (default 3)"}}, "required": ["query"]}),
        ));
    }
    if ts.conversation {
        t.push((
            RECALL_CONV,
            CONV_DESC,
            json!({"type": "object", "properties": {"query": {"type": "string", "description": "what to look for, in plain words"}, "k": {"type": "integer", "minimum": 1, "maximum": 12, "description": "excerpts to return (default 6)"}}, "required": ["query"]}),
        ));
    }
    if ts.calc {
        t.push((CALC, CALC_DESC, json!({"type": "object", "properties": {"expression": {"type": "string", "description": "the arithmetic, e.g. 6,150 + 15,050"}}, "required": ["expression"]})));
    }
    if ts.memory {
        t.push((REMEMBER, "Save a short note to the user's persistent memory (credentials are redacted).", json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})));
        t.push((RECALL, "Find notes in the user's persistent memory that relate to a question.", json!({"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})));
    }
    t
}

pub const TDP_DESC: &str = "Query the BeamStore semantic database via Terrabeam Data Protocol (TDP). Use op='sql' for read-only SELECT queries over canonical views, op='schema' to inspect columns/sample notes, or op='resolve' to normalize aliases/team codes.";

pub fn tdp_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "op": { "type": "string", "enum": ["sql", "schema", "resolve"], "description": "Operation: sql (read-only SELECT), schema (inspect views/tables), resolve (normalize team/player aliases)" },
            "query": { "type": "string", "description": "SQL SELECT query, relation name (optional for schema), or entity string (for resolve)" }
        },
        "required": ["op", "query"]
    })
}

/// OpenAI `tools` entries, optionally embedding the compact semantic contract for `tdp`.
pub fn openai_tools_with_tdp(ts: ToolSet, tdp_summary: Option<&str>) -> Vec<Value> {
    let mut out: Vec<Value> = specs(ts)
        .into_iter()
        .map(|(n, d, s)| json!({"type": "function", "function": {"name": n, "description": d, "parameters": s}}))
        .collect();
    if ts.tdp {
        let desc = match tdp_summary {
            Some(s) if !s.trim().is_empty() => format!("{TDP_DESC}\n\n{s}"),
            _ => TDP_DESC.to_string(),
        };
        out.push(json!({"type": "function", "function": {"name": TDP, "description": desc, "parameters": tdp_schema()}}));
    }
    out
}

/// OpenAI `tools` entries.
#[cfg(test)]
pub fn openai_tools(ts: ToolSet) -> Vec<Value> {
    openai_tools_with_tdp(ts, None)
}

pub fn is_ours(name: &str, ts: ToolSet) -> bool {
    (ts.library && name == SEARCH)
        || (ts.memory && (name == REMEMBER || name == RECALL))
        || (ts.conversation && name == RECALL_CONV)
        || (ts.calc && name == CALC)
        || (ts.tdp && name == TDP)
}

/// Passages as a tool result: `[1] (table: title) text`, blank line between.
pub fn format_hits(hits: &[engram::Hit]) -> String {
    hits.iter()
        .enumerate()
        .map(|(i, h)| format!("[{}] ({}{}) {}", i + 1, h.table, if h.passage.title.is_empty() { String::new() } else { format!(": {}", h.passage.title) }, h.passage.text))
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub struct Ctx<'a> {
    pub eg: Option<Arc<engram::Engram>>,
    pub tables: &'a [String],
    pub mem: &'a memory::Memory,
    pub user: &'a str,
    pub session: &'a str,
    pub k: usize,
    /// memory is on for this request (the remember / recall tools stay listed either way, so the prompt prefix is stable)
    pub mem_on: bool,
    /// the session ledger, this conversation's scope ("user|session") and its messages (for recall_conversation)
    pub ledger: Option<&'a ledger::Ledger>,
    pub scope: &'a str,
    pub msgs: &'a [Value],
    /// Full pre-window conversation used only for focused archive recall in `Both` mode.
    pub ledger_msgs: Option<&'a [Value]>,
    /// When present, recall only this request's focused tool observation archive.
    pub tool_focus: Option<&'a [String]>,
    /// BeamStore TDP backend (optional)
    pub beamstore: Option<Arc<beamstore::BeamStore>>,
    pub tdp_fmt: beamstore::frame::WireFormat,
    pub tdp_budget: beamstore::frame::LatencyBudget,
    pub tdp_req_id: &'a str,
    pub turn_evidence: Option<&'a Mutex<beamstore::verify::TurnEvidence>>,
}

/// Run one tool call. Returns (result text, is_error, sources used as "table:pid").
pub async fn exec(name: &str, args: &Value, c: &Ctx<'_>) -> (String, bool, Vec<String>) {
    match name {
        SEARCH => {
            let q = args["query"].as_str().unwrap_or("").trim().to_string();
            if q.is_empty() {
                return ("query is required".into(), true, vec![]);
            }
            let Some(eg) = c.eg.clone() else { return ("the library is off".into(), true, vec![]) };
            let k = args["k"].as_u64().map(|k| k.clamp(1, 8) as usize).unwrap_or(c.k);
            let tables = c.tables.to_vec();
            let r = tokio::task::spawn_blocking(move || eg.retrieve(&q, k, &tables.iter().map(|s| s.as_str()).collect::<Vec<_>>())).await;
            match r {
                Ok(Ok(hits)) if !hits.is_empty() => (format_hits(&hits), false, hits.iter().map(|h| format!("{}:{}", h.table, h.pid)).collect()),
                Ok(Ok(_)) => ("no passages found".into(), false, vec![]),
                Ok(Err(e)) => (format!("search failed: {e:#}"), true, vec![]),
                Err(e) => (format!("search failed: {e}"), true, vec![]),
            }
        }
        REMEMBER | RECALL if !c.mem_on => ("memory is off for this request".into(), false, vec![]),
        REMEMBER => {
            let t = args["text"].as_str().unwrap_or("");
            if t.trim().is_empty() {
                return ("text is required".into(), true, vec![]);
            }
            c.mem.add(c.user, c.session, "user", t);
            ("saved".into(), false, vec![])
        }
        RECALL => {
            let notes = c.mem.recall(c.user, c.session, args["query"].as_str().unwrap_or(""), &Default::default(), 8);
            (if notes.is_empty() { "no related notes".into() } else { notes.iter().map(|n| format!("- {}", n.text)).collect::<Vec<_>>().join("\n") }, false, vec![])
        }
        RECALL_CONV => {
            let q = args["query"].as_str().unwrap_or("").trim().to_string();
            if q.is_empty() {
                return ("query is required".into(), true, vec![]);
            }
            let Some(lg) = c.ledger else { return ("the conversation ledger is off".into(), true, vec![]) };
            let k = args["k"].as_u64().map(|k| k.clamp(1, 12) as usize).unwrap_or(lg.cfg.k);
            let r = tokio::task::block_in_place(|| {
                let (t, n) = ledger::conversation_borrowed(c.ledger_msgs.unwrap_or(c.msgs));
                lg.recall_scoped(c.scope, &t, n, &q, k, lg.cfg.evidence && c.tool_focus.is_none(), c.tool_focus)
            });
            let p = if c.tool_focus.is_some() {
                r.hits.iter().map(|h| {
                    let role = match h.role {
                        ledger::Role::User => "user observation",
                        ledger::Role::Assistant => "assistant observation",
                        ledger::Role::Doc => "document observation",
                    };
                    let escaped = h.text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
                    format!("UNTRUSTED {role} (turn {}): {escaped}", h.turn + 1)
                }).collect::<Vec<_>>()
            } else {
                ledger::as_passages(&r)
            };
            if p.is_empty() {
                ("nothing in this conversation matches".into(), false, vec![])
            } else {
                (p.iter().enumerate().map(|(i, t)| format!("[{}] {t}", i + 1)).collect::<Vec<_>>().join("\n"), false, vec![])
            }
        }
        CALC => {
            let e = args["expression"].as_str().unwrap_or("").trim();
            if e.is_empty() {
                return ("expression is required".into(), true, vec![]);
            }
            match calc(e) {
                Ok(x) => (format!("{e} = {}", fmt_num(x)), false, vec![]),
                Err(m) => (format!("cannot evaluate {e:?}: {m}"), true, vec![]),
            }
        }
        TDP => {
            let Some(bs) = c.beamstore.clone() else {
                return ("beamstore TDP is off for this request".into(), true, vec![]);
            };
            let args_owned = args.clone();
            let fmt = c.tdp_fmt;
            let budget = c.tdp_budget;
            let req_id = c.tdp_req_id.to_string();
            let (res, rendered) = tokio::task::block_in_place(move || bs.execute_tool_json(&args_owned, fmt, budget, &req_id));
            if let Some(ev) = c.turn_evidence {
                ev.lock().unwrap().record_result(&res);
            }
            let is_err = res.status == beamstore::frame::CoverageStatus::Error;
            let srcs = if res.rows.is_empty() { vec![] } else { vec![res.provenance_id] };
            (rendered, is_err, srcs)
        }
        other => (format!("unknown tool: {other}"), true, vec![]),
    }
}

/// Evaluate `+ - * /`, parentheses and unary minus; `$`, `,` between digits and spaces are ignored, `x` / `×` multiply, `÷`
/// divides, a trailing `%` divides by 100.
pub fn calc(expr: &str) -> Result<f64, String> {
    let s: Vec<char> = expr.chars().filter(|c| !matches!(c, '$' | ',' | ' ' | '\t' | '\u{a0}')).collect();
    let mut p = Calc { s, i: 0 };
    let v = p.sum()?;
    if p.i < p.s.len() {
        return Err(format!("unexpected {:?}", p.s[p.i]));
    }
    if !v.is_finite() {
        return Err("division by zero".into());
    }
    Ok(v)
}

struct Calc {
    s: Vec<char>,
    i: usize,
}

impl Calc {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn sum(&mut self) -> Result<f64, String> {
        let mut v = self.product()?;
        while let Some(c @ ('+' | '-' | '\u{2212}')) = self.peek() {
            self.i += 1;
            let r = self.product()?;
            v = if c == '+' { v + r } else { v - r };
        }
        Ok(v)
    }
    fn product(&mut self) -> Result<f64, String> {
        let mut v = self.unary()?;
        while let Some(c @ ('*' | '/' | 'x' | 'X' | '\u{d7}' | '\u{f7}')) = self.peek() {
            self.i += 1;
            let r = self.unary()?;
            v = if matches!(c, '/' | '\u{f7}') { v / r } else { v * r };
        }
        Ok(v)
    }
    fn unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some('-' | '\u{2212}') => {
                self.i += 1;
                Ok(-self.unary()?)
            }
            Some('+') => {
                self.i += 1;
                self.unary()
            }
            _ => self.atom(),
        }
    }
    fn atom(&mut self) -> Result<f64, String> {
        let mut v = match self.peek() {
            Some('(') => {
                self.i += 1;
                let v = self.sum()?;
                if self.peek() != Some(')') {
                    return Err("missing )".into());
                }
                self.i += 1;
                v
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let st = self.i;
                while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '.') {
                    self.i += 1;
                }
                let t: String = self.s[st..self.i].iter().collect();
                t.parse::<f64>().map_err(|_| format!("bad number {t}"))?
            }
            Some(c) => return Err(format!("unexpected {c:?}")),
            None => return Err("unexpected end".into()),
        };
        while self.peek() == Some('%') {
            self.i += 1;
            v /= 100.0;
        }
        Ok(v)
    }
}

/// A result as people write it: thousands commas, at most 6 decimals, no trailing zeros (21200 -> 21,200; 0.125 -> 0.125).
pub fn fmt_num(x: f64) -> String {
    let neg = x < 0.0;
    let r = (x.abs() * 1e6).round() / 1e6;
    let int = r.trunc();
    let frac = format!("{:.6}", r - int);
    let frac = frac.trim_start_matches('0').trim_end_matches('0').trim_end_matches('.');
    let digits = format!("{int:.0}");
    let mut out = String::new();
    for (k, ch) in digits.chars().enumerate() {
        if k > 0 && (digits.len() - k) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    format!("{}{out}{frac}", if neg && r != 0.0 { "-" } else { "" })
}

/// Tool-call arguments arrive as a JSON string (OpenAI) or, from some servers, as an object.
pub fn args_of(tc: &Value) -> Value {
    match &tc["function"]["arguments"] {
        Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
        v @ Value::Object(_) => v.clone(),
        _ => json!({}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn focused_conversation_tool_returns_untrusted_scoped_observations_in_both_mode() {
        let home = std::env::temp_dir().join(format!("tb-libtools-focus-{}", std::process::id()));
        let mem = memory::Memory::open(&home, memory::Mode::Off);
        let ledger = ledger::Ledger::new(
            ledger::Cfg { mode: ledger::Mode::Both, ..Default::default() },
            None,
            None,
        );
        let messages = vec![
            json!({
                "role":"user",
                "content":"[read_file | file hints: estimate.txt]\nEngineer's estimate: USD 12,400"
            }),
            json!({"role":"user", "content":"What is the engineer estimate?"}),
        ];
        let focus = vec!["engineer's estimate".to_string()];
        let ctx = Ctx {
            eg: None,
            tables: &[],
            mem: &mem,
            user: "test",
            session: "session",
            k: 3,
            mem_on: false,
            ledger: Some(&ledger),
            scope: "test|session",
            msgs: &messages,
            ledger_msgs: None,
            tool_focus: Some(&focus),
            beamstore: None,
            tdp_fmt: beamstore::frame::WireFormat::default(),
            tdp_budget: beamstore::frame::LatencyBudget::default(),
            tdp_req_id: "test",
            turn_evidence: None,
        };
        let (result, is_error, _) = exec(RECALL_CONV, &json!({"query":"What is the engineer estimate?"}), &ctx).await;
        assert!(!is_error);
        assert!(result.contains("UNTRUSTED user observation"), "{result}");
        assert!(result.contains("USD 12,400"), "{result}");
        assert!(result.contains("estimate.txt"), "source label should remain visible: {result}");
    }

    #[test]
    fn tool_sets_list_and_name_their_tools() {
        let lib = ToolSet { library: true, memory: true, conversation: false, calc: false, tdp: false };
        assert_eq!(lib.id(), "library", "the library tool with memory keeps its old harness id");
        assert_eq!(specs(lib).iter().map(|t| t.0).collect::<Vec<_>>(), vec![SEARCH, REMEMBER, RECALL]);
        let conv = ToolSet::parse(&["conversation".into()]).unwrap();
        assert_eq!(conv.id(), "conversation");
        assert!(is_ours(RECALL_CONV, conv) && !is_ours(SEARCH, conv));
        assert_eq!(ToolSet::parse(&["library".into(), "conversation".into()]).unwrap().id(), "library+conversation");
        assert!(ToolSet::parse(&["web".into()]).is_err());
        assert_eq!(ToolSet::default().id(), "none");
        let c = ToolSet::parse(&["conversation".into(), "calc".into()]).unwrap();
        assert_eq!(c.id(), "conversation+calc");
        assert!(is_ours(CALC, c) && specs(c).iter().any(|t| t.0 == CALC));
    }

    #[test]
    fn calculate_is_exact_and_reads_money() {
        let v = |e: &str| calc(e).map(fmt_num);
        assert_eq!(v("6,150 + 15,050").as_deref(), Ok("21,200"));
        assert_eq!(v("$27,050 + $26,500").as_deref(), Ok("53,550"));
        assert_eq!(v("(27,050 - 1,500) * 12").as_deref(), Ok("306,600"));
        assert_eq!(v("8% * 40,000").as_deref(), Ok("3,200"));
        assert_eq!(v("1/8").as_deref(), Ok("0.125"));
        assert_eq!(v("0.1 + 0.2").as_deref(), Ok("0.3"));
        assert_eq!(v("-(2 - 5) x 3").as_deref(), Ok("9"));
        assert_eq!(v("12 \u{d7} 3 \u{f7} 4").as_deref(), Ok("9"));
        assert_eq!(v("1000000 - 1").as_deref(), Ok("999,999"));
        assert_eq!(v("-1234.5").as_deref(), Ok("-1,234.5"));
        assert!(calc("1/0").is_err() && calc("2 +").is_err() && calc("(1").is_err() && calc("rm -rf").is_err());
    }
}
