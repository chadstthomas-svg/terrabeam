//! `check_quotes`: compare the values an answer quotes with the records they came from. No model involved.
//! Small models often write down the value they were looking for instead of the one in the record.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const CHECK: &str = "check_quotes";
const MAX_CLAIMS: usize = 64;
const MAX_FILES: usize = 8;

/// Text files inside one host-chosen folder.
#[derive(Clone)]
pub struct Sources {
    root: PathBuf,
    limit: usize,
}
type Record = Map<String, Value>;

impl Sources {
    pub fn new(dir: &Path, limit: usize) -> Result<Self> {
        let root = dir.canonicalize().context("--source-dir not found")?;
        ensure!(root.is_dir(), "--source-dir is not a folder");
        Ok(Self { root, limit })
    }
    pub fn read(&self, files: &Value) -> Result<Vec<(String, String)>> {
        let files = files.as_array().context("files must be a list")?;
        ensure!(files.len() <= MAX_FILES, "at most {MAX_FILES} files");
        let (mut out, mut left) = (vec![], self.limit);
        for f in files {
            let name = f.as_str().context("file names must be text")?;
            // resolve links and .. before the containment check. One message for missing and outside, so neither is revealed.
            let path = self
                .root
                .join(name)
                .canonicalize()
                .ok()
                .filter(|p| p.starts_with(&self.root) && p.is_file())
                .with_context(|| format!("no such file: {name}"))?;
            ensure!(std::fs::metadata(&path)?.len() <= left as u64, "files exceed --source-dir-bytes");
            let body = String::from_utf8(std::fs::read(&path)?).ok().with_context(|| format!("not a text file: {name}"))?;
            left = left.checked_sub(body.len()).context("files exceed --source-dir-bytes")?;
            out.push((name.to_owned(), body));
        }
        Ok(out)
    }
    pub fn tool() -> Value {
        json!({"name":CHECK,"description":"Check values you are about to rely on against the source records. Give each chosen record's ID and the values you read for it. Returns the fields that differ and what the record really says. Call it before acting on a choice. It checks what the record says, not whether that meets the request.",
            "inputSchema":{"type":"object","additionalProperties":false,"required":["files","claims"],"properties":{
                "files":{"type":"array","minItems":1,"maxItems":MAX_FILES,"items":{"type":"string"},"description":"JSON, JSON Lines, CSV or TSV files holding the records, by relative path."},
                "claims":{"type":"array","minItems":1,"maxItems":MAX_CLAIMS,"items":{"type":"object","additionalProperties":false,"required":["id","values"],"properties":{"id":{"type":["string","number"]},"values":{"type":"object","description":"Field name to the value you read."}}}}}}})
    }
    pub fn check(&self, args: &Value) -> Result<Value> {
        let input = args.as_object().context("expected arguments")?;
        ensure!(input.keys().all(|k| k == "files" || k == "claims"), "unexpected argument");
        let records = records(&self.read(&args["files"])?);
        ensure!(!records.is_empty(), "no records found in these files");
        let claims = args["claims"].as_array().context("expected claims")?;
        ensure!((1..=MAX_CLAIMS).contains(&claims.len()), "expected 1-{MAX_CLAIMS} claims");
        let mut all = true;
        let results = claims
            .iter()
            .map(|c| {
                let id = plain(&c["id"]).filter(|i| !i.is_empty()).context("each claim needs an id")?;
                let values = c["values"].as_object().context("each claim needs values")?;
                let found = find(&records, &id);
                let problems = if found.is_empty() {
                    vec![json!({"problem":"no record with this ID"})]
                } else {
                    problems(&found, values)
                };
                all &= problems.is_empty();
                Ok(json!({"id":id,"ok":problems.is_empty(),"problems":problems}))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(json!({"ok":all,"claims":results}))
    }
}

/// Every object with at least one plain value, from JSON, JSON Lines (other lines are ignored), CSV or TSV.
pub fn records(files: &[(String, String)]) -> Vec<Record> {
    let mut out = vec![];
    for (name, body) in files {
        let lower = name.to_lowercase();
        if lower.ends_with(".csv") || lower.ends_with(".tsv") {
            table(body, if lower.ends_with(".tsv") { '\t' } else { ',' }, &mut out);
        } else if let Ok(v) = serde_json::from_str::<Value>(body) {
            gather(&v, &mut out);
        } else {
            for v in body.lines().filter_map(|l| serde_json::from_str::<Value>(l.trim()).ok()) {
                gather(&v, &mut out);
            }
        }
    }
    out
}
fn gather(v: &Value, out: &mut Vec<Record>) {
    match v {
        Value::Array(a) => a.iter().for_each(|x| gather(x, out)),
        Value::Object(o) => {
            if o.values().any(|x| plain(x).is_some()) {
                let mut flat = Map::new();
                flatten("", o, &mut flat);
                out.push(flat);
            }
            o.values().for_each(|x| gather(x, out));
        }
        _ => {}
    }
}
fn flatten(prefix: &str, o: &Record, out: &mut Record) {
    for (k, v) in o {
        let k = format!("{prefix}{k}");
        match v {
            Value::Object(n) => flatten(&format!("{k}."), n, out),
            _ => {
                out.insert(k, v.clone());
            }
        }
    }
}
fn table(body: &str, sep: char, out: &mut Vec<Record>) {
    let (mut rows, mut row, mut cell, mut quoted) = (vec![], vec![], String::new(), false);
    let mut chars = body.trim_start_matches('\u{feff}').chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                cell.push('"');
            }
            '"' if quoted || cell.is_empty() => quoted = !quoted,
            '\r' if !quoted && chars.peek() == Some(&'\n') => {}
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            c if c == sep && !quoted => row.push(std::mem::take(&mut cell)),
            c => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    let mut rows = rows.into_iter();
    let Some(head) = rows.next() else { return };
    for r in rows.filter(|r| r.iter().any(|c| !c.trim().is_empty())) {
        // an empty cell is a missing value
        out.push(head.iter().zip(r).map(|(h, c)| (h.trim().to_owned(), if c.trim().is_empty() { Value::Null } else { json!(c.trim()) })).collect());
    }
}
fn plain(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.trim().to_owned()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}
fn key(k: &str) -> String {
    k.chars().filter(|c| c.is_alphanumeric() || *c == '.').flat_map(char::to_lowercase).collect()
}
/// Records named by this ID. A field called "id" wins over other ID-like fields, so a reference elsewhere is not mistaken for the record.
pub fn find<'a>(records: &'a [Record], id: &str) -> Vec<&'a Record> {
    let tier = |f: &dyn Fn(&str) -> bool| -> Vec<&'a Record> {
        records.iter().filter(|r| r.iter().any(|(k, v)| f(&key(k)) && plain(v).is_some_and(|p| p.eq_ignore_ascii_case(id.trim())))).collect()
    };
    let first = tier(&|k| k == "id");
    if !first.is_empty() {
        return first;
    }
    tier(&|k| k.ends_with("id") || ["sku", "code", "key", "number", "ref"].iter().any(|s| k.ends_with(s)))
}
fn same(quoted: &Value, actual: &Value) -> bool {
    if let Value::Array(a) = actual {
        return match quoted {
            Value::Array(q) => q.len() == a.len() && q.iter().all(|x| a.iter().any(|y| same(x, y))),
            q => a.iter().any(|y| same(q, y)),
        };
    }
    let (q, a) = (plain(quoted).map(|s| s.to_lowercase()), plain(actual).map(|s| s.to_lowercase()));
    match (q, a) {
        (None, None) => quoted.is_null() && actual.is_null(),
        (Some(q), None) => actual.is_null() && ["null", "none", "missing", "unknown", ""].contains(&q.as_str()),
        (Some(q), Some(a)) => {
            let num = |s: &str| s.trim_start_matches('$').replace(',', "").parse::<f64>().ok();
            q == a || matches!((num(&q), num(&a)), (Some(x), Some(y)) if x == y)
        }
        _ => false,
    }
}
/// Fields that differ. When several records share the ID, the closest one is used.
pub fn problems(found: &[&Record], quotes: &Record) -> Vec<Value> {
    if quotes.is_empty() {
        return vec![json!({"problem":"no values quoted"})];
    }
    found
        .iter()
        .map(|r| {
            quotes
                .iter()
                .filter_map(|(f, q)| match r.get(f).or_else(|| r.iter().find(|(k, _)| key(k) == key(f)).map(|(_, v)| v)) {
                    None => Some(json!({"field":f,"problem":"the record has no such field"})),
                    Some(a) if same(q, a) => None,
                    Some(a) => Some(json!({"field":f,"quoted":q,"record":a})),
                })
                .collect::<Vec<_>>()
        })
        .min_by_key(Vec::len)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn load(name: &str, body: &str) -> Vec<Record> {
        records(&[(name.into(), body.into())])
    }
    fn bad(r: &[Record], id: &str, q: Value) -> usize {
        problems(&find(r, id), q.as_object().unwrap()).len()
    }

    #[test]
    fn finds_misread_values_in_every_format() {
        let files = [
            ("a.jsonl", "Records:\n{\"id\":\"a1\",\"supplier\":\"Orrin\",\"stock\":20}\n{\"id\":\"b2\",\"supplier\":\"Vantiq\",\"stock\":null}\n"),
            ("a.json", r#"{"page":1,"items":[{"id":"a1","supplier":"Orrin","stock":20},{"id":"b2","supplier":"Vantiq","stock":null}]}"#),
            ("a.csv", "id,supplier,stock\r\na1,\"Orrin\",20\r\nb2,Vantiq,\r\n"),
        ];
        for (n, b) in files {
            let r = load(n, b);
            assert_eq!(bad(&r, "a1", json!({"supplier":"orrin ","Stock":"20.0"})), 0, "{n}");
            assert_eq!(bad(&r, "a1", json!({"supplier":"Vantiq","stock":20})), 1, "{n}");
            assert_eq!(bad(&r, "b2", json!({"stock":null})), 0, "{n}");
            assert_eq!(bad(&r, "b2", json!({"stock":20})), 1, "{n}");
            assert_eq!(bad(&r, "a1", json!({"colour":"red"})), 1, "{n}");
            assert_eq!(bad(&r, "a1", json!({})), 1, "{n}");
            assert!(find(&r, "zz").is_empty(), "{n}");
        }
    }
    #[test]
    fn handles_references_nesting_lists_and_quoted_cells() {
        let r = load("o.json", r#"[{"id":"o1","item_id":"a1","total":5},{"id":"a1","size":{"unit":"cm","w":4},"tags":["x","y"],"price":"$1,200.00"}]"#);
        assert_eq!(find(&r, "A1").len(), 1);
        assert_eq!(bad(&r, "a1", json!({"size.unit":"cm","tags":"y","price":1200})), 0);
        assert_eq!(bad(&r, "a1", json!({"size.unit":"mm","tags":["x","z"]})), 2);
        let r = load("t.csv", "sku,note\nS1,\"a \"\"b\"\", c\nd\"\n");
        assert_eq!(bad(&r, "S1", json!({"note":"a \"b\", c\nd"})), 0);
        assert!(load("x.txt", "plain words").is_empty());
    }
}
