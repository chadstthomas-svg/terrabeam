//! Post-flight number & entity verifier (`TurnEvidence`).
//! Cross-checks model draft responses against exact tool-returned values, catching
//! ungrounded or contradicted statistics before returning to the client.

use crate::catalog::fold_ascii;
use crate::frame::{CellValue, ColumnarResult};
use std::collections::HashSet;

#[derive(Clone, Debug, Default)]
pub struct TurnEvidence {
    pub numbers: Vec<(f64, String)>,
    pub texts: Vec<(String, String)>, // (folded, provenance_id)
    pub provenance_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyResult {
    Pass,
    Mismatch {
        claimed: String,
        expected: String,
        provenance_id: String,
    },
    Warn {
        reason: String,
    },
}

impl VerifyResult {
    pub fn header_label(&self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Mismatch { .. } => "repaired",
            Self::Warn { .. } => "warn",
        }
    }
}

impl TurnEvidence {
    pub fn record_result(&mut self, res: &ColumnarResult) {
        if res.rows.is_empty() {
            return;
        }
        self.provenance_ids.push(res.provenance_id.clone());
        for row in &res.rows {
            for cell in row {
                match cell {
                    CellValue::Int(i) => self.numbers.push((*i as f64, res.provenance_id.clone())),
                    CellValue::Float(f) => {
                        self.numbers.push((*f, res.provenance_id.clone()));
                        // Also allow rounded 3-decimal rate stats (e.g. .285 and 0.285).
                        let r3 = (*f * 1000.0).round() / 1000.0;
                        self.numbers.push((r3, res.provenance_id.clone()));
                    }
                    CellValue::Text(s) => {
                        let unesc = unescape_unicode_escapes(s);
                        let f = fold_ascii(&unesc);
                        if !f.is_empty() {
                            self.texts.push((f, res.provenance_id.clone()));
                        }
                        if let Ok(n) = unesc.trim().replace(',', "").parse::<f64>() {
                            self.numbers.push((n, res.provenance_id.clone()));
                        } else {
                            for n in extract_numbers(&unesc) {
                                self.numbers.push((n, res.provenance_id.clone()));
                            }
                        }
                    }
                    CellValue::Bool(_) | CellValue::Null => {}
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.numbers.is_empty() && self.texts.is_empty()
    }

    /// Check draft text (especially `Answer:`, `Facts:`, `Stats:` lines) against tool evidence.
    pub fn verify_draft(&self, draft: &str) -> VerifyResult {
        if self.is_empty() || draft.trim().is_empty() {
            return VerifyResult::Pass;
        }
        let unescaped = unescape_unicode_escapes(draft);

        // 1. Check structured `Facts:` or `Stats:` lines if present (D4 style)
        for line in unescaped.lines().rev() {
            let t = line.trim();
            let low = t.to_ascii_lowercase();
            let rest = if let Some(r) = low.strip_prefix("facts:") {
                Some(&t[t.len() - r.len()..])
            } else if let Some(r) = low.strip_prefix("stats:") {
                Some(&t[t.len() - r.len()..])
            } else {
                None
            };
            if let Some(body) = rest {
                return self.check_kv_line(body);
            }
        }

        // 2. Check final `Answer: ...` line if present (D1/D2 style)
        for line in unescaped.lines().rev() {
            let t = line.trim();
            if let Some(pos) = t.to_ascii_lowercase().find("answer:") {
                let ans = t[pos + 7..].trim().trim_matches('*').trim();
                return self.check_answer_fragment(ans);
            }
        }

        // 3. Fallback: check numeric tokens in short answers
        self.check_answer_fragment(&unescaped)
    }

    fn check_kv_line(&self, body: &str) -> VerifyResult {
        let mut seen_any = false;
        for part in body.split(';') {
            let Some((k, v)) = part.split_once('=') else { continue };
            let key = k.trim().trim_matches('*').to_ascii_lowercase();
            let val = v.trim().trim_matches('*').trim();
            if val.is_empty() || matches!(val.to_ascii_lowercase().as_str(), "unknown" | "n/a" | "na" | "?") {
                continue;
            }
            seen_any = true;
            if let Some(num) = parse_single_number(val) {
                if !self.has_number(num) {
                    let prov = self.provenance_ids.last().cloned().unwrap_or_else(|| "tool".into());
                    let nearest = self.nearest_number_hint(num);
                    return VerifyResult::Mismatch {
                        claimed: format!("{key}={val}"),
                        expected: nearest,
                        provenance_id: prov,
                    };
                }
            } else if !self.texts.is_empty() {
                let f = fold_ascii(val);
                if !self.has_text(&f) {
                    let prov = self.provenance_ids.last().cloned().unwrap_or_else(|| "tool".into());
                    return VerifyResult::Mismatch {
                        claimed: format!("{key}={val}"),
                        expected: self.sample_text_hint(),
                        provenance_id: prov,
                    };
                }
            }
        }
        if seen_any {
            VerifyResult::Pass
        } else {
            VerifyResult::Pass
        }
    }

    fn check_answer_fragment(&self, ans: &str) -> VerifyResult {
        // Ignore trivial years (1871..=2030) when checking standalone numbers unless no other numbers exist.
        let nums = extract_numbers(ans);
        if nums.is_empty() {
            return VerifyResult::Pass;
        }
        let non_year: Vec<f64> = nums
            .iter()
            .copied()
            .filter(|n| !(n.fract() == 0.0 && *n >= 1871.0 && *n <= 2030.0))
            .collect();
        let check_list = if non_year.is_empty() { &nums } else { &non_year };
        for &n in check_list {
            if !self.has_number(n) {
                let prov = self.provenance_ids.last().cloned().unwrap_or_else(|| "tool".into());
                return VerifyResult::Mismatch {
                    claimed: format_num_short(n),
                    expected: self.nearest_number_hint(n),
                    provenance_id: prov,
                };
            }
        }
        VerifyResult::Pass
    }

    fn has_number(&self, target: f64) -> bool {
        let tol = if target.abs() < 2.0 { 0.0021 } else { (target.abs() * 1e-4).max(0.051) };
        self.numbers.iter().any(|(x, _)| (x - target).abs() <= tol)
    }

    fn has_text(&self, folded: &str) -> bool {
        if folded.is_empty() {
            return true;
        }
        let parts: Vec<&str> = folded.split_whitespace().collect();
        self.texts.iter().any(|(t, _)| {
            if t == folded || t.contains(folded) || folded.contains(t.as_str()) {
                return true;
            }
            if parts.len() >= 2 {
                let t_words: Vec<&str> = t.split_whitespace().collect();
                let mut ti = 0usize;
                let mut matched = 0usize;
                for p in &parts {
                    while ti < t_words.len() && t_words[ti] != *p {
                        ti += 1;
                    }
                    if ti < t_words.len() {
                        matched += 1;
                        ti += 1;
                    }
                }
                return matched == parts.len();
            }
            false
        })
    }

    fn nearest_number_hint(&self, target: f64) -> String {
        let mut uniq: Vec<f64> = Vec::new();
        let mut seen = HashSet::new();
        for (x, _) in &self.numbers {
            let key = format!("{x:.4}");
            if seen.insert(key) {
                uniq.push(*x);
            }
        }
        uniq.sort_by(|a, b| (a - target).abs().total_cmp(&(b - target).abs()));
        let top: Vec<String> = uniq.into_iter().take(4).map(format_num_short).collect();
        if top.is_empty() {
            "verified tool output".into()
        } else {
            top.join(", ")
        }
    }

    fn sample_text_hint(&self) -> String {
        self.texts
            .iter()
            .map(|(t, _)| t.clone())
            .take(4)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub fn format_repair_prompt(res: &VerifyResult) -> Option<String> {
    match res {
        VerifyResult::Mismatch {
            claimed,
            expected,
            provenance_id,
        } => Some(format!(
            "Verification mismatch ({provenance_id}): your draft stated '{claimed}', which does not match tool results ({expected}). Re-check the exact values returned by the tool and reply with the corrected final answer."
        )),
        _ => None,
    }
}

pub fn unescape_unicode_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if i + 5 < chars.len() && chars[i] == '\\' && chars[i + 1] == 'u' {
            let hex: String = chars[i + 2..i + 6].iter().collect();
            if let Ok(code) = u32::from_str_radix(&hex, 16) {
                if let Some(ch) = char::from_u32(code) {
                    out.push(ch);
                    i += 6;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn parse_single_number(s: &str) -> Option<f64> {
    let cleaned = s.trim().trim_start_matches('$').replace(',', "");
    if let Some(pct) = cleaned.strip_suffix('%') {
        return pct.trim().parse::<f64>().ok();
    }
    cleaned.parse::<f64>().ok()
}

fn extract_numbers(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() || ch == '.' || (ch == '-' && buf.is_empty()) || (ch == ',' && !buf.is_empty()) {
            buf.push(ch);
        } else if !buf.is_empty() {
            if let Ok(v) = buf.replace(',', "").parse::<f64>() {
                out.push(v);
            }
            buf.clear();
        }
    }
    if !buf.is_empty() {
        if let Ok(v) = buf.replace(',', "").parse::<f64>() {
            out.push(v);
        }
    }
    out
}

fn format_num_short(x: f64) -> String {
    if (x.fract()).abs() < 1e-9 {
        format!("{x:.0}")
    } else {
        let s = format!("{x:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{ColType, CoverageStatus};

    #[test]
    fn verifier_catches_hallucinated_number_and_accepts_utf8_names() {
        let mut ev = TurnEvidence::default();
        ev.record_result(&ColumnarResult {
            columns: vec!["away_runs".into(), "home_runs".into(), "wp".into(), "att".into()],
            col_types: vec![ColType::Int, ColType::Int, ColType::Text, ColType::Int],
            rows: vec![vec![
                CellValue::Int(2),
                CellValue::Int(3),
                CellValue::Text("José Soriano".into()),
                CellValue::Int(31960),
            ]],
            truncated: false,
            warnings: vec![],
            error_message: None,
            recovery_hints: vec![],
            provenance_id: "sql#1".into(),
            status: CoverageStatus::Complete,
            elapsed_ms: 4,
            provider: "duckdb".into(),
            verified_label: "pending".into(),
        });

        let ok = ev.verify_draft("Facts: away_runs=2; home_runs=3; winning_pitcher=Jos\\u00e9 Soriano; attendance=31960");
        assert_eq!(ok, VerifyResult::Pass);

        let bad = ev.verify_draft("Facts: away_runs=2; home_runs=5; winning_pitcher=José Soriano; attendance=31960");
        assert!(matches!(bad, VerifyResult::Mismatch { .. }), "{bad:?}");

        let mut ev2 = TurnEvidence::default();
        ev2.record_result(&ColumnarResult {
            columns: vec!["losing_pitcher".into()],
            col_types: vec![ColType::Text],
            rows: vec![vec![CellValue::Text("Davis Daniel".into())]],
            truncated: false,
            warnings: vec![],
            error_message: None,
            recovery_hints: vec![],
            provenance_id: "sql#2".into(),
            status: CoverageStatus::Complete,
            elapsed_ms: 2,
            provider: "duckdb".into(),
            verified_label: "pending".into(),
        });
        let rev = ev2.verify_draft("Facts: losing_pitcher=Daniel Davis");
        assert!(matches!(rev, VerifyResult::Mismatch { .. }), "reversed name must trigger mismatch: {rev:?}");

        let mut ev3 = TurnEvidence::default();
        ev3.record_result(&ColumnarResult {
            columns: vec!["fact".into()],
            col_types: vec![ColType::Text],
            rows: vec![vec![CellValue::Text(
                "Lawrence Butler, 2024 MLB regular season batting: 125 G, 18 SB.".into(),
            )]],
            truncated: false,
            warnings: vec![],
            error_message: None,
            recovery_hints: vec![],
            provenance_id: "rag#0".into(),
            status: CoverageStatus::Complete,
            elapsed_ms: 2,
            provider: "engram_v2".into(),
            verified_label: "grounded".into(),
        });
        assert_eq!(ev3.verify_draft("Answer: 18"), VerifyResult::Pass);
    }
}
