//! Direct-to-buffer `EmitCodec` supporting XML-framed TOON, TSV, YAML, and JSON.
//! Emits raw UTF-8 (never `\uXXXX` escaping) and attaches the Freehand-style TDP Meter header.

use crate::frame::{CellValue, ColumnarResult, CoverageStatus, LatencyBudget, WireFormat};
use std::fmt::Write;

/// Stream `ColumnarResult` directly into a single pre-allocated output string.
pub fn emit_to_string(res: &ColumnarResult, fmt: WireFormat, budget: LatencyBudget) -> String {
    let est = 192 + res.columns.len() * 16 + res.rows.len() * res.columns.len().max(1) * 18;
    let mut out = String::with_capacity(est);
    emit_into(res, fmt, budget, &mut out);
    out
}

pub fn emit_into(res: &ColumnarResult, fmt: WireFormat, budget: LatencyBudget, out: &mut String) {
    match fmt {
        WireFormat::Toon => emit_toon(res, budget, out),
        WireFormat::Tsv => emit_tsv(res, budget, out),
        WireFormat::Yaml => emit_yaml(res, budget, out),
        WireFormat::Json => emit_json(res, budget, out),
    }
}

fn write_meter_open(res: &ColumnarResult, budget: LatencyBudget, truncated: bool, shown_rows: usize, out: &mut String) {
    let _ = write!(
        out,
        "<tdp id=\"{}\" status=\"{}\" provider=\"{}\" rows=\"{}\" ms=\"{}\" budget=\"{}/{}\" verified=\"{}\"",
        escape_xml_attr(&res.provenance_id),
        res.status.as_str(),
        escape_xml_attr(&res.provider),
        shown_rows,
        res.elapsed_ms,
        budget.step,
        budget.max_steps,
        escape_xml_attr(&res.verified_label),
    );
    if res.truncated || truncated {
        out.push_str(" truncated=\"true\"");
    }
    out.push_str(">\n");
}

fn emit_diagnostics(res: &ColumnarResult, out: &mut String) {
    if let Some(err) = &res.error_message {
        let _ = writeln!(out, "error: {err}");
    }
    if !res.warnings.is_empty() {
        out.push_str("warnings:\n");
        for w in &res.warnings {
            let _ = writeln!(out, "  - {w}");
        }
    }
    if !res.recovery_hints.is_empty() {
        out.push_str("hints:\n");
        for h in &res.recovery_hints {
            let _ = writeln!(out, "  - {h}");
        }
    }
}

fn emit_toon(res: &ColumnarResult, budget: LatencyBudget, out: &mut String) {
    let cap = if budget.max_bytes == 0 { usize::MAX } else { budget.max_bytes };
    let mut rows_buf = String::new();
    let mut shown = 0usize;
    let mut byte_trunc = false;
    if res.status != CoverageStatus::Error && !res.columns.is_empty() {
        for row in &res.rows {
            let before = rows_buf.len();
            for (i, cell) in row.iter().enumerate() {
                if i > 0 {
                    rows_buf.push(',');
                }
                push_toon_cell(cell, &mut rows_buf);
            }
            rows_buf.push('\n');
            if shown > 0 && rows_buf.len() + 256 > cap {
                rows_buf.truncate(before);
                byte_trunc = true;
                break;
            }
            shown += 1;
        }
    }
    write_meter_open(res, budget, byte_trunc, shown, out);
    emit_diagnostics(res, out);
    if res.status != CoverageStatus::Error && !res.columns.is_empty() {
        let _ = write!(out, "rows[{}]{{{}}}:\n", shown, res.columns.join(","));
        out.push_str(&rows_buf);
        if byte_trunc {
            let _ = writeln!(out, "... [truncated to {} bytes; refine WHERE/LIMIT]", cap);
        }
    }
    out.push_str("</tdp>");
}

fn emit_tsv(res: &ColumnarResult, budget: LatencyBudget, out: &mut String) {
    let cap = if budget.max_bytes == 0 { usize::MAX } else { budget.max_bytes };
    let mut rows_buf = String::new();
    let mut shown = 0usize;
    let mut byte_trunc = false;
    if res.status != CoverageStatus::Error && !res.columns.is_empty() {
        rows_buf.push_str(&res.columns.join("\t"));
        rows_buf.push('\n');
        for row in &res.rows {
            let before = rows_buf.len();
            for (i, cell) in row.iter().enumerate() {
                if i > 0 {
                    rows_buf.push('\t');
                }
                let s = cell.as_display_str();
                for ch in s.chars() {
                    match ch {
                        '\t' | '\n' | '\r' => rows_buf.push(' '),
                        _ => rows_buf.push(ch),
                    }
                }
            }
            rows_buf.push('\n');
            if shown > 0 && rows_buf.len() + 256 > cap {
                rows_buf.truncate(before);
                byte_trunc = true;
                break;
            }
            shown += 1;
        }
    }
    write_meter_open(res, budget, byte_trunc, shown, out);
    emit_diagnostics(res, out);
    if res.status != CoverageStatus::Error && !res.columns.is_empty() {
        out.push_str(&rows_buf);
        if byte_trunc {
            let _ = writeln!(out, "... [truncated to {} bytes; refine WHERE/LIMIT]", cap);
        }
    }
    out.push_str("</tdp>");
}

fn emit_yaml(res: &ColumnarResult, budget: LatencyBudget, out: &mut String) {
    let cap = if budget.max_bytes == 0 { usize::MAX } else { budget.max_bytes };
    let mut rows_buf = String::new();
    let mut shown = 0usize;
    let mut byte_trunc = false;
    if res.status != CoverageStatus::Error && !res.columns.is_empty() {
        rows_buf.push_str("rows:\n");
        for row in &res.rows {
            let before = rows_buf.len();
            for (i, (col, cell)) in res.columns.iter().zip(row.iter()).enumerate() {
                let prefix = if i == 0 { "  - " } else { "    " };
                let s = cell.as_display_str();
                if s.contains([':', '\n', '#']) || s.is_empty() {
                    let _ = writeln!(rows_buf, "{prefix}{col}: {:?}", s);
                } else {
                    let _ = writeln!(rows_buf, "{prefix}{col}: {s}");
                }
            }
            if shown > 0 && rows_buf.len() + 256 > cap {
                rows_buf.truncate(before);
                byte_trunc = true;
                break;
            }
            shown += 1;
        }
    }
    write_meter_open(res, budget, byte_trunc, shown, out);
    emit_diagnostics(res, out);
    if res.status != CoverageStatus::Error && !res.columns.is_empty() {
        out.push_str(&rows_buf);
        if byte_trunc {
            let _ = writeln!(out, "# truncated to {} bytes; refine WHERE/LIMIT", cap);
        }
    }
    out.push_str("</tdp>");
}

fn emit_json(res: &ColumnarResult, budget: LatencyBudget, out: &mut String) {
    let cap = if budget.max_bytes == 0 { usize::MAX } else { budget.max_bytes };
    let mut rows_json = Vec::with_capacity(res.rows.len());
    let mut approx_bytes = 256usize;
    let mut byte_trunc = false;
    for row in &res.rows {
        let mut obj = serde_json::Map::with_capacity(res.columns.len());
        let mut row_bytes = 4usize;
        for (col, cell) in res.columns.iter().zip(row.iter()) {
            let v = match cell {
                CellValue::Null => serde_json::Value::Null,
                CellValue::Bool(b) => serde_json::Value::Bool(*b),
                CellValue::Int(i) => serde_json::Value::Number((*i).into()),
                CellValue::Float(f) => serde_json::Number::from_f64(*f)
                    .map(serde_json::Value::Number)
                    .unwrap_or(serde_json::Value::Null),
                CellValue::Text(s) => {
                    row_bytes += s.len();
                    serde_json::Value::String(s.clone())
                }
            };
            row_bytes += col.len() + 6;
            obj.insert(col.clone(), v);
        }
        if !rows_json.is_empty() && approx_bytes + row_bytes > cap {
            byte_trunc = true;
            break;
        }
        approx_bytes += row_bytes;
        rows_json.push(serde_json::Value::Object(obj));
    }
    let payload = serde_json::json!({
        "id": res.provenance_id,
        "status": res.status.as_str(),
        "provider": res.provider,
        "ms": res.elapsed_ms,
        "budget": format!("{}/{}", budget.step, budget.max_steps),
        "verified": res.verified_label,
        "truncated": res.truncated || byte_trunc,
        "warnings": res.warnings,
        "error": res.error_message,
        "hints": res.recovery_hints,
        "rows": rows_json,
    });
    out.push_str(&payload.to_string());
}

fn push_toon_cell(cell: &CellValue, out: &mut String) {
    match cell {
        CellValue::Null => {}
        CellValue::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
        }
        CellValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        CellValue::Float(f) => {
            if f.fract().abs() < 1e-12 {
                let _ = write!(out, "{:.0}", f);
            } else {
                let s = format!("{:.6}", f);
                out.push_str(s.trim_end_matches('0').trim_end_matches('.'));
            }
        }
        CellValue::Text(s) => {
            if s.contains([',', '\n', '\r', '"']) {
                out.push('"');
                for ch in s.chars() {
                    if ch == '"' {
                        out.push_str("\"\"");
                    } else if ch == '\n' || ch == '\r' {
                        out.push(' ');
                    } else {
                        out.push(ch);
                    }
                }
                out.push('"');
            } else {
                out.push_str(s);
            }
        }
    }
}

fn escape_xml_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::ColType;

    #[test]
    fn toon_keeps_raw_utf8_and_saves_tokens_vs_json() {
        let mut rows = Vec::new();
        for i in 0..20 {
            rows.push(vec![
                CellValue::Text("2024-06-05".into()),
                CellValue::Text("San Diego Padres".into()),
                CellValue::Text("Los Angeles Angels".into()),
                CellValue::Int(2),
                CellValue::Int(3 + (i % 2)),
                CellValue::Text("José Soriano".into()),
                CellValue::Text("Dylan Cease".into()),
                CellValue::Int(31960),
            ]);
        }
        let res = ColumnarResult {
            columns: vec![
                "official_date".into(),
                "away_team".into(),
                "home_team".into(),
                "away_runs".into(),
                "home_runs".into(),
                "winning_pitcher".into(),
                "losing_pitcher".into(),
                "attendance".into(),
            ],
            col_types: vec![ColType::Text; 8],
            rows,
            truncated: false,
            warnings: vec![],
            error_message: None,
            recovery_hints: vec![],
            provenance_id: "sql#1".into(),
            status: CoverageStatus::Complete,
            elapsed_ms: 8,
            provider: "duckdb".into(),
            verified_label: "pending".into(),
        };
        let toon = emit_to_string(&res, WireFormat::Toon, LatencyBudget::default());
        let json = emit_to_string(&res, WireFormat::Json, LatencyBudget::default());
        assert!(toon.contains("José Soriano"), "raw UTF-8 preserved: {toon}");
        assert!(!toon.contains("\\u00e9"));
        assert!(toon.contains("rows[20]{official_date,away_team,home_team,away_runs,home_runs,winning_pitcher,losing_pitcher,attendance}:"));
        assert!(
            toon.len() * 100 <= json.len() * 55,
            "expected >=45% size reduction: toon={} json={}",
            toon.len(),
            json.len()
        );

        let tight = LatencyBudget { max_bytes: 700, ..LatencyBudget::default() };
        let trunc = emit_to_string(&res, WireFormat::Toon, tight);
        assert!(trunc.contains("truncated=\"true\""), "{trunc}");
        assert!(trunc.len() <= 820, "expected hard byte cap near 700: {}", trunc.len());
    }
}
