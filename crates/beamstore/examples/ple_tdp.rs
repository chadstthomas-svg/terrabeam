//! Emit reconciled rows as a complete TDP JSON frame. Decimal strings stay exact.
use beamstore::{
    frame::{CellValue, ColType, ColumnarResult, CoverageStatus, LatencyBudget, WireFormat},
    wire::emit_to_string,
};
use serde::Deserialize;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Line {
    row_id: String,
    status: String,
    amount: Option<String>,
    booked_amount: Option<String>,
    unit: String,
}

fn encode(input: &[u8]) -> Result<String, &'static str> {
    let lines: Vec<Line> = serde_json::from_slice(input).map_err(|_| "invalid pricing rows")?;
    if lines.is_empty() || lines.len() > 200 {
        return Err("expected 1-200 rows");
    }
    let mut table = ColumnarResult::empty("reconciliation", "ple_evidence", 0);
    table.columns = ["row_id", "status", "amount", "unit", "booked_amount"]
        .map(String::from)
        .to_vec();
    table.col_types = vec![ColType::Text; 5];
    table.status = CoverageStatus::Complete;
    table.verified_label = "model-supplied inputs".into();
    for line in lines {
        table.rows.push(vec![
            CellValue::Text(line.row_id),
            CellValue::Text(line.status),
            line.amount.map_or(CellValue::Null, CellValue::Text),
            CellValue::Text(line.unit),
            line.booked_amount.map_or(CellValue::Null, CellValue::Text),
        ]);
    }
    let json = emit_to_string(
        &table,
        WireFormat::Json,
        LatencyBudget {
            max_bytes: 0,
            ..Default::default()
        },
    );
    if json.len() > 6000 {
        return Err("use fewer rows; frame exceeds 6000 bytes");
    }
    Ok(json)
}
fn main() -> Result<(), &'static str> {
    let mut input = Vec::new();
    io::stdin()
        .take(65537)
        .read_to_end(&mut input)
        .map_err(|_| "read error")?;
    if input.len() > 65536 {
        return Err("input too large");
    }
    println!("{}", encode(&input)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retains_precision_and_nulls() {
        let result=encode(br#"[{"row_id":"1","status":"fixed","amount":"123.400","unit":"USD"},{"row_id":"2","status":"exception","amount":null,"unit":"USD"}]"#).unwrap();
        let v: serde_json::Value = serde_json::from_str(&result).unwrap();
        assert_eq!(v["rows"][0]["amount"], "123.400");
        assert!(v["rows"][1]["amount"].is_null());
        assert_eq!(v["truncated"], false);
    }
    #[test]
    fn never_returns_a_partial_total() {
        let line = serde_json::json!({"row_id":"x".repeat(6000),"status":"fixed","amount":"1","unit":"USD"});
        assert!(encode(serde_json::json!([line]).to_string().as_bytes()).is_err());
    }
}
