//! Typed Evidence RAG v2 (`engram_v2` provider) + Rust-side arithmetic/comparison
//! + 0-turn Speculative Pre-Execution helper.

#[cfg(feature = "engram-v2")]
use crate::catalog::fold_ascii;
#[cfg(feature = "engram-v2")]
use crate::frame::{CellValue, ColType, ColumnarResult, CoverageStatus, LatencyBudget, TdpFrame, TdpOp, WireFormat};
#[cfg(feature = "engram-v2")]
use crate::pipeline::TdpProvider;
#[cfg(feature = "engram-v2")]
use crate::verify::TurnEvidence;
#[cfg(feature = "engram-v2")]
use crate::wire;
#[cfg(feature = "engram-v2")]
use std::collections::BTreeMap;
#[cfg(feature = "engram-v2")]
use std::sync::Arc;
#[cfg(feature = "engram-v2")]
use std::time::Instant;

#[cfg(feature = "engram-v2")]
pub struct TypedRagProvider {
    pub eg: Arc<engram::Engram>,
    pub tables: Vec<String>,
    pub k: usize,
}

#[cfg(feature = "engram-v2")]
impl TypedRagProvider {
    pub fn new(eg: Arc<engram::Engram>, tables: Vec<String>, k: usize) -> Self {
        Self { eg, tables, k }
    }

    pub fn retrieve_columnar(&self, query: &str, provenance_id: &str) -> Result<ColumnarResult, String> {
        let t0 = Instant::now();
        let t_refs: Vec<&str> = self.tables.iter().map(String::as_str).collect();
        let res = self
            .eg
            .retrieve_v2(query, self.k, &t_refs)
            .map_err(|e| format!("engram_v2 retrieve: {e:#}"))?;
        let ms = t0.elapsed().as_millis() as u64;
        Ok(build_columnar_from_v2(res, provenance_id, ms))
    }
}

#[cfg(feature = "engram-v2")]
impl TdpProvider for TypedRagProvider {
    fn id(&self) -> &str {
        "engram_v2"
    }

    fn supports(&self, frame: &TdpFrame<'_>) -> bool {
        matches!(
            frame.op,
            TdpOp::Lookup | TdpOp::Compare | TdpOp::Aggregate | TdpOp::Rule
        )
    }

    fn execute(&self, frame: &TdpFrame<'_>) -> Result<ColumnarResult, String> {
        let q = frame.payload_str();
        self.retrieve_columnar(&q, frame.request_id)
    }
}

#[cfg(feature = "engram-v2")]
pub fn build_columnar_from_v2(
    v2: engram::RetrieveV2Result,
    provenance_id: &str,
    elapsed_ms: u64,
) -> ColumnarResult {
    let status = match v2.status {
        engram::CoverageStatus::Complete => CoverageStatus::Complete,
        engram::CoverageStatus::PartialTopK => CoverageStatus::PartialTopK,
        engram::CoverageStatus::Empty => CoverageStatus::Empty,
    };

    if v2.hits.is_empty() {
        let mut out = ColumnarResult::empty(provenance_id, "engram_v2", elapsed_ms);
        out.status = CoverageStatus::Empty;
        out.warnings.push(
            "No high-confidence faceted records matched; do not guess—state that the record was not found.".into(),
        );
        return out;
    }

    let mut warnings = Vec::new();
    if status == CoverageStatus::PartialTopK {
        warnings.push(
            "Retrieved set may be incomplete for full aggregation or missing some requested slots; abstain or use SQL if available.".into(),
        );
    }

    // Rust-side arithmetic & comparisons over structured JSON cards
    let computed_summary = compute_derived_evidence(&v2.plan, &v2.structured_cards);

    // Build compact columnar table from hits + structured cards
    let mut columns = vec!["table".to_string(), "title".to_string(), "fact".to_string()];
    let mut col_types = vec![ColType::Text, ColType::Text, ColType::Text];
    if computed_summary.is_some() {
        columns.push("computed_by_terrabeam".into());
        col_types.push(ColType::Text);
    }

    let mut rows = Vec::with_capacity(v2.hits.len() + usize::from(computed_summary.is_some()));
    if let Some(ref summary) = computed_summary {
        rows.push(vec![
            CellValue::Text("terrabeam_compute".into()),
            CellValue::Text("Verified Calculation".into()),
            CellValue::Text(summary.clone()),
            CellValue::Text(summary.clone()),
        ]);
        warnings.push(summary.clone());
    }

    for h in &v2.hits {
        let mut r = vec![
            CellValue::Text(h.table.clone()),
            CellValue::Text(h.passage.title.clone()),
            CellValue::Text(h.passage.text.clone()),
        ];
        if computed_summary.is_some() {
            r.push(CellValue::Null);
        }
        rows.push(r);
    }

    ColumnarResult {
        columns,
        col_types,
        rows,
        truncated: false,
        warnings,
        error_message: None,
        recovery_hints: vec![],
        provenance_id: provenance_id.to_string(),
        status,
        elapsed_ms,
        provider: "engram_v2".into(),
        verified_label: if computed_summary.is_some() { "computed".into() } else { "grounded".into() },
    }
}

/// Deterministic Rust-side multi-season sums and 2-entity comparisons over structured JSON cards.
#[cfg(feature = "engram-v2")]
pub fn compute_derived_evidence(
    plan: &engram::query_plan::QueryPlan,
    cards: &[serde_json::Value],
) -> Option<String> {
    if cards.is_empty() || plan.intent != engram::query_plan::QueryIntent::MultiHopCompare {
        return None;
    }
    let metric = plan.metric_hint.as_deref()?;

    // Case 1: Multi-season sum for one player (e.g., 1988 through 1992 HR)
    if plan.seasons.len() >= 2 && !plan.entities.is_empty() {
        let target_ent = fold_ascii(&plan.entities[0]);
        let mut by_season: BTreeMap<u16, i64> = BTreeMap::new();
        for c in cards {
            let ent = c
                .get("entity")
                .or_else(|| c.get("name"))
                .and_then(|x| x.as_str())
                .map(fold_ascii)
                .unwrap_or_default();
            if !ent.is_empty() && ent != target_ent && !ent.contains(&target_ent) && !target_ent.contains(&ent) {
                continue;
            }
            let season = c
                .get("season")
                .and_then(|x| x.as_u64().or_else(|| x.as_str().and_then(|s| s.parse().ok())))
                .map(|y| y as u16);
            if let (Some(y), Some(val)) = (season, extract_metric_i64(c, metric)) {
                if plan.seasons.contains(&y) {
                    by_season.insert(y, val);
                }
            }
        }
        if by_season.len() == plan.seasons.len() {
            let parts: Vec<String> = by_season.iter().map(|(y, v)| format!("{y} ({v})")).collect();
            let total: i64 = by_season.values().sum();
            return Some(format!(
                "Computed by terrabeam from retrieved facts ({metric} for {}): {} = {total}",
                plan.entities[0],
                parts.join(" + ")
            ));
        }
    }

    // Case 2: Compare 2+ entities in one season
    if plan.entities.len() >= 2 {
        let target_y = plan.seasons.first().copied();
        let mut vals: Vec<(String, i64)> = Vec::new();
        for want_ent in &plan.entities {
            let wf = fold_ascii(want_ent);
            let mut found: Option<i64> = None;
            for c in cards {
                let ent = c
                    .get("entity")
                    .or_else(|| c.get("name"))
                    .and_then(|x| x.as_str())
                    .map(fold_ascii)
                    .unwrap_or_default();
                let season_ok = target_y.is_none_or(|wy| {
                    c.get("season")
                        .and_then(|x| x.as_u64().or_else(|| x.as_str().and_then(|s| s.parse().ok())))
                        == Some(wy as u64)
                });
                if season_ok && (ent == wf || (!ent.is_empty() && (ent.contains(&wf) || wf.contains(&ent)))) {
                    if let Some(v) = extract_metric_i64(c, metric) {
                        found = Some(v);
                        break;
                    }
                }
            }
            if let Some(v) = found {
                vals.push((want_ent.clone(), v));
            }
        }
        if vals.len() >= 2 {
            vals.sort_by(|a, b| b.1.cmp(&a.1));
            let desc: Vec<String> = vals.iter().map(|(n, v)| format!("{n}: {v}")).collect();
            return Some(format!(
                "Computed comparison by terrabeam ({metric}): {} -> leader: {}",
                desc.join(" vs "),
                vals[0].0
            ));
        }
    }

    None
}

#[cfg(feature = "engram-v2")]
fn extract_metric_i64(card: &serde_json::Value, metric: &str) -> Option<i64> {
    let key = match metric {
        "p_hr" => "hr",
        "p_bb" => "bb",
        "p_so" => "so",
        other => other,
    };
    card.get(key)
        .and_then(|x| x.as_i64().or_else(|| x.as_str().and_then(|s| s.parse().ok())))
}

/// 0-Turn Speculative Pre-Execution Hook:
/// Runs `<15ms` (or within RAG budget) before LLM token 1.
/// Returns `Some((rendered_tdp_xml, status))` when ready to inject into the last user turn.
#[cfg(feature = "engram-v2")]
pub fn speculative_prefetch(
    provider: &TypedRagProvider,
    question: &str,
    auto_mode_only_complete: bool,
    fmt: WireFormat,
    budget: LatencyBudget,
    evidence: &mut TurnEvidence,
) -> Option<(String, CoverageStatus)> {
    let res = provider.retrieve_columnar(question, "rag#0").ok()?;
    if auto_mode_only_complete && res.status != CoverageStatus::Complete {
        return None;
    }
    evidence.record_result(&res);
    let rendered = wire::emit_to_string(&res, fmt, budget);
    Some((rendered, res.status))
}

#[cfg(test)]
#[cfg(feature = "engram-v2")]
mod tests {
    use super::*;
    use engram::query_plan::plan_query;
    use serde_json::json;

    #[test]
    fn computes_exact_multi_season_sum_and_two_entity_compare() {
        let p_sum = plan_query("How many regular-season home runs did Julio Franco hit in total from 1988 through 1990?");
        let cards_sum = vec![
            json!({"entity": "Julio Franco", "season": 1988, "hr": 10}),
            json!({"entity": "Julio Franco", "season": 1989, "hr": 13}),
            json!({"entity": "Julio Franco", "season": 1990, "hr": 11}),
        ];
        let out = compute_derived_evidence(&p_sum, &cards_sum).expect("computed sum");
        assert!(out.contains("= 34"), "{out}");

        let p_cmp = plan_query("In the 2024 MLB regular season, who had more runs batted in: Anthony Volpe or Carlos Santana?");
        let cards_cmp = vec![
            json!({"entity": "Anthony Volpe", "season": 2024, "rbi": 60}),
            json!({"entity": "Carlos Santana", "season": 2024, "rbi": 71}),
        ];
        let out_cmp = compute_derived_evidence(&p_cmp, &cards_cmp).expect("computed compare");
        assert!(out_cmp.contains("leader: Carlos Santana"), "{out_cmp}");
    }
}
