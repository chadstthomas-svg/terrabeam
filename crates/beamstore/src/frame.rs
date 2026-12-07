//! Zero-copy canonical TDP frames and columnar result envelopes.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TdpOp {
    Sql,
    Lookup,
    Compare,
    Aggregate,
    Rule,
    Schema,
    Resolve,
}

impl TdpOp {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "sql" | "query" => Self::Sql,
            "lookup" | "rag" => Self::Lookup,
            "compare" => Self::Compare,
            "aggregate" | "agg" => Self::Aggregate,
            "rule" | "rules" => Self::Rule,
            "schema" | "tables" => Self::Schema,
            "resolve" | "alias" => Self::Resolve,
            _ => Self::Sql,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sql => "sql",
            Self::Lookup => "lookup",
            Self::Compare => "compare",
            Self::Aggregate => "aggregate",
            Self::Rule => "rule",
            Self::Schema => "schema",
            Self::Resolve => "resolve",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireFormat {
    #[default]
    Toon,
    Tsv,
    Yaml,
    Json,
}

impl WireFormat {
    pub fn from_header(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "toon" => Some(Self::Toon),
            "tsv" => Some(Self::Tsv),
            "yaml" | "yml" => Some(Self::Yaml),
            "json" => Some(Self::Json),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Toon => "toon",
            Self::Tsv => "tsv",
            Self::Yaml => "yaml",
            Self::Json => "json",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageStatus {
    Complete,
    PartialTopK,
    Empty,
    Error,
}

impl CoverageStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::PartialTopK => "partial_topk",
            Self::Empty => "empty",
            Self::Error => "error",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyBudget {
    pub timeout_ms: u64,
    pub max_rows: usize,
    pub max_bytes: usize,
    pub step: usize,
    pub max_steps: usize,
}

impl Default for LatencyBudget {
    fn default() -> Self {
        Self {
            timeout_ms: 30_000,
            max_rows: 200,
            max_bytes: 6_000,
            step: 1,
            max_steps: 6,
        }
    }
}

/// Zero-copy borrowed canonical request frame produced by `IngestCodec`.
#[derive(Clone, Debug)]
pub struct TdpFrame<'a> {
    pub op: TdpOp,
    pub payload: Cow<'a, [u8]>,
    pub entity_hint: Option<Cow<'a, str>>,
    pub source_fmt: WireFormat,
    pub target_fmt: WireFormat,
    pub budget: LatencyBudget,
    pub request_id: &'a str,
}

impl<'a> TdpFrame<'a> {
    pub fn payload_str(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(self.payload.as_ref())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColType {
    Int,
    Float,
    Bool,
    Text,
    Null,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CellValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl CellValue {
    pub fn as_display_str(&self) -> String {
        match self {
            Self::Null => String::new(),
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => {
                if (f.fract()).abs() < 1e-12 {
                    format!("{:.0}", f)
                } else {
                    let s = format!("{:.6}", f);
                    s.trim_end_matches('0').trim_end_matches('.').to_string()
                }
            }
            Self::Text(s) => s.clone(),
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            Self::Text(s) => s.trim().parse::<f64>().ok(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnarResult {
    pub columns: Vec<String>,
    pub col_types: Vec<ColType>,
    pub rows: Vec<Vec<CellValue>>,
    pub truncated: bool,
    pub warnings: Vec<String>,
    pub error_message: Option<String>,
    pub recovery_hints: Vec<String>,
    pub provenance_id: String,
    pub status: CoverageStatus,
    pub elapsed_ms: u64,
    pub provider: String,
    pub verified_label: String,
}

impl ColumnarResult {
    pub fn empty(provenance_id: impl Into<String>, provider: impl Into<String>, elapsed_ms: u64) -> Self {
        Self {
            columns: vec![],
            col_types: vec![],
            rows: vec![],
            truncated: false,
            warnings: vec![],
            error_message: None,
            recovery_hints: vec![],
            provenance_id: provenance_id.into(),
            status: CoverageStatus::Empty,
            elapsed_ms,
            provider: provider.into(),
            verified_label: "pending".into(),
        }
    }

    pub fn error(
        provenance_id: impl Into<String>,
        provider: impl Into<String>,
        elapsed_ms: u64,
        msg: impl Into<String>,
    ) -> Self {
        Self {
            columns: vec![],
            col_types: vec![],
            rows: vec![],
            truncated: false,
            warnings: vec![],
            error_message: Some(msg.into()),
            recovery_hints: vec![],
            provenance_id: provenance_id.into(),
            status: CoverageStatus::Error,
            elapsed_ms,
            provider: provider.into(),
            verified_label: "error".into(),
        }
    }
}
