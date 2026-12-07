//! Lightweight online Self-RL contextual bandit and verified reflexion cache (`policy.json`).

use crate::frame::WireFormat;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ArmStats {
    pub pulls: u64,
    pub total_reward: f64,
}

impl ArmStats {
    pub fn mean(&self) -> f64 {
        if self.pulls == 0 {
            0.0
        } else {
            self.total_reward / self.pulls as f64
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PolicyState {
    /// key: "model|op|provider_or_format" -> ArmStats
    pub arms: HashMap<String, ArmStats>,
    /// Verified reflexion mappings: "table.col|raw_val" -> "canonical_val"
    pub reflexion: HashMap<String, String>,
}

pub struct BanditStore {
    path: Option<PathBuf>,
    state: PolicyState,
}

impl BanditStore {
    pub fn open(dir: Option<&Path>) -> Self {
        let path = dir.map(|d| d.join("policy.json"));
        let state = path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Self { path, state }
    }

    pub fn record_reward(&mut self, model: &str, op: &str, arm: &str, reward: f64) {
        let key = format!("{model}|{op}|{arm}");
        let entry = self.state.arms.entry(key).or_default();
        entry.pulls += 1;
        entry.total_reward += reward;
    }

    pub fn best_format(&self, model: &str, op: &str, default: WireFormat) -> WireFormat {
        let candidates = [WireFormat::Toon, WireFormat::Tsv, WireFormat::Yaml, WireFormat::Json];
        let mut best = (default, f64::NEG_INFINITY);
        for fmt in candidates {
            let key = format!("{model}|{op}|fmt:{}", fmt.as_str());
            if let Some(st) = self.state.arms.get(&key) {
                if st.pulls >= 3 && st.mean() > best.1 {
                    best = (fmt, st.mean());
                }
            }
        }
        best.0
    }

    pub fn record_reflexion(&mut self, scope: &str, raw: &str, canonical: &str) {
        let key = format!("{}|{}", scope.to_ascii_lowercase(), raw.trim().to_ascii_lowercase());
        self.state.reflexion.insert(key, canonical.to_string());
    }

    pub fn lookup_reflexion(&self, scope: &str, raw: &str) -> Option<&str> {
        let key = format!("{}|{}", scope.to_ascii_lowercase(), raw.trim().to_ascii_lowercase());
        self.state.reflexion.get(&key).map(String::as_str)
    }

    pub fn save(&self) {
        let Some(p) = &self.path else { return };
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.state) {
            let _ = std::fs::write(p, json);
        }
    }
}
