//! Declarative `manifest.toml` semantic contract, Entity/Alias index, and anti-pattern SQL linter.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CatalogManifest {
    #[serde(default)]
    pub meta: CatalogMeta,
    #[serde(default)]
    pub tables: Vec<TableSpec>,
    #[serde(default)]
    pub views: Vec<ViewSpec>,
    #[serde(default)]
    pub aliases: Vec<AliasSpec>,
    #[serde(default)]
    pub antipatterns: Vec<AntiPatternSpec>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CatalogMeta {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub db_dir: String,
    #[serde(default)]
    pub db_dir_env: String,
    #[serde(default)]
    pub prompt_notes: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableSpec {
    pub name: String,
    pub parquet_glob: String,
    #[serde(default)]
    pub distinct_key: Option<String>,
    #[serde(default)]
    pub date_format: Option<String>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub union_by_name: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ViewSpec {
    pub name: String,
    pub sql: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub key_columns: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AliasSpec {
    pub namespace: String,
    pub from: String,
    pub to: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AntiPatternSpec {
    pub id: String,
    /// Table name substring that triggers this rule (lowercase).
    pub table_match: String,
    /// SQL substring / token condition (lowercase).
    pub pattern: String,
    #[serde(default)]
    pub unless_contains: String,
    pub warning: String,
}

#[derive(Clone, Debug)]
pub struct EntityIndex {
    /// namespace -> (folded_from -> (canonical_to, original_from))
    by_ns: HashMap<String, HashMap<String, Vec<String>>>,
    /// global folded_from -> vec<(namespace, canonical_to)>
    global: HashMap<String, Vec<(String, String)>>,
}

impl EntityIndex {
    pub fn from_aliases(aliases: &[AliasSpec]) -> Self {
        let mut by_ns: HashMap<String, HashMap<String, Vec<String>>> = HashMap::new();
        let mut global: HashMap<String, Vec<(String, String)>> = HashMap::new();
        for a in aliases {
            let kf = fold_ascii(&a.from);
            let kt = fold_ascii(&a.to);
            by_ns
                .entry(a.namespace.clone())
                .or_default()
                .entry(kf.clone())
                .or_default()
                .push(a.to.clone());
            // Also index reverse alias when unique/helpful for bidirectional lookup.
            by_ns
                .entry(a.namespace.clone())
                .or_default()
                .entry(kt.clone())
                .or_default()
                .push(a.from.clone());
            global
                .entry(kf)
                .or_default()
                .push((a.namespace.clone(), a.to.clone()));
        }
        for m in by_ns.values_mut() {
            for v in m.values_mut() {
                v.sort();
                v.dedup();
            }
        }
        Self { by_ns, global }
    }

    pub fn resolve(&self, query: &str) -> Vec<(String, String)> {
        let key = fold_ascii(query);
        let mut out = Vec::new();
        if let Some(hits) = self.global.get(&key) {
            out.extend(hits.iter().cloned());
        }
        if out.is_empty() {
            for (k, hits) in &self.global {
                if k.contains(&key) || (!key.is_empty() && key.contains(k)) {
                    out.extend(hits.iter().cloned());
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    pub fn resolve_in_namespace(&self, ns: &str, value: &str) -> Vec<String> {
        let key = fold_ascii(value);
        self.by_ns
            .get(ns)
            .and_then(|m| m.get(&key))
            .cloned()
            .unwrap_or_default()
    }
}

#[derive(Clone, Debug)]
pub struct SemanticCatalog {
    pub manifest: CatalogManifest,
    pub db_dir: PathBuf,
    pub entities: EntityIndex,
    pub distinct_keys: HashMap<String, String>,
}

impl SemanticCatalog {
    pub fn load(manifest_path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(manifest_path)
            .map_err(|e| format!("read manifest {}: {e}", manifest_path.display()))?;
        let manifest: CatalogManifest =
            toml::from_str(&raw).map_err(|e| format!("parse manifest {}: {e}", manifest_path.display()))?;
        let db_dir = resolve_db_dir(&manifest.meta, manifest_path);
        let entities = EntityIndex::from_aliases(&manifest.aliases);
        let mut distinct_keys = HashMap::new();
        for t in &manifest.tables {
            if let Some(dk) = &t.distinct_key {
                distinct_keys.insert(t.name.to_ascii_lowercase(), dk.clone());
            }
        }
        Ok(Self {
            manifest,
            db_dir,
            entities,
            distinct_keys,
        })
    }

    /// Pre-execution SQL lint returning deterministic warnings before/alongside execution.
    pub fn lint_sql(&self, sql: &str) -> Vec<String> {
        let lower = sql.to_ascii_lowercase();
        let mut warnings = Vec::new();
        let mut seen = HashSet::new();

        for rule in &self.manifest.antipatterns {
            let tm = rule.table_match.to_ascii_lowercase();
            let pat = rule.pattern.to_ascii_lowercase();
            let unless = rule.unless_contains.to_ascii_lowercase();
            if (tm.is_empty() || lower.contains(&tm))
                && (pat.is_empty() || lower.contains(&pat))
                && (unless.is_empty() || !lower.contains(&unless))
                && seen.insert(rule.id.clone())
            {
                warnings.push(rule.warning.clone());
            }
        }

        // Built-in distinct_key COUNT(*) guard
        if lower.contains("count(*)") && !lower.contains("distinct") {
            for (tbl, dk) in &self.distinct_keys {
                if mentions_ident(&lower, tbl) {
                    let msg = format!(
                        "Table '{tbl}' may contain duplicate/postponed rows; prefer COUNT(DISTINCT {dk}) or canonical view."
                    );
                    if seen.insert(format!("dk:{tbl}")) {
                        warnings.push(msg);
                    }
                }
            }
        }

        // Built-in MLBAM team code check on Retrosheet tables
        if lower.contains("retro_") {
            for lit in extract_single_quoted_literals(sql) {
                let hits = self.entities.resolve_in_namespace("mlbam_to_retro_team", &lit);
                if !hits.is_empty() {
                    warnings.push(format!(
                        "Retrosheet tables use historic codes; '{lit}' maps to '{}'.",
                        hits.join("', '")
                    ));
                }
            }
        }

        warnings
    }

    /// Freehand-style ~200-word compact semantic contract summary for the LLM.
    pub fn compact_prompt_summary(&self) -> String {
        let mut out = String::new();
        if !self.manifest.meta.prompt_notes.is_empty() {
            out.push_str(self.manifest.meta.prompt_notes.trim());
            out.push('\n');
        }
        if !self.manifest.views.is_empty() {
            out.push_str("Canonical views (prefer these first):\n");
            for v in &self.manifest.views {
                let cols = if v.key_columns.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", v.key_columns.join(", "))
                };
                out.push_str(&format!("- {}{cols}: {}\n", v.name, v.description));
            }
        }
        if !self.manifest.tables.is_empty() {
            let names: Vec<&str> = self.manifest.tables.iter().map(|t| t.name.as_str()).collect();
            out.push_str(&format!("Base tables: {}\n", names.join(", ")));
        }
        out
    }

    pub fn extract_table_candidates(&self, sql: &str) -> Vec<String> {
        let lower = sql.to_ascii_lowercase();
        let mut out = Vec::new();
        for v in &self.manifest.views {
            if mentions_ident(&lower, &v.name.to_ascii_lowercase()) {
                out.push(v.name.clone());
            }
        }
        for t in &self.manifest.tables {
            if mentions_ident(&lower, &t.name.to_ascii_lowercase()) {
                out.push(t.name.clone());
            }
        }
        out
    }
}

fn resolve_db_dir(meta: &CatalogMeta, manifest_path: &Path) -> PathBuf {
    if !meta.db_dir_env.is_empty() {
        if let Ok(val) = std::env::var(&meta.db_dir_env) {
            if !val.trim().is_empty() {
                return PathBuf::from(val);
            }
        }
    }
    if !meta.db_dir.is_empty() {
        let p = PathBuf::from(&meta.db_dir);
        if p.is_relative() {
            if let Some(parent) = manifest_path.parent() {
                return parent.join(p);
            }
        }
        return p;
    }
    manifest_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
}

/// Case- and accent-fold UTF-8 strings (e.g. "José Soriano" -> "jose soriano").
pub fn fold_ascii(s: &str) -> String {
    s.nfkd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn mentions_ident(lower_sql: &str, ident_lower: &str) -> bool {
    let bytes = lower_sql.as_bytes();
    let pat = ident_lower.as_bytes();
    if pat.is_empty() || bytes.len() < pat.len() {
        return false;
    }
    let mut i = 0;
    while let Some(pos) = lower_sql[i..].find(ident_lower) {
        let start = i + pos;
        let end = start + pat.len();
        let prev_ok = start == 0 || !is_ident_char(bytes[start - 1]);
        let next_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if prev_ok && next_ok {
            return true;
        }
        i = start + 1;
    }
    false
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub fn extract_single_quoted_literals(sql: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = sql.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            let mut lit = String::new();
            while let Some(c2) = chars.next() {
                if c2 == '\'' {
                    if chars.peek() == Some(&'\'') {
                        chars.next();
                        lit.push('\'');
                    } else {
                        break;
                    }
                } else {
                    lit.push(c2);
                }
            }
            if !lit.is_empty() {
                out.push(lit);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_accents_and_resolves_team_aliases() {
        assert_eq!(fold_ascii("José Soriano"), "jose soriano");
        assert_eq!(fold_ascii("Arráez"), "arraez");
        let idx = EntityIndex::from_aliases(&[AliasSpec {
            namespace: "mlbam_to_retro_team".into(),
            from: "NYM".into(),
            to: "NYN".into(),
        }]);
        assert_eq!(idx.resolve_in_namespace("mlbam_to_retro_team", "NYM"), vec!["NYN"]);
    }
}
