//! Trait-based `SqlBackend`, bundled DuckDB executor (`#[cfg(feature = "duckdb-backend")]`),
//! self-healing Binder/Conversion error recovery, zero-row diagnostic probing, and duplicate-query circuit breaker.

use crate::bandit::BanditStore;
use crate::catalog::{extract_single_quoted_literals, SemanticCatalog};
#[cfg(feature = "duckdb-backend")]
use crate::catalog::fold_ascii;
#[cfg(feature = "duckdb-backend")]
use crate::device::DeviceProfile;
use crate::frame::{CellValue, ColType, ColumnarResult, CoverageStatus, TdpFrame, TdpOp};
use crate::pipeline::TdpProvider;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct TableSchemaInfo {
    pub name: String,
    pub columns: Vec<(String, String)>,
    pub sample_row: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SqlError {
    pub message: String,
    pub is_binder_or_conversion: bool,
}

pub trait SqlBackend: Send + Sync {
    fn id(&self) -> &str;
    fn execute(&self, sql: &str, timeout_ms: u64, max_rows: usize) -> Result<ColumnarResult, SqlError>;
    fn table_schema(&self, table: &str) -> Option<TableSchemaInfo>;
    fn probe_column_values(&self, table: &str, col: &str, needle: &str, limit: usize) -> Vec<String>;
    fn list_relations(&self) -> Vec<String>;
}

/// Validates that model-submitted SQL is strictly read-only single-statement SELECT/WITH/DESCRIBE/SHOW.
pub fn validate_read_only_sql(sql: &str) -> Result<String, String> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err("SQL query is empty".into());
    }
    if trimmed.contains(';') {
        return Err("Multiple SQL statements are not allowed".into());
    }
    let first = trimmed
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(first.as_str(), "select" | "with" | "describe" | "show" | "explain") {
        return Err(format!("Only read-only SELECT/WITH/DESCRIBE/SHOW queries are allowed (got '{first}')"));
    }
    let lower = format!(" {} ", trimmed.to_ascii_lowercase());
    for forbidden in [
        " read_parquet(",
        " read_csv(",
        " read_json(",
        " parquet_scan(",
        " copy ",
        " attach ",
        " detach ",
        " install ",
        " load ",
        " pragma ",
        " export ",
        " import ",
    ] {
        if lower.contains(forbidden) {
            return Err(format!("Use catalog tables/views instead of '{}'", forbidden.trim()));
        }
    }
    Ok(trimmed.to_string())
}

pub fn normalize_sql_hash(sql: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let norm = sql.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    norm.hash(&mut h);
    h.finish()
}

/// Per-request circuit breaker preventing identical repeated failing SQL calls.
#[derive(Default)]
pub struct QueryCircuitBreaker {
    failed_hashes: HashSet<u64>,
}

impl QueryCircuitBreaker {
    pub fn check_and_record_fail(&mut self, sql: &str) -> bool {
        let h = normalize_sql_hash(sql);
        !self.failed_hashes.insert(h)
    }

    pub fn is_tripped(&self, sql: &str) -> bool {
        self.failed_hashes.contains(&normalize_sql_hash(sql))
    }
}

pub struct SemanticSqlProvider {
    pub backend: Arc<dyn SqlBackend>,
    pub catalog: Arc<SemanticCatalog>,
    pub bandit: Arc<Mutex<BanditStore>>,
    pub breakers: Mutex<HashMap<String, QueryCircuitBreaker>>,
}

impl SemanticSqlProvider {
    pub fn new(
        backend: Arc<dyn SqlBackend>,
        catalog: Arc<SemanticCatalog>,
        bandit: Arc<Mutex<BanditStore>>,
    ) -> Self {
        Self {
            backend,
            catalog,
            bandit,
            breakers: Mutex::new(HashMap::new()),
        }
    }

    fn execute_sql_frame(&self, frame: &TdpFrame<'_>) -> ColumnarResult {
        let t0 = Instant::now();
        let raw_sql = frame.payload_str();
        let sql = match validate_read_only_sql(&raw_sql) {
            Ok(s) => s,
            Err(e) => {
                let mut res = ColumnarResult::error(frame.request_id, self.backend.id(), t0.elapsed().as_millis() as u64, e);
                res.recovery_hints.push("Provide a valid single SELECT/WITH query over canonical views (run op='schema' to see views).".into());
                return res;
            }
        };

        // Circuit breaker check for duplicate failing SQL in the same request.
        {
            let guard = self.breakers.lock().unwrap();
            if guard.get(frame.request_id).is_some_and(|b| b.is_tripped(&sql)) {
                let mut res = ColumnarResult::error(
                    frame.request_id,
                    self.backend.id(),
                    t0.elapsed().as_millis() as u64,
                    "Duplicate failing SQL blocked by circuit breaker; modify columns/filters before retrying.",
                );
                self.attach_schema_hints(&sql, &mut res.recovery_hints);
                return res;
            }
        }

        let lint_warnings = self.catalog.lint_sql(&sql);
        match self.backend.execute(&sql, frame.budget.timeout_ms, frame.budget.max_rows) {
            Ok(mut res) => {
                res.provenance_id = frame.request_id.to_string();
                res.warnings.extend(lint_warnings);
                if res.rows.is_empty() {
                    res.status = CoverageStatus::Empty;
                    self.attach_zero_row_hints(&sql, &mut res.recovery_hints);
                    let mut guard = self.breakers.lock().unwrap();
                    guard.entry(frame.request_id.to_string()).or_default().check_and_record_fail(&sql);
                } else {
                    res.status = CoverageStatus::Complete;
                }
                res
            }
            Err(err) => {
                {
                    let mut guard = self.breakers.lock().unwrap();
                    guard.entry(frame.request_id.to_string()).or_default().check_and_record_fail(&sql);
                }
                let mut res = ColumnarResult::error(
                    frame.request_id,
                    self.backend.id(),
                    t0.elapsed().as_millis() as u64,
                    err.message.clone(),
                );
                res.warnings.extend(lint_warnings);
                if err.is_binder_or_conversion {
                    self.attach_schema_hints(&sql, &mut res.recovery_hints);
                }
                res
            }
        }
    }

    fn attach_schema_hints(&self, sql: &str, hints: &mut Vec<String>) {
        let mut tables = self.catalog.extract_table_candidates(sql);
        if tables.is_empty() {
            tables = self.catalog.manifest.views.iter().map(|v| v.name.clone()).collect();
        }
        for t in tables.into_iter().take(3) {
            if let Some(info) = self.backend.table_schema(&t) {
                let cols: Vec<String> = info.columns.iter().map(|(c, ty)| format!("{c}:{ty}")).collect();
                hints.push(format!("Schema for {}: [{}]", info.name, cols.join(", ")));
                if !info.sample_row.is_empty() {
                    hints.push(format!("Sample row ({}): [{}]", info.name, info.sample_row.join(", ")));
                }
            }
        }
    }

    fn attach_zero_row_hints(&self, sql: &str, hints: &mut Vec<String>) {
        let tables = self.catalog.extract_table_candidates(sql);
        let lits = extract_single_quoted_literals(sql);
        if lits.is_empty() {
            hints.push("0 rows matched; check season/status filters or inspect canonical views via op='schema'.".into());
            return;
        }
        // Check alias index + verified reflexion cache + DB column probes for simple `col = 'val'` pairs.
        let pairs = extract_eq_predicates(sql);
        for (col, val) in pairs.into_iter().take(4) {
            let scope = format!("{}.{}", tables.first().map(String::as_str).unwrap_or("*"), col);
            if let Some(cached) = self.bandit.lock().unwrap().lookup_reflexion(&scope, &val).map(str::to_string) {
                hints.push(format!("0 rows matched {col}='{val}'; verified reflexion suggests '{cached}'."));
                continue;
            }
            let alias_hits = self.catalog.entities.resolve(&val);
            if !alias_hits.is_empty() {
                let vals: Vec<String> = alias_hits.into_iter().map(|(_, v)| v).collect();
                hints.push(format!("0 rows matched {col}='{val}'; alias crosswalk suggests: {:?}", vals));
                continue;
            }
            if let Some(tbl) = tables.first() {
                let near = self.backend.probe_column_values(tbl, &col, &val, 5);
                if !near.is_empty() {
                    hints.push(format!("0 rows matched {col}='{val}' in {tbl}; closest valid values: {:?}", near));
                }
            }
        }
        if hints.is_empty() {
            for lit in lits.into_iter().take(3) {
                let alias_hits = self.catalog.entities.resolve(&lit);
                if !alias_hits.is_empty() {
                    let vals: Vec<String> = alias_hits.into_iter().map(|(_, v)| v).collect();
                    hints.push(format!("No rows for '{lit}'; try canonical value(s): {:?}", vals));
                }
            }
        }
    }
}

impl TdpProvider for SemanticSqlProvider {
    fn id(&self) -> &str {
        self.backend.id()
    }

    fn supports(&self, frame: &TdpFrame<'_>) -> bool {
        matches!(frame.op, TdpOp::Sql | TdpOp::Schema | TdpOp::Resolve)
    }

    fn execute(&self, frame: &TdpFrame<'_>) -> Result<ColumnarResult, String> {
        let t0 = Instant::now();
        match frame.op {
            TdpOp::Sql => Ok(self.execute_sql_frame(frame)),
            TdpOp::Schema => {
                let target = frame.payload_str().trim().to_string();
                let mut res = ColumnarResult::empty(frame.request_id, self.backend.id(), t0.elapsed().as_millis() as u64);
                res.status = CoverageStatus::Complete;
                res.columns = vec!["relation".into(), "columns".into(), "notes".into()];
                res.col_types = vec![ColType::Text, ColType::Text, ColType::Text];
                let rels: Vec<String> = if target.is_empty() {
                    self.catalog
                        .manifest
                        .views
                        .iter()
                        .map(|v| v.name.clone())
                        .chain(self.catalog.manifest.tables.iter().map(|t| t.name.clone()))
                        .collect()
                } else {
                    vec![target]
                };
                for r in rels {
                    if let Some(info) = self.backend.table_schema(&r) {
                        let cols = info
                            .columns
                            .iter()
                            .map(|(c, ty)| format!("{c}:{ty}"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let note = self
                            .catalog
                            .manifest
                            .views
                            .iter()
                            .find(|v| v.name.eq_ignore_ascii_case(&r))
                            .map(|v| v.description.clone())
                            .or_else(|| {
                                self.catalog
                                    .manifest
                                    .tables
                                    .iter()
                                    .find(|t| t.name.eq_ignore_ascii_case(&r))
                                    .map(|t| t.notes.clone())
                            })
                            .unwrap_or_default();
                        res.rows.push(vec![
                            CellValue::Text(info.name),
                            CellValue::Text(cols),
                            CellValue::Text(note),
                        ]);
                    }
                }
                res.elapsed_ms = t0.elapsed().as_millis() as u64;
                Ok(res)
            }
            TdpOp::Resolve => {
                let q = frame.payload_str().trim().to_string();
                let hits = self.catalog.entities.resolve(&q);
                let mut res = ColumnarResult::empty(frame.request_id, self.backend.id(), t0.elapsed().as_millis() as u64);
                res.columns = vec!["namespace".into(), "input".into(), "canonical".into()];
                res.col_types = vec![ColType::Text, ColType::Text, ColType::Text];
                for (ns, val) in hits {
                    res.rows.push(vec![
                        CellValue::Text(ns),
                        CellValue::Text(q.clone()),
                        CellValue::Text(val),
                    ]);
                }
                res.status = if res.rows.is_empty() {
                    CoverageStatus::Empty
                } else {
                    CoverageStatus::Complete
                };
                res.elapsed_ms = t0.elapsed().as_millis() as u64;
                Ok(res)
            }
            _ => Err("unsupported op for SQL provider".into()),
        }
    }
}

fn extract_eq_predicates(sql: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let tokens: Vec<&str> = sql.split_whitespace().collect();
    for i in 0..tokens.len() {
        let tok = tokens[i];
        if let Some((lhs, rhs)) = tok.split_once('=') {
            if let Some(lit) = strip_sql_quote(rhs.trim_end_matches(',').trim_end_matches(')')) {
                let col = lhs.rsplit('.').next().unwrap_or(lhs).trim_matches('(').to_string();
                if !col.is_empty() && !lit.is_empty() {
                    out.push((col, lit));
                }
            }
        } else if i + 2 < tokens.len() && tokens[i + 1] == "=" {
            if let Some(lit) = strip_sql_quote(tokens[i + 2].trim_end_matches(',').trim_end_matches(')')) {
                let col = tok.rsplit('.').next().unwrap_or(tok).trim_matches('(').to_string();
                if !col.is_empty() && !lit.is_empty() {
                    out.push((col, lit));
                }
            }
        }
    }
    out
}

fn strip_sql_quote(s: &str) -> Option<String> {
    if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        Some(s[1..s.len() - 1].replace("''", "'"))
    } else {
        None
    }
}

#[cfg(feature = "duckdb-backend")]
pub mod duckdb_impl {
    use super::*;
    use duckdb::types::ValueRef;
    use duckdb::Connection;
    use std::path::Path;

    pub struct DuckDbBackend {
        con: Mutex<Connection>,
        relations: Vec<String>,
    }

    impl DuckDbBackend {
        pub fn open(catalog: &SemanticCatalog, profile: &DeviceProfile) -> Result<Self, String> {
            let con = Connection::open_in_memory().map_err(|e| format!("duckdb open: {e}"))?;
            let mem_limit = profile.duckdb_memory_limit_str();
            let threads = profile.db_threads.max(1);
            con.execute_batch(&format!(
                "SET memory_limit='{mem_limit}'; SET threads={threads}; SET preserve_insertion_order=false;"
            ))
            .map_err(|e| format!("duckdb config: {e}"))?;

            let mut relations = Vec::new();
            for t in &catalog.manifest.tables {
                let glob_path = resolve_glob(&catalog.db_dir, &t.parquet_glob);
                if has_matching_files(&glob_path) {
                    let union_arg = if t.union_by_name { ", union_by_name=true" } else { "" };
                    let ddl = format!(
                        "CREATE VIEW \"{}\" AS SELECT * FROM read_parquet('{}'{})",
                        t.name.replace('"', "\"\""),
                        glob_path.replace('\'', "''"),
                        union_arg
                    );
                    con.execute_batch(&ddl)
                        .map_err(|e| format!("create table view {}: {e}", t.name))?;
                    relations.push(t.name.clone());
                }
            }

            for v in &catalog.manifest.views {
                let ddl = format!(
                    "CREATE VIEW \"{}\" AS {}",
                    v.name.replace('"', "\"\""),
                    v.sql.trim().trim_end_matches(';')
                );
                if let Err(e) = con.execute_batch(&ddl) {
                    // Skip views whose optional tables aren't present on disk (e.g., pitches).
                    tracing::warn!("skipping view {}: {}", v.name, e);
                } else {
                    relations.push(v.name.clone());
                }
            }

            Ok(Self {
                con: Mutex::new(con),
                relations,
            })
        }
    }

    impl SqlBackend for DuckDbBackend {
        fn id(&self) -> &str {
            "duckdb"
        }

        fn execute(&self, sql: &str, _timeout_ms: u64, max_rows: usize) -> Result<ColumnarResult, SqlError> {
            let t0 = Instant::now();
            let con = self.con.lock().unwrap();
            let mut stmt = con.prepare(sql).map_err(|e| {
                let msg = e.to_string();
                let is_bc = msg.contains("Binder") || msg.contains("Conversion") || msg.contains("Catalog");
                SqlError {
                    message: msg,
                    is_binder_or_conversion: is_bc,
                }
            })?;
            let mut rows_cur = stmt.query([]).map_err(|e| {
                let msg = e.to_string();
                let is_bc = msg.contains("Binder") || msg.contains("Conversion") || msg.contains("Catalog");
                SqlError {
                    message: msg,
                    is_binder_or_conversion: is_bc,
                }
            })?;

            let (columns, col_types) = match rows_cur.as_ref() {
                Some(s) => {
                    let n = s.column_count();
                    let mut names = Vec::with_capacity(n);
                    let mut types = Vec::with_capacity(n);
                    for i in 0..n {
                        names.push(s.column_name(i).map(|x| x.to_string()).unwrap_or_else(|_| format!("c{i}")));
                        types.push(ColType::Text);
                    }
                    (names, types)
                }
                None => (vec![], vec![]),
            };

            let mut out_rows = Vec::new();
            let mut truncated = false;
            let mut out_types = col_types;
            while let Some(row) = rows_cur.next().map_err(|e| SqlError {
                message: e.to_string(),
                is_binder_or_conversion: e.to_string().contains("Conversion"),
            })? {
                if out_rows.len() >= max_rows {
                    truncated = true;
                    break;
                }
                let mut cells = Vec::with_capacity(columns.len());
                for i in 0..columns.len() {
                    let cv = match row.get_ref(i) {
                        Ok(ValueRef::Null) => CellValue::Null,
                        Ok(ValueRef::Boolean(b)) => {
                            out_types[i] = ColType::Bool;
                            CellValue::Bool(b)
                        }
                        Ok(ValueRef::TinyInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::SmallInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::Int(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::BigInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v)
                        }
                        Ok(ValueRef::HugeInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::UTinyInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::USmallInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::UInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::UBigInt(v)) => {
                            out_types[i] = ColType::Int;
                            CellValue::Int(v as i64)
                        }
                        Ok(ValueRef::Float(v)) => {
                            out_types[i] = ColType::Float;
                            CellValue::Float(v as f64)
                        }
                        Ok(ValueRef::Double(v)) => {
                            out_types[i] = ColType::Float;
                            CellValue::Float(v)
                        }
                        Ok(ValueRef::Decimal(d)) => {
                            let s = d.to_string();
                            if let Ok(f) = s.parse::<f64>() {
                                out_types[i] = ColType::Float;
                                CellValue::Float(f)
                            } else {
                                CellValue::Text(s)
                            }
                        }
                        Ok(ValueRef::Text(b)) => CellValue::Text(String::from_utf8_lossy(b).into_owned()),
                        Ok(ValueRef::Date32(days)) => {
                            // Days since 1970-01-01
                            CellValue::Text(format_unix_days(days as i64))
                        }
                        Ok(other) => {
                            // Fallback via owned string conversion
                            let owned = row.get::<_, String>(i).unwrap_or_else(|_| format!("{other:?}"));
                            CellValue::Text(owned)
                        }
                        Err(_) => CellValue::Null,
                    };
                    cells.push(cv);
                }
                out_rows.push(cells);
            }

            let status = if out_rows.is_empty() {
                CoverageStatus::Empty
            } else {
                CoverageStatus::Complete
            };
            Ok(ColumnarResult {
                columns,
                col_types: out_types,
                rows: out_rows,
                truncated,
                warnings: vec![],
                error_message: None,
                recovery_hints: vec![],
                provenance_id: String::new(),
                status,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                provider: "duckdb".into(),
                verified_label: "pending".into(),
            })
        }

        fn table_schema(&self, table: &str) -> Option<TableSchemaInfo> {
            let safe = table.replace('"', "");
            let con = self.con.lock().unwrap();
            let mut cols = Vec::new();
            {
                let mut stmt = con.prepare(&format!("DESCRIBE \"{safe}\"")).ok()?;
                let mut rows = stmt.query([]).ok()?;
                while let Ok(Some(r)) = rows.next() {
                    let cname: String = r.get(0).ok()?;
                    let ctype: String = r.get(1).ok()?;
                    cols.push((cname, ctype));
                }
            }
            if cols.is_empty() {
                return None;
            }
            let mut sample = Vec::new();
            if let Ok(mut stmt) = con.prepare(&format!("SELECT * FROM \"{safe}\" LIMIT 1")) {
                if let Ok(mut rows) = stmt.query([]) {
                    if let Ok(Some(r)) = rows.next() {
                        for i in 0..cols.len() {
                            let val = match r.get_ref(i) {
                                Ok(ValueRef::Null) => "NULL".into(),
                                Ok(ValueRef::Text(b)) => String::from_utf8_lossy(b).chars().take(40).collect(),
                                Ok(ValueRef::Int(v)) => v.to_string(),
                                Ok(ValueRef::BigInt(v)) => v.to_string(),
                                Ok(ValueRef::Double(v)) => format!("{v:.3}"),
                                Ok(ValueRef::Float(v)) => format!("{v:.3}"),
                                Ok(ValueRef::Date32(d)) => format_unix_days(d as i64),
                                _ => r.get::<_, String>(i).unwrap_or_default(),
                            };
                            sample.push(val);
                        }
                    }
                }
            }
            Some(TableSchemaInfo {
                name: safe,
                columns: cols,
                sample_row: sample,
            })
        }

        fn probe_column_values(&self, table: &str, col: &str, needle: &str, limit: usize) -> Vec<String> {
            let safe_tbl = table.replace('"', "");
            let safe_col = col.replace('"', "");
            let folded = fold_ascii(needle);
            let con = self.con.lock().unwrap();
            let q = format!(
                "SELECT DISTINCT CAST(\"{safe_col}\" AS VARCHAR) AS v FROM \"{safe_tbl}\" WHERE \"{safe_col}\" IS NOT NULL LIMIT 300"
            );
            let Ok(mut stmt) = con.prepare(&q) else { return vec![] };
            let Ok(mut rows) = stmt.query([]) else { return vec![] };
            let mut candidates: Vec<(usize, String)> = Vec::new();
            while let Ok(Some(r)) = rows.next() {
                if let Ok(v) = r.get::<_, String>(0) {
                    let vf = fold_ascii(&v);
                    if vf == folded || vf.contains(&folded) || (!folded.is_empty() && folded.contains(&vf)) {
                        candidates.push((0, v));
                    } else {
                        let d = edit_distance_ascii(&folded, &vf);
                        if d <= 3 {
                            candidates.push((d + 1, v));
                        }
                    }
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            candidates.into_iter().take(limit).map(|(_, v)| v).collect()
        }

        fn list_relations(&self) -> Vec<String> {
            self.relations.clone()
        }
    }

    fn resolve_glob(db_dir: &Path, glob: &str) -> String {
        let p = Path::new(glob);
        if p.is_absolute() {
            glob.to_string()
        } else {
            db_dir.join(p).to_string_lossy().into_owned()
        }
    }

    fn has_matching_files(glob_path: &str) -> bool {
        if !glob_path.contains('*') {
            return Path::new(glob_path).exists();
        }
        if let Some(parent) = Path::new(glob_path).parent() {
            return parent.is_dir();
        }
        false
    }

    fn format_unix_days(days_since_epoch: i64) -> String {
        // Civil-from-days (Howard Hinnant algorithm)
        let z = days_since_epoch + 719468;
        let era = if z >= 0 { z } else { z - 146096 } / 146097;
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = mp + if mp < 10 { 3 } else { -9 };
        let year = y + if m <= 2 { 1 } else { 0 };
        format!("{year:04}-{m:02}-{d:02}")
    }

    fn edit_distance_ascii(a: &str, b: &str) -> usize {
        let aa: Vec<u8> = a.bytes().collect();
        let bb: Vec<u8> = b.bytes().collect();
        let mut dp: Vec<usize> = (0..=bb.len()).collect();
        for (i, &ca) in aa.iter().enumerate() {
            let mut prev = dp[0];
            dp[0] = i + 1;
            for (j, &cb) in bb.iter().enumerate() {
                let cur = dp[j + 1];
                dp[j + 1] = if ca == cb {
                    prev
                } else {
                    1 + prev.min(dp[j]).min(cur)
                };
                prev = cur;
            }
        }
        dp[bb.len()]
    }
}
