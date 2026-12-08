//! BeamStore: Unified Pack DB & Terrabeam Data Protocol (TDP).

pub mod bandit;
pub mod catalog;
pub mod codec;
pub mod device;
pub mod frame;
pub mod pipeline;
pub mod rag;
pub mod sql;
pub mod verify;
pub mod wire;

use bandit::BanditStore;
use catalog::SemanticCatalog;
use codec::IngestCodec;
use device::DeviceProfile;
use frame::{ColumnarResult, LatencyBudget, WireFormat};
use pipeline::ProviderChain;
use sql::{SemanticSqlProvider, SqlBackend};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct BeamStore {
    pub catalog: Arc<SemanticCatalog>,
    pub profile: DeviceProfile,
    pub chain: ProviderChain,
    pub bandit: Arc<Mutex<BanditStore>>,
    #[cfg(feature = "engram-v2")]
    pub rag: Option<Arc<rag::TypedRagProvider>>,
}

impl BeamStore {
    pub fn open(manifest_path: &Path) -> Result<Self, String> {
        let catalog = Arc::new(SemanticCatalog::load(manifest_path)?);
        let profile = DeviceProfile::detect(Some(&catalog.db_dir));
        let bandit = Arc::new(Mutex::new(BanditStore::open(Some(&catalog.db_dir))));
        #[allow(unused_mut)]
        let mut chain = ProviderChain::new();

        #[cfg(feature = "duckdb-backend")]
        {
            let backend: Arc<dyn SqlBackend> =
                Arc::new(sql::duckdb_impl::DuckDbBackend::open(&catalog, &profile)?);
            chain.add_provider(Arc::new(SemanticSqlProvider::new(
                backend,
                catalog.clone(),
                bandit.clone(),
            )));
        }

        Ok(Self {
            catalog,
            profile,
            chain,
            bandit,
            #[cfg(feature = "engram-v2")]
            rag: None,
        })
    }

    #[cfg(feature = "engram-v2")]
    pub fn with_engram_v2(mut self, engram_v2_dir: &Path, tables: &[&str], k: usize) -> Result<Self, String> {
        let eg = Arc::new(
            engram::Engram::open_v2_only(engram_v2_dir, tables, k.max(16))
                .map_err(|e| format!("open engram_v2 {}: {e:#}", engram_v2_dir.display()))?,
        );
        let tvec: Vec<String> = tables.iter().map(|s| (*s).to_string()).collect();
        let prov = Arc::new(rag::TypedRagProvider::new(eg, tvec, k));
        self.chain.add_provider(prov.clone());
        self.rag = Some(prov);
        Ok(self)
    }

    /// Open a RAG-v2-only BeamStore (no SQL catalog required).
    #[cfg(feature = "engram-v2")]
    pub fn open_rag_only(engram_v2_dir: &Path, tables: &[&str], k: usize) -> Result<Self, String> {
        let catalog = Arc::new(SemanticCatalog {
            manifest: Default::default(),
            db_dir: engram_v2_dir.to_path_buf(),
            entities: catalog::EntityIndex::from_aliases(&[]),
            distinct_keys: Default::default(),
        });
        let profile = DeviceProfile::detect(Some(engram_v2_dir));
        let bandit = Arc::new(Mutex::new(BanditStore::open(Some(engram_v2_dir))));
        let mut chain = ProviderChain::new();
        let eg = Arc::new(
            engram::Engram::open_v2_only(engram_v2_dir, tables, k.max(16))
                .map_err(|e| format!("open engram_v2 {}: {e:#}", engram_v2_dir.display()))?,
        );
        let tvec: Vec<String> = tables.iter().map(|s| (*s).to_string()).collect();
        let prov = Arc::new(rag::TypedRagProvider::new(eg, tvec, k));
        chain.add_provider(prov.clone());
        Ok(Self {
            catalog,
            profile,
            chain,
            bandit,
            rag: Some(prov),
        })
    }

    pub fn open_with_backend(
        manifest_path: &Path,
        backend: Arc<dyn SqlBackend>,
    ) -> Result<Self, String> {
        let catalog = Arc::new(SemanticCatalog::load(manifest_path)?);
        let profile = DeviceProfile::detect(Some(&catalog.db_dir));
        let bandit = Arc::new(Mutex::new(BanditStore::open(None)));
        #[allow(unused_mut)]
        let mut chain = ProviderChain::new();
        chain.add_provider(Arc::new(SemanticSqlProvider::new(
            backend,
            catalog.clone(),
            bandit.clone(),
        )));
        Ok(Self {
            catalog,
            profile,
            chain,
            bandit,
            #[cfg(feature = "engram-v2")]
            rag: None,
        })
    }

    pub fn execute_tool_json(
        &self,
        args: &serde_json::Value,
        target_fmt: WireFormat,
        budget: LatencyBudget,
        request_id: &str,
    ) -> (ColumnarResult, String) {
        let frame = IngestCodec::from_tool_value(args, target_fmt, budget, request_id);
        let res = self.chain.run(frame);
        let rendered = wire::emit_to_string(&res, target_fmt, budget);
        (res, rendered)
    }

    pub fn execute_raw_bytes(
        &self,
        raw: &[u8],
        source_fmt: WireFormat,
        target_fmt: WireFormat,
        budget: LatencyBudget,
        request_id: &str,
    ) -> (ColumnarResult, String) {
        let frame = IngestCodec::decode(raw, source_fmt, target_fmt, budget, request_id);
        let res = self.chain.run(frame);
        let rendered = wire::emit_to_string(&res, target_fmt, budget);
        (res, rendered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::{CellValue, CoverageStatus};
    use serde_json::json;

    struct EchoSql;
    impl SqlBackend for EchoSql {
        fn id(&self) -> &str {
            "mock-lite"
        }
        fn execute(&self, sql: &str, _timeout_ms: u64, _max_rows: usize) -> Result<ColumnarResult, sql::SqlError> {
            let mut r = ColumnarResult::empty("mock#0", "mock-lite", 0);
            r.columns = vec!["sql_len".into()];
            r.col_types = vec![frame::ColType::Int];
            r.rows = vec![vec![CellValue::Int(sql.len() as i64)]];
            r.status = CoverageStatus::Complete;
            Ok(r)
        }
        fn table_schema(&self, _table: &str) -> Option<sql::TableSchemaInfo> {
            None
        }
        fn probe_column_values(&self, _table: &str, _col: &str, _needle: &str, _limit: usize) -> Vec<String> {
            vec![]
        }
        fn list_relations(&self) -> Vec<String> {
            vec![]
        }
    }

    #[test]
    fn beamstore_lite_mock_backend_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("tb-bs-lite-{}.toml", std::process::id()));
        std::fs::write(&tmp, "[meta]\nname = \"lite-test\"\ndb_dir = \".\"\n").unwrap();
        let bs = BeamStore::open_with_backend(&tmp, Arc::new(EchoSql)).expect("open lite");
        let _ = std::fs::remove_file(&tmp);
        let (res, toon) = bs.execute_tool_json(
            &json!({"op": "sql", "query": "SELECT 42"}),
            WireFormat::Toon,
            LatencyBudget::default(),
            "t_lite",
        );
        assert_eq!(res.status, CoverageStatus::Complete);
        assert_eq!(res.rows[0][0], CellValue::Int(9));
        assert!(toon.contains("<tdp "), "{toon}");
    }

    #[cfg(feature = "duckdb-backend")]
    #[test]
    fn mlb_manifest_semantic_sql_and_self_healing() {
        let manifest = Path::new("/home/chad/optane-llm/diamond/sql/manifest.toml");
        if !manifest.exists() || !Path::new("/mnt/hdd/mlb/db/games.parquet").exists() {
            return;
        }
        let bs = BeamStore::open(manifest).expect("open MLB BeamStore");
        let b = LatencyBudget::default();

        // 1. Canonical games_final reconciles exact D2 team_wins (61 for 2022 CIN, 81 for 2024 MIN)
        let (r_cin, toon_cin) = bs.execute_tool_json(
            &json!({"op": "sql", "query": "SELECT COUNT(*) AS wins FROM games_final WHERE season = 2022 AND ((home = 'Cincinnati Reds' AND home_score > away_score) OR (away = 'Cincinnati Reds' AND away_score > home_score))"}),
            WireFormat::Toon,
            b,
            "t_cin",
        );
        assert_eq!(r_cin.status, CoverageStatus::Complete, "{toon_cin}");
        assert_eq!(r_cin.rows[0][0], CellValue::Int(61));

        let (r_min, _) = bs.execute_tool_json(
            &json!({"op": "sql", "query": "SELECT COUNT(*) AS wins FROM games_final WHERE season = 2024 AND ((home = 'Minnesota Twins' AND home_score > away_score) OR (away = 'Minnesota Twins' AND away_score > home_score))"}),
            WireFormat::Toon,
            b,
            "t_min",
        );
        assert_eq!(r_min.rows[0][0], CellValue::Int(81));

        // 2. Zero-row recovery suggests NYN when querying retro_gameinfo with visteam = 'NYM'
        let (r_zero, toon_zero) = bs.execute_tool_json(
            &json!({"op": "sql", "query": "SELECT wp, lp FROM retro_gameinfo WHERE date = '20240419' AND visteam = 'NYM'"}),
            WireFormat::Toon,
            b,
            "t_zero",
        );
        assert_eq!(r_zero.status, CoverageStatus::Empty);
        assert!(toon_zero.contains("NYN"), "expected NYN hint: {toon_zero}");

        // 3. Binder error attaches schema + sample row, and duplicate query trips circuit breaker
        let (r_bind, toon_bind) = bs.execute_tool_json(
            &json!({"op": "sql", "query": "SELECT nonexistent_col FROM pitching_season WHERE season = 2024 LIMIT 1"}),
            WireFormat::Toon,
            b,
            "t_bind",
        );
        assert_eq!(r_bind.status, CoverageStatus::Error);
        assert!(toon_bind.contains("Schema for pitching_season"), "{toon_bind}");
        assert!(toon_bind.contains("Sample row (pitching_season)"), "{toon_bind}");

        let (r_dup, toon_dup) = bs.execute_tool_json(
            &json!({"op": "sql", "query": "SELECT nonexistent_col FROM pitching_season WHERE season = 2024 LIMIT 1"}),
            WireFormat::Toon,
            b,
            "t_bind",
        );
        assert_eq!(r_dup.status, CoverageStatus::Error);
        assert!(toon_dup.contains("circuit breaker"), "{toon_dup}");
    }
}
