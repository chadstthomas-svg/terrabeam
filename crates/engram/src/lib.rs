//! Engram retrieval in pure Rust (terrabeam). See DESIGN.md.
//! Supports `schema: 1` (IVF-SQ8 + BM25 + CrossEncoder) and `schema: 2` (QueryPlan + Dual-Track BM25F +
//! RRF + Confidence-Gated Early Exit + Completeness Gates).
pub mod bm25;
pub mod embed;
pub mod ivf;
pub mod memindex;
pub mod passages;
pub mod query_plan;
pub mod rerank;
pub mod router;

use anyhow::{Context, Result};
use serde_json::Value as JsonValue;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct Table {
    pub name: String,
    pub ivf: Option<ivf::IvfIndex>,
    pub bm25: Option<bm25::Bm25>,
    pub passages: passages::Passages,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub table: String,
    pub pid: i64,
    /// first-stage score: inner product for vector hits, BM25/RRF score for lexical hits
    pub first: f32,
    pub lexical: bool,
}

#[derive(Clone, Debug)]
pub struct Hit {
    pub table: String,
    pub pid: i64,
    pub first: f32,
    pub lexical: bool,
    pub score: Option<f32>,
    pub passage: passages::Passage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverageStatus {
    Complete,
    PartialTopK,
    Empty,
}

#[derive(Clone, Debug)]
pub struct RetrieveV2Result {
    pub hits: Vec<Hit>,
    pub status: CoverageStatus,
    pub plan: query_plan::QueryPlan,
    pub early_exit_used: bool,
    pub structured_cards: Vec<JsonValue>,
}

/// How the first stage spends its candidate budget across tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Split,
    Global { vec_per_table: usize, vec_keep: usize, lex_per_table: usize },
    Hierarchical { top_tables: usize, vec_per_table: usize, vec_keep: usize, lex_per_table: usize },
}

impl Pool {
    pub fn global(ncand: usize) -> Pool {
        Pool::Global { vec_per_table: 8, vec_keep: (ncand * 2 / 3).max(16), lex_per_table: 1 }
    }

    pub fn hierarchical(ncand: usize, top_tables: usize) -> Pool {
        Pool::Hierarchical { top_tables: top_tables.max(1), vec_per_table: 8, vec_keep: (ncand * 2 / 3).max(16), lex_per_table: 1 }
    }
}

pub struct Engram {
    pub tables: BTreeMap<String, Table>,
    pub pool: Pool,
    pub embed: Option<embed::StaticEmbed>,
    pub nprobe: usize,
    pub ncand: usize,
    pub rerank: Option<rerank::CrossEncoder>,
    pub extra_reranker: Option<Arc<dyn rerank::RerankerBackend>>,
    pub router: Option<router::TableRouter>,
    /// skip the cross-encoder when the best vector hit is a near-duplicate of the query (Rig sidecar fast lane); 0 = off
    pub confident_at: f32,
}

/// `<root>` for a table name: the engram root itself for "wiki", else `<root>/tables/<name>`.
pub fn table_root(engram_root: &Path, name: &str) -> PathBuf {
    if name == "wiki" { engram_root.to_path_buf() } else { engram_root.join("tables").join(name) }
}

impl Engram {
    pub fn open(engram_root: &Path, tables: &[&str], embed_dir: &Path, nprobe: usize, ncand: usize) -> Result<Self> {
        let mut out = BTreeMap::new();
        let mut need_embed = false;
        for &t in tables {
            let r = table_root(engram_root, t);
            let ivf_path = r.join("index/engram.index");
            let ivf = if ivf_path.exists() {
                need_embed = true;
                Some(ivf::IvfIndex::open(&ivf_path).with_context(|| format!("table {t}"))?)
            } else {
                None
            };
            let bm25 = bm25::Bm25::open(&r)?;
            anyhow::ensure!(ivf.is_some() || bm25.is_some(), "table {t} has neither IVF index nor BM25 index in {}", r.display());
            out.insert(
                t.to_string(),
                Table { name: t.to_string(), ivf, bm25, passages: passages::Passages::open(&r)? },
            );
        }
        let embed = if need_embed || embed_dir.join("model.safetensors").exists() {
            Some(embed::StaticEmbed::open(embed_dir, 256)?)
        } else {
            None
        };
        Ok(Engram {
            tables: out,
            pool: Pool::global(ncand),
            embed,
            nprobe,
            ncand,
            rerank: None,
            extra_reranker: None,
            router: None,
            confident_at: 0.0,
        })
    }

    /// Open `schema: 2` BM25F + Parquet tables without requiring dense embeddings.
    pub fn open_v2_only(engram_root: &Path, tables: &[&str], ncand: usize) -> Result<Self> {
        let mut out = BTreeMap::new();
        for &t in tables {
            let r = table_root(engram_root, t);
            let ivf_path = r.join("index/engram.index");
            let ivf = if ivf_path.exists() {
                Some(ivf::IvfIndex::open(&ivf_path).with_context(|| format!("table {t}"))?)
            } else {
                None
            };
            let bm25 = bm25::Bm25::open(&r)?;
            anyhow::ensure!(bm25.is_some(), "v2 table {t} missing bm25 index in {}", r.display());
            out.insert(
                t.to_string(),
                Table { name: t.to_string(), ivf, bm25, passages: passages::Passages::open(&r)? },
            );
        }
        Ok(Engram {
            tables: out,
            pool: Pool::global(ncand),
            embed: None,
            nprobe: 64,
            ncand,
            rerank: None,
            extra_reranker: None,
            router: None,
            confident_at: 0.0,
        })
    }

    pub fn with_router(mut self, router: router::TableRouter) -> Self {
        self.router = Some(router);
        self
    }

    fn active_reranker(&self) -> Option<&dyn rerank::RerankerBackend> {
        if let Some(r) = &self.extra_reranker {
            Some(r.as_ref())
        } else if let Some(c) = &self.rerank {
            Some(c)
        } else {
            None
        }
    }

    pub fn candidates_global(&self, q: &str, tables: &[&str], vec_per_table: usize, vec_keep: usize, lex_per_table: usize) -> Result<Vec<Candidate>> {
        let ts: Vec<&Table> = tables.iter().filter_map(|t| self.tables.get(*t)).collect();
        let mut vec: Vec<Candidate> = Vec::new();
        if let Some(emb) = &self.embed {
            let qv = emb.embed(q)?;
            for t in &ts {
                if let Some(ivf) = &t.ivf {
                    for (s, id) in ivf.search(&qv, vec_per_table, self.nprobe) {
                        if id >= 0 {
                            vec.push(Candidate { table: t.name.clone(), pid: id, first: s, lexical: false });
                        }
                    }
                }
            }
            vec.sort_by(|a, b| b.first.total_cmp(&a.first));
            vec.truncate(vec_keep);
        }
        let mut seen: HashSet<(String, i64)> = vec.iter().map(|c| (c.table.clone(), c.pid)).collect();
        if lex_per_table > 0 && !q.trim().is_empty() {
            for t in &ts {
                let Some(b) = t.bm25.as_ref() else { continue };
                let mut n = 0;
                for (s, pid) in b.search(q, lex_per_table * 3)? {
                    if n >= lex_per_table {
                        break;
                    }
                    if seen.insert((t.name.clone(), pid)) {
                        vec.push(Candidate { table: t.name.clone(), pid, first: s, lexical: true });
                        n += 1;
                    }
                }
            }
        }
        Ok(vec)
    }

    pub fn candidates(&self, q: &str, n: usize, tables: &[&str]) -> Result<Vec<Candidate>> {
        let qv = match &self.embed {
            Some(e) => Some(e.embed(q)?),
            None => None,
        };
        let ts: Vec<&Table> = tables.iter().filter_map(|t| self.tables.get(*t)).collect();
        let mut out = Vec::new();
        for t in &ts {
            let m = (n / ts.len().max(1)).max(1);
            let m_lex = if t.bm25.is_some() { m / 2 } else { 0 };
            let mut got = Vec::new();
            if let (Some(ivf), Some(qv)) = (&t.ivf, &qv) {
                got = ivf
                    .search(qv, m - m_lex, self.nprobe)
                    .into_iter()
                    .filter(|(_, id)| *id >= 0)
                    .map(|(s, id)| Candidate { table: t.name.clone(), pid: id, first: s, lexical: false })
                    .collect();
            }
            if let Some(b) = t.bm25.as_ref() {
                if !q.trim().is_empty() {
                    let want = if t.ivf.is_some() { m_lex + got.len() } else { m };
                    let mut seen: HashSet<i64> = got.iter().map(|c| c.pid).collect();
                    for (s, pid) in b.search(q, want)? {
                        if got.len() >= m {
                            break;
                        }
                        if seen.insert(pid) {
                            got.push(Candidate { table: t.name.clone(), pid, first: s, lexical: true });
                        }
                    }
                }
            }
            out.extend(got);
        }
        Ok(out)
    }

    pub fn fetch(&self, c: &Candidate) -> Result<Hit> {
        let p = self.tables[&c.table].passages.get(c.pid)?;
        Ok(Hit { table: c.table.clone(), pid: c.pid, first: c.first, lexical: c.lexical, score: None, passage: p })
    }

    pub fn retrieve_fast(&self, q: &str, k: usize, tables: &[&str]) -> Result<Option<Vec<Hit>>> {
        if self.confident_at <= 0.0 || self.active_reranker().is_none() {
            return Ok(None);
        }
        let Some(emb) = &self.embed else { return Ok(None) };
        let qv = emb.embed(q)?;
        let ts: Vec<&Table> = tables.iter().filter_map(|t| self.tables.get(*t)).collect();
        if ts.is_empty() {
            return Ok(None);
        }
        let per = (self.ncand / ts.len()).max(2);
        let mut best: Vec<Candidate> = Vec::new();
        for t in &ts {
            if let Some(ivf) = &t.ivf {
                for (s, id) in ivf.search(&qv, per, self.nprobe) {
                    if id >= 0 {
                        best.push(Candidate { table: t.name.clone(), pid: id, first: s, lexical: false });
                    }
                }
            }
        }
        if best.iter().map(|c| c.first).fold(f32::MIN, f32::max) < self.confident_at {
            return Ok(None);
        }
        best.sort_by(|a, b| b.first.total_cmp(&a.first));
        best.truncate(k);
        Ok(Some(best.iter().map(|c| self.fetch(c)).collect::<Result<Vec<_>>>()?))
    }

    pub fn retrieve(&self, q: &str, k: usize, tables: &[&str]) -> Result<Vec<Hit>> {
        if let Some(h) = self.retrieve_fast(q, k, tables)? {
            return Ok(h);
        }
        let cand = match self.pool {
            Pool::Split => self.candidates(q, self.ncand, tables)?,
            Pool::Global { vec_per_table, vec_keep, lex_per_table } => self.candidates_global(q, tables, vec_per_table, vec_keep, lex_per_table)?,
            Pool::Hierarchical { top_tables, vec_per_table, vec_keep, lex_per_table } => {
                if let (Some(router), Some(emb)) = (&self.router, &self.embed) {
                    let qv = emb.embed(q)?;
                    let allowed: HashSet<&str> = tables.iter().copied().collect();
                    let routed: Vec<String> = router
                        .route(&qv, tables.len().max(top_tables))
                        .into_iter()
                        .map(|(t, _)| t)
                        .filter(|t| allowed.contains(t.as_str()))
                        .take(top_tables)
                        .collect();
                    if routed.is_empty() {
                        self.candidates_global(q, tables, vec_per_table, vec_keep, lex_per_table)?
                    } else {
                        let refs: Vec<&str> = routed.iter().map(|s| s.as_str()).collect();
                        self.candidates_global(q, &refs, vec_per_table, vec_keep, lex_per_table)?
                    }
                } else {
                    self.candidates_global(q, tables, vec_per_table, vec_keep, lex_per_table)?
                }
            }
        };
        let mut hits = cand.iter().map(|c| self.fetch(c)).collect::<Result<Vec<_>>>()?;
        if let (Some(ce), false) = (self.active_reranker(), hits.is_empty()) {
            let texts: Vec<&str> = hits.iter().map(|h| h.passage.text.as_str()).collect();
            let sc = ce.score(q, &texts)?;
            for (h, s) in hits.iter_mut().zip(sc) {
                h.score = Some(s);
            }
            hits.sort_by(|a, b| b.score.unwrap().total_cmp(&a.score.unwrap()));
        }
        hits.truncate(k);
        Ok(hits)
    }

    /// Upgraded `schema: 2` retrieval with QueryPlan slot decomposition, RRF fusion,
    /// confidence-gated CrossEncoder early exit, and explicit CoverageStatus.
    pub fn retrieve_v2(&self, q: &str, k: usize, tables: &[&str]) -> Result<RetrieveV2Result> {
        let plan = query_plan::plan_query(q);
        let ts: Vec<&Table> = tables.iter().filter_map(|t| self.tables.get(*t)).collect();
        if ts.is_empty() {
            return Ok(RetrieveV2Result {
                hits: vec![],
                status: CoverageStatus::Empty,
                plan,
                early_exit_used: false,
                structured_cards: vec![],
            });
        }

        let mut all_hits: Vec<Hit> = Vec::new();
        let mut seen: HashSet<(String, i64)> = HashSet::new();
        let mut structured_cards: Vec<JsonValue> = Vec::new();
        let mut matched_slots = 0usize;
        let mut all_exact = true;
        let mut saw_team_summary_leader = false;

        let role_filter = plan.role_hint.map(|r| r.as_str());
        let per_slot_k = if plan.sub_queries.len() > 1 { 2 } else { k.max(3) };
        let mut max_slot_cap = per_slot_k;

        for sq in &plan.sub_queries {
            let ents: Vec<String> = match &sq.entity {
                Some(e) if plan.role_hint == Some(query_plan::RoleHint::Game) => plan.entities.clone(),
                Some(e) => vec![e.clone()],
                None => plan.entities.clone(),
            };
            let mut rrf_scores: HashMap<(String, i64), f32> = HashMap::new();
            let mut exact_flags: HashMap<(String, i64), bool> = HashMap::new();
            let mut json_cards: HashMap<(String, i64), JsonValue> = HashMap::new();
            let mut roles_map: HashMap<(String, i64), String> = HashMap::new();

            // Stage 0: Dual-track BM25F + unstemmed facet search across tables
            for t in &ts {
                let Some(b) = t.bm25.as_ref() else { continue };
                let lex_hits = b.search_v2(&sq.query, &ents, sq.season, role_filter, 12)?;
                for (rank, h) in lex_hits.into_iter().enumerate() {
                    let key = (t.name.clone(), h.pid);
                    let bonus = if h.exact_facet_match { 2.0 } else { 0.0 };
                    *rrf_scores.entry(key.clone()).or_insert(0.0) += 1.0 / (60.0 + rank as f32) + bonus;
                    if h.exact_facet_match {
                        exact_flags.insert(key.clone(), true);
                    }
                    if !h.role.is_empty() {
                        roles_map.insert(key.clone(), h.role);
                    }
                    if let Some(s) = h.structured_json {
                        if let Ok(jv) = serde_json::from_str::<JsonValue>(&s) {
                            json_cards.insert(key, jv);
                        }
                    }
                }
            }

            // Stage 1: Dense IVF-SQ8 recall (when available) fused via RRF
            if let Some(emb) = &self.embed {
                if let Ok(qv) = emb.embed(&sq.query) {
                    for t in &ts {
                        if let Some(ivf) = &t.ivf {
                            for (rank, (_s, id)) in ivf.search(&qv, 6, self.nprobe).into_iter().enumerate() {
                                if id >= 0 {
                                    *rrf_scores.entry((t.name.clone(), id)).or_insert(0.0) += 1.0 / (60.0 + rank as f32);
                                }
                            }
                        }
                    }
                }
            }

            let mut ranked: Vec<((String, i64), f32)> = rrf_scores.into_iter().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

            let exact_count = ranked
                .iter()
                .take_while(|(key, _)| *exact_flags.get(key).unwrap_or(&false))
                .count();
            let top_exact = exact_count > 0;
            if top_exact {
                matched_slots += 1;
            } else {
                all_exact = false;
            }
            // Keep complete 1-to-many exact-facet groups (e.g. multiple sub-records for one entity+season+role) up to 12.
            let slot_cap = if plan.sub_queries.len() == 1 && top_exact {
                per_slot_k.max(exact_count.min(12))
            } else {
                per_slot_k
            };
            max_slot_cap = max_slot_cap.max(slot_cap);

            // If we don't have a clear exact facet match and a CrossEncoder is attached, rerank top candidates for this slot.
            let mut slot_hits: Vec<Hit> = Vec::new();
            for ((tname, pid), score) in ranked.iter().take(if top_exact { slot_cap } else { 8 }) {
                if seen.insert((tname.clone(), *pid)) {
                    let mut h = self.fetch(&Candidate {
                        table: tname.clone(),
                        pid: *pid,
                        first: *score,
                        lexical: true,
                    })?;
                    h.score = Some(*score);
                    if roles_map.get(&(tname.clone(), *pid)).is_some_and(|r| r == "team_summary") {
                        saw_team_summary_leader = true;
                    }
                    if let Some(jv) = json_cards.remove(&(tname.clone(), *pid)) {
                        structured_cards.push(jv);
                    }
                    slot_hits.push(h);
                }
            }

            if !top_exact && !slot_hits.is_empty() {
                if let Some(ce) = self.active_reranker() {
                    let texts: Vec<&str> = slot_hits.iter().map(|h| h.passage.text.as_str()).collect();
                    if let Ok(sc) = ce.score(&sq.query, &texts) {
                        for (h, s) in slot_hits.iter_mut().zip(sc) {
                            h.score = Some(s);
                        }
                        slot_hits.sort_by(|a, b| b.score.unwrap().total_cmp(&a.score.unwrap()));
                    }
                }
            }
            slot_hits.truncate(slot_cap);
            all_hits.extend(slot_hits);
        }

        let early_exit_used = all_exact && !all_hits.is_empty();
        let status = if all_hits.is_empty() {
            CoverageStatus::Empty
        } else if plan.intent == query_plan::QueryIntent::SetAggregate && !saw_team_summary_leader {
            CoverageStatus::PartialTopK
        } else if plan.sub_queries.len() > 1 && matched_slots < plan.sub_queries.len() {
            CoverageStatus::PartialTopK
        } else if !all_exact && self.active_reranker().is_none() && plan.intent != query_plan::QueryIntent::General {
            // Check whether lexical score is strong enough or partial
            CoverageStatus::Complete
        } else {
            CoverageStatus::Complete
        };

        all_hits.truncate(k.max(max_slot_cap).max(plan.sub_queries.len() * 2).min(12));
        Ok(RetrieveV2Result {
            hits: all_hits,
            status,
            plan,
            early_exit_used,
            structured_cards,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema2_facet_retrieval_early_exit_and_completeness() {
        let dir = std::env::temp_dir().join(format!("tb-engram-v2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tdir = dir.join("tables/baseball_batting");
        std::fs::create_dir_all(&tdir).unwrap();
        let jsonl = dir.join("cards.jsonl");
        let rows = [
            serde_json::json!({
                "pid": 0,
                "page_id": "fran001:1988:bat",
                "title": "Julio Franco 1988 batting",
                "section": "batting",
                "text": "Julio Franco, 1988 regular season batting (Cleveland Indians): 152 G, 613 AB, 186 H, 10 HR, 54 RBI.",
                "entity_exact": "Julio Franco",
                "season": "1988",
                "role": "batting",
                "team": "CLE",
                "record_type": "batting_season",
                "structured_json": "{\"name\":\"Julio Franco\",\"season\":1988,\"hr\":10,\"h\":186}"
            }),
            serde_json::json!({
                "pid": 1,
                "page_id": "fran001:1989:bat",
                "title": "Julio Franco 1989 batting",
                "section": "batting",
                "text": "Julio Franco, 1989 regular season batting (Texas Rangers): 150 G, 548 AB, 173 H, 13 HR, 92 RBI.",
                "entity_exact": "Julio Franco",
                "season": "1989",
                "role": "batting",
                "team": "TEX",
                "record_type": "batting_season",
                "structured_json": "{\"name\":\"Julio Franco\",\"season\":1989,\"hr\":13,\"h\":173}"
            }),
        ];
        std::fs::write(&jsonl, rows.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
        bm25::build_v2_table(&jsonl, &tdir, 32 * 1024 * 1024).unwrap();

        let eg = Engram::open_v2_only(&dir, &["baseball_batting"], 16).unwrap();
        let res = eg
            .retrieve_v2("How many regular-season home runs did Julio Franco hit in total from 1988 through 1989?", 6, &["baseball_batting"])
            .unwrap();
        assert_eq!(res.status, CoverageStatus::Complete);
        assert!(res.early_exit_used);
        assert_eq!(res.structured_cards.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
