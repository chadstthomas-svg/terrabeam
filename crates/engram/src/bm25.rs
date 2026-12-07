//! Lexical + faceted first stage: compatible with `schema: 1` (`text` + `pid`) and `schema: 2`
//! (`entity_exact`, `season`, `role`, `team`, `record_type`, `structured_json`).

use crate::query_plan::fold_ascii;
use anyhow::{Context, Result};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field as ArrowField, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde_json::Value as JsonValue;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, BoostQuery, Occur, Query, QueryParser, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, Schema as TSchema, TextFieldIndexing, TextOptions, Value, STORED, STRING,
};
use tantivy::{doc, Index, IndexReader, Term, TantivyDocument};

#[derive(Clone, Debug)]
pub struct Bm25V2Hit {
    pub score: f32,
    pub pid: i64,
    pub exact_facet_match: bool,
    pub entity_exact: String,
    pub season: String,
    pub role: String,
    pub team: String,
    pub structured_json: Option<String>,
}

pub struct Bm25 {
    index: Index,
    reader: IndexReader,
    text: Field,
    pid: Field,
    // Optional schema: 2 facet fields
    entity_exact: Option<Field>,
    season: Option<Field>,
    role: Option<Field>,
    team: Option<Field>,
    #[allow(dead_code)]
    record_type: Option<Field>,
    structured_json: Option<Field>,
}

impl Bm25 {
    pub fn open(table_root: &Path) -> Result<Option<Self>> {
        let dir = table_root.join("bm25");
        if !dir.join("meta.json").exists() {
            return Ok(None);
        }
        let index = Index::open_in_dir(&dir).with_context(|| format!("tantivy {}", dir.display()))?;
        let reader = index.reader()?;
        let s = index.schema();
        Ok(Some(Bm25 {
            text: s.get_field("text")?,
            pid: s.get_field("pid")?,
            entity_exact: s.get_field("entity_exact").ok(),
            season: s.get_field("season").ok(),
            role: s.get_field("role").ok(),
            team: s.get_field("team").ok(),
            record_type: s.get_field("record_type").ok(),
            structured_json: s.get_field("structured_json").ok(),
            reader,
            index,
        }))
    }

    pub fn has_v2_facets(&self) -> bool {
        self.entity_exact.is_some() && self.season.is_some() && self.role.is_some()
    }

    pub fn search(&self, q: &str, n: usize) -> Result<Vec<(f32, i64)>> {
        let terms: Vec<String> = q
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(|t| t.to_string())
            .collect();
        let qs = if terms.is_empty() { "the".to_string() } else { terms.join(" ") };
        let parser = QueryParser::for_index(&self.index, vec![self.text]);
        let (query, _errs) = parser.parse_query_lenient(&qs);
        let se = self.reader.searcher();
        let mut out = Vec::new();
        for (score, addr) in se.search(&query, &TopDocs::with_limit(n).order_by_score())? {
            let d: TantivyDocument = se.doc(addr)?;
            if let Some(p) = d.get_first(self.pid).and_then(|v| v.as_i64()) {
                out.push((score, p));
            }
        }
        Ok(out)
    }

    /// Dual-track BM25F + unstemmed exact facet search for `schema: 2` tables (falls back gracefully on `schema: 1`).
    pub fn search_v2(
        &self,
        q: &str,
        entities: &[String],
        season: Option<u16>,
        role: Option<&str>,
        n: usize,
    ) -> Result<Vec<Bm25V2Hit>> {
        if !self.has_v2_facets() {
            return Ok(self
                .search(q, n)?
                .into_iter()
                .map(|(score, pid)| Bm25V2Hit {
                    score,
                    pid,
                    exact_facet_match: false,
                    entity_exact: String::new(),
                    season: String::new(),
                    role: String::new(),
                    team: String::new(),
                    structured_json: None,
                })
                .collect());
        }

        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        let folded_entities: Vec<String> = entities
            .iter()
            .map(|e| fold_ascii(e))
            .filter(|e| !e.is_empty())
            .collect();

        if let Some(ef) = self.entity_exact {
            for e in &folded_entities {
                let tq = TermQuery::new(Term::from_field_text(ef, e), IndexRecordOption::Basic);
                clauses.push((Occur::Should, Box::new(BoostQuery::new(Box::new(tq), 12.0))));
            }
        }
        if let Some(tf) = self.team {
            for e in &folded_entities {
                let tq = TermQuery::new(Term::from_field_text(tf, e), IndexRecordOption::Basic);
                clauses.push((Occur::Should, Box::new(BoostQuery::new(Box::new(tq), 8.0))));
            }
        }
        let season_str = season.map(|y| y.to_string());
        if let (Some(sf), Some(ys)) = (self.season, &season_str) {
            let tq = TermQuery::new(Term::from_field_text(sf, ys), IndexRecordOption::Basic);
            clauses.push((Occur::Should, Box::new(BoostQuery::new(Box::new(tq), 6.0))));
        }
        if let (Some(rf), Some(r)) = (self.role, role) {
            let tq = TermQuery::new(Term::from_field_text(rf, r), IndexRecordOption::Basic);
            clauses.push((Occur::Should, Box::new(BoostQuery::new(Box::new(tq), 4.0))));
        }

        let lex_terms: Vec<String> = fold_ascii(q)
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(String::from)
            .collect();
        let qs = if lex_terms.is_empty() { "the".into() } else { lex_terms.join(" ") };
        let parser = QueryParser::for_index(&self.index, vec![self.text]);
        let (lex_q, _) = parser.parse_query_lenient(&qs);
        clauses.push((Occur::Should, Box::new(BoostQuery::new(lex_q, 1.0))));

        let bool_q = BooleanQuery::new(clauses);
        let se = self.reader.searcher();
        let mut out = Vec::new();
        for (score, addr) in se.search(&bool_q, &TopDocs::with_limit(n).order_by_score())? {
            let d: TantivyDocument = se.doc(addr)?;
            let Some(pid) = d.get_first(self.pid).and_then(|v| v.as_i64()) else {
                continue;
            };
            let get_s = |f: Option<Field>| -> String {
                f.and_then(|fld| d.get_first(fld))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let doc_ent = get_s(self.entity_exact);
            let doc_season = get_s(self.season);
            let doc_role = get_s(self.role);
            let doc_team = get_s(self.team);
            let sjson = {
                let s = get_s(self.structured_json);
                if s.is_empty() { None } else { Some(s) }
            };

            let season_ok = season_str.as_ref().is_none_or(|ys| doc_season == *ys);
            let ent_ok = if folded_entities.is_empty() {
                true
            } else {
                folded_entities.iter().any(|e| {
                    doc_ent == *e
                        || doc_team == *e
                        || (!doc_ent.is_empty() && (doc_ent.contains(e) || e.contains(&doc_ent)))
                })
            };
            let role_ok = role.is_none_or(|r| doc_role == r || doc_role.is_empty());
            let exact = season_ok && ent_ok && role_ok && (!folded_entities.is_empty() || season_str.is_some());

            out.push(Bm25V2Hit {
                score,
                pid,
                exact_facet_match: exact,
                entity_exact: doc_ent,
                season: doc_season,
                role: doc_role,
                team: doc_team,
                structured_json: sjson,
            });
        }
        Ok(out)
    }
}

/// Build a `schema: 2` engram table (`bm25/` Tantivy index + `passages/000_00000.parquet`) from a JSONL file.
pub fn build_v2_table(jsonl_path: &Path, out_dir: &Path, writer_mem_bytes: usize) -> Result<usize> {
    let bm25_dir = out_dir.join("bm25");
    let passages_dir = out_dir.join("passages");
    std::fs::create_dir_all(&bm25_dir)?;
    std::fs::create_dir_all(&passages_dir)?;

    let mut sb = TSchema::builder();
    let text_opts = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("en_stem")
            .set_index_option(IndexRecordOption::WithFreqs),
    );
    let f_text = sb.add_text_field("text", text_opts);
    let f_pid = sb.add_i64_field("pid", STORED);
    let f_entity = sb.add_text_field("entity_exact", STRING | STORED);
    let f_season = sb.add_text_field("season", STRING | STORED);
    let f_role = sb.add_text_field("role", STRING | STORED);
    let f_team = sb.add_text_field("team", STRING | STORED);
    let f_rtype = sb.add_text_field("record_type", STRING | STORED);
    let f_sjson = sb.add_text_field("structured_json", STORED);
    let schema = sb.build();

    let index = Index::create_in_dir(&bm25_dir, schema)?;
    let mut writer = index.writer(writer_mem_bytes.max(32 * 1024 * 1024))?;

    let mut pids: Vec<i64> = Vec::new();
    let mut page_ids: Vec<String> = Vec::new();
    let mut titles: Vec<String> = Vec::new();
    let mut sections: Vec<String> = Vec::new();
    let mut texts: Vec<String> = Vec::new();

    let file = File::open(jsonl_path).with_context(|| format!("open {}", jsonl_path.display()))?;
    let reader = BufReader::new(file);
    for (row_idx, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: JsonValue = serde_json::from_str(&line)?;
        let pid = v.get("pid").and_then(|x| x.as_i64()).unwrap_or(row_idx as i64);
        let page_id = v.get("page_id").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let title = v.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let section = v.get("section").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let entity_exact = fold_ascii(v.get("entity_exact").and_then(|x| x.as_str()).unwrap_or(""));
        let season = v.get("season").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let role = v.get("role").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let team = fold_ascii(v.get("team").and_then(|x| x.as_str()).unwrap_or(""));
        let record_type = v.get("record_type").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let structured_json = v.get("structured_json").and_then(|x| x.as_str()).unwrap_or("").to_string();

        // Index folded + raw text together so accents match seamlessly.
        let full_text = format!("{title} {text} {entity_exact} {team}");
        writer.add_document(doc!(
            f_text => full_text,
            f_pid => pid,
            f_entity => entity_exact,
            f_season => season,
            f_role => role,
            f_team => team,
            f_rtype => record_type,
            f_sjson => structured_json,
        ))?;

        pids.push(pid);
        page_ids.push(page_id);
        titles.push(title);
        sections.push(section);
        texts.push(text);
    }

    writer.commit()?;

    // Write matching passages/000_00000.parquet in 4096-row groups.
    let arrow_schema = Arc::new(Schema::new(vec![
        ArrowField::new("pid", DataType::Int64, false),
        ArrowField::new("page_id", DataType::Utf8, false),
        ArrowField::new("title", DataType::Utf8, false),
        ArrowField::new("section", DataType::Utf8, false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .set_max_row_group_size(4096)
        .build();
    let pq_path = passages_dir.join("000_00000.parquet");
    let mut pw = ArrowWriter::try_new(File::create(&pq_path)?, arrow_schema.clone(), Some(props))?;
    let batch = RecordBatch::try_new(
        arrow_schema,
        vec![
            Arc::new(Int64Array::from(pids.clone())) as ArrayRef,
            Arc::new(StringArray::from(page_ids)) as ArrayRef,
            Arc::new(StringArray::from(titles)) as ArrayRef,
            Arc::new(StringArray::from(sections)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
        ],
    )?;
    pw.write(&batch)?;
    pw.close()?;
    Ok(pids.len())
}
