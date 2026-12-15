# BeamStore & Terrabeam Data Protocol (TDP)

BeamStore (`crates/beamstore`) and Engram v2 (`crates/engram`) implement a low-latency, device-agnostic hybrid retrieval and semantic SQL harness for `terrabeam proxy` and `terrabeam run`.

## Architecture Overview

1. **TDP Zero-Copy Core (`crates/beamstore`)**
   - `TdpFrame<'a>` & `ColumnarResult`: borrow-based columnar wire representation (`Null`, `Int`, `Float`, `Text`, `Bool`) avoiding double JSON serialization across backend -> format -> verifier paths.
   - `EmitCodec`: renders tool & prefetch results into:
     - **`toon`** (`X-Tdp-Format: toon`, default): compact XML-framed TOON (`<tdp mode="..." table="..." ...>` with raw UTF-8 text and a single-line Freehand TDP meter).
     - **`tsv`**, **`yaml`**, **`json`**: bounded by a `6000`-byte hard truncation cap with structured metadata.
   - `DeviceProfile`: detects CUDA/Metal/CPU runtime characteristics and tunes concurrency/prefetch behavior.
   - `PipelineHook` & `ProviderChain`: composable failover routing across local SQL/RAG backends and fallback hooks.
   - `beamstore-lite` & cross-platform builds: `terrabeam` enables `default = ["ort", "duckdb"]` on desktop/server targets, while `--no-default-features` (Android NDK, Windows on ARM, macOS, and older-glibc `-compat` builds) compiles pure-Rust `beamstore-lite` + `engram-v2` without `libduckdb-sys` or ONNX dependencies (`cargo check -p beamstore --no-default-features` is also pure Rust).

2. **Semantic SQL Engine (`catalog.rs`, `sql.rs`)**
   - Loads a `manifest.toml` (`--sql-catalog <path>`, honoring `db_dir_env`) declaring Parquet tables, canonical deduplicated views (e.g. `games_final`, `batting_season`, `batting_team_season`, `pitching_season`, `statcast_batter_season`, `statcast_pitcher_season`), team/name aliases, and anti-pattern lints.
   - Validates read-only SQL, enriches binder errors with schema + sample-row hints, probes name/accent variants on zero-row results, and trips a duplicate-query circuit breaker.

3. **Engram v2 Typed Faceted Retrieval (`crates/engram`)**
   - `schema: 2` Tantivy indexes (`--engram-v2 <dir>`) storing structured facets (`entity_exact`, `season`, `role`, `team`, `record_type`, `structured_json`).
   - Deterministic `query_plan.rs` extracts intents (`QueryIntent`), preserves accents and initials (e.g. `J. D. Drew`), expands season ranges, and dispatches targeted sub-queries.
   - `retrieve_v2` fuses BM25 + dense signals via RRF, skips cross-encoder reranking when exact entity+season+role facets match (`CoverageStatus`), and enables 0-turn speculative prefetch in `rag` / `auto` modes.

4. **Post-Flight Numerical & Entity Verifier (`verify.rs`)**
   - `TurnEvidence` extracts numbers and ordered entity names from both structured cells and `CellValue::Text` prose in `<tdp>` outputs.
   - When `--sql-verify` or `X-Verify: on` is active and an unsupported number appears in the model reply, Terrabeam issues a single grounded repair pass (`X-Terrabeam-Verified: repaired`).

## Proxy CLI & HTTP Headers

```bash
terrabeam proxy \
  --upstream http://127.0.0.1:18810 \
  --port 18811 \
  --no-engram --ledger off \
  --sql-catalog /path/to/manifest.toml \
  --engram-v2 /path/to/engram_v2 \
  --sql-verify \
  --max-steps 8
```

Request headers:
- `X-Tdp-Mode`: `sql` (tool loop), `rag` (0-turn speculative prefetch), or `auto` (0-turn prefetch with tool escalation).
- `X-Tdp-Format`: `toon` | `tsv` | `yaml` | `json`.
- `X-Tdp-Prefetch`: `on` | `off`.
- `X-Verify`: `on` | `off`.
- `X-Ledger`: `on` | `off`.

Response telemetry headers:
- `X-Terrabeam-Verified`: `ok` | `repaired` | `none`.
- `X-Tdp-Meta`: execution summary (e.g., `steps=1`).
- `X-Tdp-Prefetch`: coverage and latency metadata.

## Phase 3 Cluster Ablations (`X-Ledger: off`, `gpu01` L40S, TOON)

All 15 Phase 3 runs (10,224 scored evaluations, zero execution errors) evaluated Diamond-Bench D2 (`936` items) and D4 (`300` items) with the conversation ledger disabled:

| Dataset | Model | Arm | Accuracy | Confident Wrong | Avg Rounds | Avg Prompt Tok | p50 / p95 ms | McNemar `p` vs Base SQL |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| D2 (936) | MB3-base | Baseline SQL (`sql`) | 870/936 (92.9%) | 6.9% | — | — | — | — |
| D2 (936) | MB3-base | `tdp_sql` | **926/936 (98.9%)** | **1.1%** | 2.38 | 1436.5 | 3263 / 7629 | `1.35e-11` |
| D2 (936) | MB3-base | `rag_v2` | 897/936 (95.8%) | 4.2% | **1.00** | **535.5** | **1681 / 2847** | `0.0101` |
| D2 (936) | MB3-base | `tdp_auto` | 902/936 (96.4%) | 3.5% | 1.02 | 546.1 | 1609 / 3065 | `0.0016` |
| D2 (936) | Qwen 3.8 27B | `tdp_sql` | **923/936 (98.6%)** | **1.4%** | 2.64 | 1612.8 | 7660 / 22769 | `1.73e-15` |
| D2 (936) | Qwen 3.8 27B | `tdp_auto` | 901/936 (96.3%) | 3.7% | 1.01 | 538.5 | 4202 / 11002 | `1.40e-5` |
| D2 (936) | Gemma 4 26B | `tdp_auto` | **900/936 (96.2%)** | **3.9%** | 1.01 | 534.5 | 1500 / 3475 | `2.40e-14` |
| D2 (936) | Gemma 4 26B | `tdp_sql` | 884/936 (94.4%) | 5.6% | 2.68 | 1449.3 | 3905 / 15142 | `2.06e-8` |
| D4 (300) | MB3-base | `rag_v2` | **299/300 (99.7%)** | **0.3%** | **1.00** | **534.6** | **3157 / 5876** | `2.22e-16` (`sql2`: `6.1e-5`) |
| D4 (300) | MB3-base | `tdp_sql` | **299/300 (99.7%)** | **0.3%** | 2.04 | 1402.9 | 5864 / 7898 | `3.11e-15` |
| D4 (300) | Gemma 4 26B | `rag_v2` | **298/300 (99.3%)** | **0.7%** | **1.01** | **525.2** | **4236 / 5789** | `9.27e-69` (`sql2`: `5.97e-53`) |
| D4 (300) | Qwen 3.8 27B | `rag_v2` | **299/300 (99.7%)** | **0.3%** | **1.00** | **522.4** | **9203 / 14504** | `4.85e-27` |
| D4 (300) | Qwen 3.8 27B | `tdp_sql` | 298/300 (99.3%) | 0.7% | 2.97 | 1901.3 | 23336 / 46127 | `1.18e-25` |
