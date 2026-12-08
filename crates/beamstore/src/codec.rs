//! Zero-latency `IngestCodec`: converts HTTP/OpenAI tool JSON, MCP JSON-RPC params, or raw SQL strings
//! into a borrowed `TdpFrame<'a>`.

use crate::frame::{LatencyBudget, TdpFrame, TdpOp, WireFormat};
use std::borrow::Cow;

pub struct IngestCodec;

impl IngestCodec {
    /// Parse a borrowed JSON or raw byte slice into a `TdpFrame<'a>`.
    /// Fast path extracts fields cleanly without intermediate DOM cloning for payload bytes.
    pub fn decode<'a>(
        raw: &'a [u8],
        source_fmt: WireFormat,
        target_fmt: WireFormat,
        budget: LatencyBudget,
        request_id: &'a str,
    ) -> TdpFrame<'a> {
        let trimmed = trim_ascii(raw);
        if trimmed.starts_with(b"{") {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(trimmed) {
                let op = v
                    .get("op")
                    .and_then(|x| x.as_str())
                    .map(TdpOp::from_str_lossy)
                    .unwrap_or_else(|| {
                        if v.get("query").is_some() || v.get("sql").is_some() {
                            TdpOp::Sql
                        } else if v.get("entity").is_some() || v.get("name").is_some() {
                            TdpOp::Resolve
                        } else {
                            TdpOp::Schema
                        }
                    });
                let payload_str = v
                    .get("query")
                    .or_else(|| v.get("sql"))
                    .or_else(|| v.get("entity"))
                    .or_else(|| v.get("name"))
                    .or_else(|| v.get("table"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let entity_hint = v
                    .get("entity")
                    .or_else(|| v.get("table"))
                    .and_then(|x| x.as_str())
                    .map(|s| Cow::Owned(s.to_string()));
                return TdpFrame {
                    op,
                    payload: Cow::Owned(payload_str.into_bytes()),
                    entity_hint,
                    source_fmt,
                    target_fmt,
                    budget,
                    request_id,
                };
            }
        }
        // Raw borrowed slice (zero-copy)
        TdpFrame {
            op: TdpOp::Sql,
            payload: Cow::Borrowed(trimmed),
            entity_hint: None,
            source_fmt,
            target_fmt,
            budget,
            request_id,
        }
    }

    pub fn from_tool_value<'a>(
        args: &serde_json::Value,
        target_fmt: WireFormat,
        budget: LatencyBudget,
        request_id: &'a str,
    ) -> TdpFrame<'a> {
        let op = args
            .get("op")
            .and_then(|x| x.as_str())
            .map(TdpOp::from_str_lossy)
            .unwrap_or_else(|| {
                if args.get("query").is_some() || args.get("sql").is_some() {
                    TdpOp::Sql
                } else if args.get("entity").is_some() || args.get("name").is_some() {
                    TdpOp::Resolve
                } else {
                    TdpOp::Schema
                }
            });
        let payload = args
            .get("query")
            .or_else(|| args.get("sql"))
            .or_else(|| args.get("entity"))
            .or_else(|| args.get("name"))
            .or_else(|| args.get("table"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let entity_hint = args
            .get("entity")
            .or_else(|| args.get("table"))
            .and_then(|x| x.as_str())
            .map(|s| Cow::Owned(s.to_string()));
        TdpFrame {
            op,
            payload: Cow::Owned(payload.into_bytes()),
            entity_hint,
            source_fmt: WireFormat::Json,
            target_fmt,
            budget,
            request_id,
        }
    }
}

fn trim_ascii(mut b: &[u8]) -> &[u8] {
    while let Some((first, rest)) = b.split_first() {
        if first.is_ascii_whitespace() {
            b = rest;
        } else {
            break;
        }
    }
    while let Some((last, rest)) = b.split_last() {
        if last.is_ascii_whitespace() {
            b = rest;
        } else {
            break;
        }
    }
    b
}
