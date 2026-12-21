# Automatic order review over MCP

Use this tool for a structured purchase-order packet with one target SKU and revision. The host owns the input and the two model endpoints. An MCP client calls `review_order` with an empty object. It cannot set prices, change the source or choose an endpoint. The tool only stages a proposal. It has no submission or write operation.

## Add the server

Build from this checkout using [the MCP installation instructions](../swarm/README.md). Start two local vLLM-compatible chat endpoints serving the Cowork and coordinator profiles under the model name `default`. Both must accept JSON Schema through `structured_outputs.json` and the `enable_thinking` chat template option. For a local smoke test without models, run

```sh
python3 examples/orders/smoke.py "$(command -v terrabeam)"
```

Replace both absolute paths and ports in this client configuration.

```json
{
  "mcpServers": {
    "order-review": {
      "command": "/absolute/path/to/terrabeam",
      "args": ["mcp", "--no-engram", "--order-source", "/absolute/path/to/order.json",
               "--cowork-port", "8101", "--swarm-port", "8102"]
    }
  }
}
```

The host reads [order.json](order.json) once at startup. Publish files atomically, restrict access to trusted hosts and restart the process for each new snapshot. Verify the returned SHA-256 against the intended input before using a proposal. An unchanged file hash cannot establish who authorized the document. Only configure trusted local endpoints. The model sees matching rows and the tool returns their decision and receipt.

## Routing and checks

- Up to 49,152 bytes of decoded register text use one Cowork call. Above that size two readers inspect pricing and amendments concurrently, then the coordinator receives both extracts and the matching rows. Set `--order-split-bytes` to adjust the threshold. This is a byte heuristic, independent of tokenizer or GPU capacity.
- The server filters by exact SKU before inference. A source reference must come from its own register. The deterministic checker independently selects current units, the one active price and the exact requested revision. It rejects unsupported units, missing or conflicting evidence, reader disagreement, incorrect citations and unauthorized changes.
- Only an approved revision permits an update. Draft and withdrawn revisions require a hold at the original units. The server recomputes the signed USD change using integer arithmetic. Use only `checked.delta` for the amount. The untrusted `proposed_delta` is retained for auditing model errors. Each operand is at most 999,999,999, so the largest product fits a signed 64-bit integer. It returns the proposed amount, checked fields, route, source hash and a complete BeamStore TDP frame. An incomplete model response or invalid result is an error. Never treat a tool error as a verified hold.
- The tool permits one review in flight per MCP server. It routes internal model calls directly with distinct worker headers. It does not persist the source rows in the swarm sharing directory.

## Input contract

Use UTF-8 JSON with `sku`, a positive integer `revision` and exactly four strings in `docs`. Start each string with the matching heading below, then put each row on its own line. Fields are whitespace-separated. The initial ID identifies the row within its register and SKU.

| Heading | Row |
|---|---|
| Order register | `O1 M17 current 28 units` |
| Price schedule | `P1 M17 active USD 19 per unit` |
| Amendments | `A1 M17 revision 12 requested 17 units` |
| Approval register | `R1 M17 revision 12 approved` |

Prices may be active or expired. Approval status must be approved, draft or withdrawn. IDs use 1–48 ASCII letters, digits, dots, hyphens or underscores. Quantities, revisions and whole USD unit prices are unsigned decimal integers up to 999,999,999 without leading zeros. The file limit is 32 MiB. Each selected register may contain at most 4096 bytes including its heading after identical duplicate lines are removed. Convert other formats using a trusted application before use. This tool does not parse free-form contracts or general spreadsheets.

## Multi-line finance workflow

Use the optional Python host helper [finance.py](finance.py) with a trusted complete snapshot and the BeamStore `ple_tdp` executable built with `cargo build -p beamstore --no-default-features --example ple_tdp`. The helper runs independently of the single-SKU MCP server. It has no write or approval operation.

```python
from finance import review

lines = [dict(sku="A", current=10, price_cents=25, discount_bp=1000, tax_bp=500,
              pack_size=6, current_revision=5,
              revisions=[dict(revision=5, status="approved", quantity=2, unit="pack")])]
receipt = review(lines, ask, "/trusted/path/to/ple_tdp")
```

Supply a host callback `ask(prompt)` that returns the model's raw JSON string. Each call receives a single arithmetic problem in individual units and USD cents. The host selects the highest revision per SKU, converts packs, and independently computes the correct signed gross change. No earlier approval survives a newer draft, withdrawal or supersession. If supplied, the trusted current_revision must match the latest snapshot revision. The host must ensure snapshot completeness and provenance. The model never chooses a price, revision, conversion factor or tax rule.

The input accepts one to five distinct SKUs. Price is per individual unit. The example policy rounds discount and then tax on the discounted subtotal to cents, half up per line. Reprice old and new quantities under the same terms. TDP detail rows hold the old booked and new absolute values. Only total/change is a signed net difference. A model mismatch sets requires_review. Never treat the result as an approval. A failed encoder or a changed or incomplete frame aborts the review. Run `python -m unittest test_finance` from this directory.
