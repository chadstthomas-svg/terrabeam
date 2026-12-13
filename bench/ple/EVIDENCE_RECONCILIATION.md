# Opt-in typed evidence reconciliation

`ple_evidence.py` exposes a deterministic Python standard-library function
tool for structured evidence rows. It does not answer benchmark questions or
interpret source prose. Evidence excerpts are returned as untrusted text for
the caller to inspect; they are never executed or treated as instructions.

The callable interface is `ple_evidence_reconcile(payload)`, and
`tool_schema("track")` or `tool_schema("validate_pricing")` returns an
OpenAI-compatible function tool schema with that exact mode allowed.

Each row has exactly these fields:

```json
{
  "row_id": "line-1",
  "field": "quantity",
  "value": "3",
  "unit": "ea",
  "source": "quote.pdf:p4",
  "evidence": "three units",
  "revision": 1,
  "precedence": 10,
  "fallback": false,
  "fixed": false,
  "exception": false
}
```

Supported fields are `quantity`, `unit_price`, `fixed_amount`, and `note`.
`booked_amount` is an optional extra property on a pricing exception row.
For pricing, use the same `row_id` for an item's quantity and unit price.
Quantity uses the exact unit token (`m`, `ea`, `box`, `LF`, etc.); the paired
price must use `USD/<that exact token>`. A `fixed_amount` is a full line amount
in `USD` and cannot be paired with quantity or unit price.
Reconciliation groups by `(row_id, field)`. Each source's latest revision is
considered. A non-fallback claim outranks a fallback claim, then greater
explicit precedence, then a fixed claim. Revision numbers are not compared
between different sources. Differing claims tied at the top are
reported as conflicts and left unselected. Identical top claims corroborate
each other; the lexical source identifier is selected to keep output stable.
Older revisions from a source are reported as superseded.

`track` returns selected evidence, superseded claims, conflicts, and exception
flags, with no calculations. `validate_pricing` accepts unsigned plain
decimal strings up to 80 characters and 30 fractional digits. Quantity has an
explicit unit token such as `m`, `ea`, `box`, or `LF`; unit price must use
`USD/<same token>` with exact spelling. Fixed and booked amounts use `USD`.
It uses `Decimal`, does no rounding,
conversion, tax, or inference, and returns decimal strings. A fixed amount is
already a line total and cannot be combined with quantity or unit price. An
exception flags and excludes the line from any total, which is then marked
incomplete. An optional `booked_amount` on an exception row carries an already
booked USD value without adding it to a new total. Missing price inputs and
incompatible combinations are explicit errors. Inputs are limited to 1000 rows;
malformed rows reject the whole payload, and values are never coerced. Arithmetic
precision is sized to retain every digit in the largest accepted product and total.

Run the focused unit tests with `python -B -m unittest test_ple_evidence.py`
from this directory.
