# Workbench: departmental Staircases

`workbench_gen.py` grows one working conversation per department (Sales, Marketing, Finance, HR, Legal, Customer Success)
to a model's maximum context, with real `.xlsx`, `.docx` and `.pptx` files and Mermaid diagrams (org charts, process flows)
that are uploaded, revised and corrected along the way. Every step asks four kinds of task, each with its verbatim evidence:

| Format | What it asks |
|---|---|
| `short` | a fact, a table cell, a value that changed, a decision, a sum |
| `mc` | multiple choice A-D; the distractors include the superseded value and other records' values |
| `diagram` | who reports to whom after a reorg; which step follows another after a process change |
| `deliverable` | cowork edits: the current rows as CSV, a slide or summary with the current figures |

```sh
python3 workbench_gen.py --vertical all --out wb.jsonl --files-dir files/ --tokenizer tokenizer.json --max 256k
# or size it with the served model's own tokenizer: --tokenize-url http://127.0.0.1:8080
python3 ../staircase/staircase_client.py --server http://127.0.0.1:8080 --data wb.jsonl --out run.jsonl --label mymodel \
  --arms off,on,oracle --max-step 256k
python3 ../staircase/staircase_client.py --summarize run.jsonl      # per step, per type, per format
```

`--files-dir` writes the office files themselves (needs `openpyxl`, `python-docx`, `python-pptx`); without it only the
conversation is generated. Names, companies and numbers are fictional; `--company` sets the employer's name.

## Purchase-order submission gate

Run `python3 order_gate.py` here with one JSON object on stdin. The **host** supplies the immutable CSV strings `orders` and `register`, the requested `sku` and an integer `price` per unit. Put only the agent's two proposed file strings in `draft` as `revised.csv` and `decision.json`. Never let a model supply the reference files or price. Release only the returned file strings when the process exits successfully and `released` is true. Keep drafts in a private staging area until then. Failure returns diagnostics and exit code 1.

The order header is `sku,units,owner,state`. The register header is `id,sku,revision,status,measure,value,unit`. Each SKU has one order row. Only approved order records for that SKU at the highest approved revision in units of `each` authorize a change. Drafts and withdrawn records are ineligible. A conflict requires a hold citing all highest approved order records. Without an approved order, hold and cite the latest approved storage capacity records if available. The decision fields are `sku`, `action`, `units`, `change_dollars` and `sources`. This policy requires unsigned whole quantities and an integer unit price. Use a different policy for other schemas or revocation rules.

For in-process use, pass a repair callback to `submit(orders, register, sku, price, draft, repair)`. It receives diagnostics once and must return a fresh draft mapping. A second failure produces no approved files. Keep first-pass scores separate from repaired submissions. This gate is opt-in and does not intercept general proxy traffic.

Run `python3 -m unittest test_order_gate.py` in this directory.
