# Experimental PLE tool archive

Use a separate checkout or deployment of the patched proxy. From this directory run
`python prepare.py /path/to/original-harness /path/to/new-directory` to create
the two replacement files. Install them alongside the original harness's dependencies
in an isolated run. The adapter targets the December 2026 MB3 chat-completions harness for Moon-Beam PLE (`mb3-ple`).
Run `python -B -m unittest` here.

The proxy consumes the optional JSON field `ledger_tool_focus`. An empty array selects
tool semantics with the assignment alone. Up to three short additional strings select
retrieval queries. Clients omitting the field keep ordinary conversation semantics.
Use only for synthetic observation archives with the original instruction last and
a zero ledger window. A complete marked archive passes through intact when the full
request fits the default conservative 8K context estimate, the output cap is at most 4K tokens,
and at least 1K tokens remain for safety. Pass-through requires an explicit finite
generation cap. For a known single-slot upstream, set
`--ledger-tool-context 196608` alongside `--ctx 196608` and `-np 1` to allow longer
outputs. This operator setting replaces both defaults. It reserves the output cap
times the number of choices, 1,024 tokens for template overhead and one token per
serialized request byte. Use the actual per-slot capacity, accounting for any
context split or upstream limits. The estimate serializes the wrapped final request, including client
tool schemas, and rejects multimodal message content. Pass-through is declined when
memory, library, TDP, sticky evidence, or proxy tool schemas could add more context.
Other opted-in requests bypass the general minimum-text threshold and use focused
retrieval. Native recent tool rounds are bounded to 4K serialized bytes; clipped
results stay available in the untrusted archive. Older complete rounds are dropped
only after every chunk of their tool output is archived. Source, chunk position, and
content fingerprints deduplicate repeated reads while retaining identical rows and
changed versions. Failed commands are archived with their status and diagnostics.
Mixed or larger histories use focused retrieval. The heuristic reads recent quoted grep or rg patterns and
instruction clauses. It can miss searches inside programs. File hints may refer to
generated drafts or multiple files. They do not establish authority. Check the
logged x-terrabeam-ledger turn numbers against the corresponding request archive.

For an offline replay, set TB_AUX to the terrabeam auxiliary model cache and TB_REPLAY
to a private JSONL file with keys id, question, focus (string array), old and new
(arrays of chronological archive strings, excluding recent observations). Run
`cargo test --release -p terrabeam --no-default-features --features ort replay_tool_archive -- --ignored --nocapture`.
Output contains raw retrieved passages. Keep it local. The test uses the first
available auxiliary model revision, no generation, and a six-hit target.

## Evidence and completion experiments

Run `python prepare_variants.py focused candidate d` after preparing the focused
directory above. Copy the generated Python files alongside the existing harness
dependencies. Use c for evidence tracking, d for pricing, or e for pricing plus
progress reminders and one pre-submission review if time permits. The generation
and sampling settings stay with the caller. Use a separate session for every trial.

For d and e build the companion BeamStore encoder from the ple-tdp branch with
`cargo build --release --target x86_64-unknown-linux-musl -p beamstore --no-default-features --example ple_tdp`.
Install the resulting executable as `ple_tdp` next to serve.py in the harness
image. Calculations use Decimal on explicit claims. TDP carries the result table.
Source quotes, item coverage and units remain model supplied. A tool call can
validate a subset without covering the assignment. Check the harness logs for
actual usage before attributing any score change to the tool.

The progress variant tracks repeated result text and calls since an explicit
file edit. Shell writes and remote operations can go unrecognized. At most eight
reminders are issued. For assignments naming output/ the review checks for at
least one nonempty file there. Format, content and remote delivery require the
agent to verify them separately. No submission is rejected automatically.

## Automatic schedule review (experimental F arm)

With the companion schedule_audit.py installed in this directory, run
`python prepare_schedule.py focused candidate-f` using the same focused input
as C. Install the generated files with the original dependencies. The harness
keeps C's evidence tool and routes from the assignment only. A cost objective
alone does not trigger a pricing review. The routing rules target English USD
price schedules and may miss other phrasings.

For priced work the harness requests a source inventory and a separate draft
transcription automatically before accepting the first final answer. The
deterministic audit checks the draft against the first inventory. Its feedback
gets one revision cycle inside the original time and output limits. Near the
deadline the harness keeps the draft. Logs distinguish computed, unresolved,
incomplete and skipped checks. Both extractions are model supplied. An item
missing from both, an invented quote or a mistaken reading of a drawing can
survive this check. Scores must be measured on the final submitted files.

Extraction uses a separate system message and treats the original assignment
as reference data. One explicitly labeled JSON fence may be surrounded by
prose without competing arrays or objects. Invalid JSON or a wrong top-level
type gets at most one new attempt per stage while time permits. Truncated
responses and tool calls fail closed. If extraction fails, the harness retains
the existing draft. Logs include stage, attempt, length, fence count and error
offset without copying response text.

## Source-first schedule review

Build the trusted static beamstore example ple_tdp for the harness platform.
Run `python prepare_source.py focused candidate-source /path/to/ple_tdp` from
this directory. The experimental variant assumes a numbered estimate section,
assignment-named XLSX workbooks, one text PDF price schedule, and Python with
openpyxl and fitz in the task environment. Unsupported priced assignments are
reported as incomplete. Nonpricing assignments keep the existing tools.

The harness reads before drafting and retains the original inventory in the
session and system context. The schedule_reconcile tool resolves numeric unit
prices from the published rate ID, checks coverage and submitted claims, and
returns a TDP breakdown. A requested DOCX must contain the resulting amounts.
For DOCX tables, put each final label and its amount in the same row, such as
“Reconciled bond” in the first cell and “$2,000” in the next cell. Separate
label and amount rows are unsupported because their association is ambiguous.
This checks labeled numeric presence, not semantic placement. Reasons, citations,
measurements, applicability of rates, omissions from the plans and bond inputs
remain model decisions. After three reminders or at the deadline the harness
reports an incomplete run if reconciliation has not passed. PLE may still
grade any files saved in the task workspace. Report audit status separately.

### Recovery after repeated reconciliation failures

The source-first gate checkpoints a changed, readable requested DOCX before
retries. A verified checkpoint retains its matching proposal. Use
`update_rows` with complete rows keyed by ID to correct specific rows in
the last proposal, and supply fresh claims. Use `restore_last_valid` alone
to revalidate the last accepted calculation.

After eight identical failed proposals the gate requests a final correction
or an explicitly unverified draft. After ten it stops repeated calls and
runs the same recovery path. Recovery revalidates the saved calculation and
checks the memo before reporting reconciliation. If that fails, an existing
readable memo can be delivered with a visible UNVERIFIED DRAFT notice.
No memo or source values are synthesized. When no draft exists the run
remains incomplete. Report draft status separately from successful checks.
