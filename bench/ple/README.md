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
