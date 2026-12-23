# Terrabeam for a swarm

Use one local MCP process per worker. The host chooses a fresh run ID per task and a unique agent ID per worker. Each process has private notes and can exchange specific evidence revisions with peers in the same run. No model, GPU or library download is needed for this example.

## Install from this checkout

```sh
cargo install --locked --path crates/terrabeam --no-default-features --root "$HOME/.local/terrabeam-swarm"
export PATH="$HOME/.local/terrabeam-swarm/bin:$PATH"
terrabeam mcp --help
python3 examples/swarm/smoke.py "$(command -v terrabeam)"
python3 examples/swarm/proxy_smoke.py "$(command -v terrabeam)"
```

The minimal build omits the optional ORT and DuckDB features. For the full build omit `--no-default-features`. Existing binaries without `--swarm-id` need updating.

## Add the MCP server

Copy the relevant entry from [mcp.json](mcp.json) into each worker's MCP configuration. Use an absolute binary path if the app does not inherit your shell PATH. Both entries together are useful for a trusted local demo. Limit each worker to its own entry in a real run. In Codex TOML the reader entry is

```toml
[mcp_servers.terrabeam_reader]
command = "terrabeam"
args = ["mcp", "--no-engram", "--memory", "session", "--swarm-id", "demo-001", "--agent-id", "reader"]
```

For Claude Code, register one worker with

```sh
claude mcp add terrabeam-reader -- terrabeam mcp --no-engram --memory session --swarm-id demo-001 --agent-id reader
```

Replace `--no-engram` with `--pack agent` for library search. Add `--sql-catalog /absolute/path/manifest.toml` for TDP. Omit `--memory session` to disable private notes. The handoff tools still persist their own data.

## Hand off a revision

1. Reader calls `swarm_publish` with `{"revision":"order42-r1","evidence":"Sheet Orders, row 42, 18 units. Approval pending."}`.
2. Wait for success. Reviewer calls `swarm_read` with `{"agent":"reader","revision":"order42-r1"}`. Check the source independently before acting.
3. A retry with identical redacted text succeeds. Changed evidence needs a new revision. Read the exact revision that was checked. Evidence never grants permission to edit.

Use 1–96 ASCII letters, digits, dots, underscores or hyphens for IDs and revisions. Evidence is limited to 8192 UTF-8 bytes. The server accepts up to 16 outstanding tool calls and responses can arrive out of order. Wait for dependent writes. Handoffs use atomic hard links on a shared local filesystem under `TERRABEAM_HOME/swarm` and persist until removed. Use a dedicated home per trust boundary with restrictive permissions and clean it up after the run. Use one writer per worker for private notes, which are cached per process. Never publish secrets. Credential redaction is best effort.

## Vote before acting

One worker's answer can be a confident mistake. Give the same items to several workers, have each answer alone, and let Terrabeam compare the answers. Start every worker in the run with the same `--voters` list (see [vote.json](vote.json), one entry per worker). Agents on the list can vote. Any other agent, such as a lead, can only read the result.

1. The host gives each voter the same task, the same item names (`line 1`, `line 2`) and a ballot name (`order42-r1`). Ask for exact IDs or values, because answers are compared as text.
2. Each voter calls `swarm_vote` with `{"ballot":"order42-r1","votes":[{"item":"line 1","answer":"P7","evidence":"row 12, 18 units"}]}`. A ballot is final. A voter that could not finish sends an empty `votes` list.
3. The lead calls `swarm_tally` with `{"ballot":"order42-r1"}`. Until everyone has voted it only says who is missing. If a voter crashed, the lead adds `"close":true`. The absence counts against agreement.
4. Act on each item by its status. **agreed**: every voter gave the same answer. **check**: a majority did, so verify it against the source. **split**: no majority, so work it out again.

Test on 300 generated catalog-matching tasks, using one 3B reasoning model at its normal sampling settings. The rates count every requested line. The majority answer was used throughout, with no second look at disagreements.

| | One attempt | 5 votes |
|---|---|---|
| Wrong matches | 17.1% | 9.0% |
| Correct lines | 74.9% | 89.2% |
| Fully correct tasks | 56.1% | 75.3% |

Among lines where the vote claimed a match, it was wrong on 2 of 168 when all five agreed, 24 of 244 with three or four, and 34 of 57 with two or fewer. Three votes gave 13.0% wrong matches against 18.0% for one attempt. Cost grows with the number of voters. Other models and tasks may differ.

Agreement is not proof. Workers on the same model can share a mistake, and it is never approval to act. Votes and results stay under `TERRABEAM_HOME/swarm` with the handoff notes. Test an install with `python3 examples/swarm/vote_smoke.py "$(command -v terrabeam)"`.

## Vote in one call

`swarm_ask` runs the whole vote itself. It sends one question to a model endpoint several times in parallel, counts the answers with the same rules as `swarm_tally`, and returns each item as **agreed**, **check** or **split**. Use it when one agent works alone or may forget to vote. It needs no swarm IDs.

```sh
terrabeam mcp --no-engram --vote-url http://127.0.0.1:8090/v1 --votes 5 --source-dir /path/to/task/files
```

The agent then calls

```json
{"task":"For each line give the ID of the cheapest record that meets every requirement. ...","items":["line 1","line 2"],"files":["records.jsonl"]}
```

- **Files.** `--source-dir` lets a question include text files from that folder, so the agent does not retype records. Paths and links that lead outside it are refused. It is off by default.
- **Quote checks.** When an included file holds JSON, JSON Lines, CSV or TSV records, each answer must quote the values it relied on. Terrabeam compares them with the record. An answer that misquotes its record does not count and is listed under `rejected`. Sampling starts with two answers and stops once two checked answers agree on every item, up to `--votes`. Without records, all `--votes` answers are taken.
- **Endpoint.** Only the host sets it. Set `TERRABEAM_VOTE_KEY` if it needs a bearer token. The question and files are sent there.
- **Sampling.** Each answer uses a different seed and the server's own temperature unless you set `--vote-temperature`. If all replies come back word for word the same, nothing is marked agreed and the result carries a warning.
- **Failures.** An answer that is cut off, unreadable or late counts as a missing vote, never as agreement.
- **Time.** A call lasts as long as its slowest answer, which can be minutes for a reasoning model. Raise the tool timeout in your MCP client, or lower `--vote-timeout`. One question runs at a time.

Test an install with `python3 examples/swarm/ask_smoke.py "$(command -v terrabeam)"`.

## Check quoted values

A model can reason well from a value it misread, often writing down the value it was looking for. `check_quotes` compares quoted values with the source records. It uses no model, so it is instant and works without voting:

```sh
terrabeam mcp --no-engram --source-dir /path/to/task/files
```

```json
{"files":["parts.jsonl"],"claims":[{"id":"P7","values":{"maker":"Vantiq","stock":18}}]}
```

```json
{"ok":false,"claims":[{"id":"P7","ok":false,"problems":[{"field":"maker","quoted":"Vantiq","record":"Orrin"}]}]}
```

It confirms what the record says, not whether the record meets the request. A requirement the model never quotes is not checked.

## Route chat requests through the proxy

Send both `X-Terrabeam-Swarm: demo-001` and `X-Terrabeam-Agent: reader` on chat and memory requests. Keep a stable `X-Session-Id` per conversation. Terrabeam isolates the worker's memory, history and ledger even when two agents send identical prompts and session IDs. It removes the two routing headers before forwarding. Omit both for existing single-client behavior. Header values are routing hints, not authentication. A trusted gateway must assign them and prevent spoofing. MCP and proxy processes do not live-sync memory. Use the explicit handoff tools to share evidence.

## Serving capacity

The upstream must support the desired parallelism. MCP dispatch and proxy routing do not allocate inference slots. Use a dedicated swarm endpoint without single-slot disk caching. Requests tagged with swarm headers bypass Terrabeam's slot-zero disk restore and save. For an external llama-server with four parallel slots, provision enough total context for four workers and budget KV memory accordingly. Reduce concurrency when cache pressure causes preemption.
