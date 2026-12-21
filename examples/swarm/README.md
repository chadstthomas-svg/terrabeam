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

## Route chat requests through the proxy

Send both `X-Terrabeam-Swarm: demo-001` and `X-Terrabeam-Agent: reader` on chat and memory requests. Keep a stable `X-Session-Id` per conversation. Terrabeam isolates the worker's memory, history and ledger even when two agents send identical prompts and session IDs. It removes the two routing headers before forwarding. Omit both for existing single-client behavior. Header values are routing hints, not authentication. A trusted gateway must assign them and prevent spoofing. MCP and proxy processes do not live-sync memory. Use the explicit handoff tools to share evidence.

## Serving capacity

The upstream must support the desired parallelism. MCP dispatch and proxy routing do not allocate inference slots. Use a dedicated swarm endpoint without single-slot disk caching. Requests tagged with swarm headers bypass Terrabeam's slot-zero disk restore and save. For an external llama-server with four parallel slots, provision enough total context for four workers and budget KV memory accordingly. Reduce concurrency when cache pressure causes preemption.
