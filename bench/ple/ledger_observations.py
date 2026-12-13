"""Opt-in PLE adapter. Never run commands from an archive."""
import copy
import json
import re
from collections.abc import Iterable

FILE = re.compile(r"[\w.-]+\.(?:pdf|xlsx?|csv|txt|docx?|pptx|json|dxf|md)\b", re.I)
SEARCH = re.compile(r"""\b(?:grep|rg)\s+(?:-[\w-]+\s+)*(['"])([^\n]{2,400}?)\1""")
OUTPUT = re.compile(r"\b(?:memo|report|table|letter|reply|spreadsheet|workbook|deliver|prepare|provide|calculate|give me|write|save)\b", re.I)
RULE = re.compile(r"\b(?:must|only|unless|except|if|use|price|round|require|verify|compare|check)\b", re.I)
MAX_NATIVE_TAIL_BYTES = 4_096
MAX_NATIVE_TOOL_RESULT_BYTES = 600


def focus(instruction, commands):
    """Route multi-clause deliverables. Never add the routing queries to the prompt."""
    clauses = [c.strip() for c in re.split(r'(?<=[.!?])\s+|[;\n]', instruction) if c.strip()]
    # A requested destination describes packaging, rarely what to look up.
    clauses = [c for c in clauses if not re.search(
        r"/filesystem/|submission\.zip|creating that directory|^save (?:it|the files|as)\b", c, re.I)]
    outputs = [c for c in clauses if OUTPUT.search(c)]
    if len(clauses) < 2 or not outputs:
        return []
    rules = [c for c in clauses if RULE.search(c) and c not in outputs]
    for command in reversed(commands):
        matches = SEARCH.findall(command)
        if matches:
            terms = ' '.join(dict.fromkeys(re.findall(r'[\w.-]{3,}', matches[-1][1].lower())))
            if terms:
                return list(dict.fromkeys([terms[:180], outputs[0][:240], (rules or outputs)[-1][:240]]))
    return list(dict.fromkeys(c[:240] for c in (outputs[0], *(rules[:1]), outputs[-1])))


def routing(messages, instruction):
    commands = []
    for msg in last_agent_rounds(messages):
        for call in msg.get("tool_calls") or []:
            args = call.get("function", {}).get("arguments", {})
            try:
                if isinstance(args, str):
                    args = json.loads(args)
            except ValueError:
                continue
            if isinstance(args, dict) and isinstance(args.get("command"), str):
                commands.append(args["command"])
    return focus(instruction, commands)


def observation_chunks(tool_name, args, result, call_id):
    if tool_name in {"write_file", "edit_file", "mcp_find"} or result.startswith("error:"):
        return
    if tool_name == "bash":
        status, _, result = result.partition("\n")
        if status != "exit code 0":
            return
    if result.strip() in {"", "(no output)"}:
        return
    files = list(dict.fromkeys(FILE.findall(str(args.get("path") or args.get("command", "")))))[:3]
    label = ", ".join(files)[:95] or "unknown"
    header = f"[{tool_name[:32]} | file hints: {label}]\n"
    # Stay inside ledger::WHOLE (600 bytes), repeating provenance on each unit.
    limit = 600 - len(header.encode())
    buf = None
    for raw in result.splitlines():
        row = raw
        if buf is not None and len((buf + "\n" + row).encode()) > limit:
            yield call_id, {"role": "user", "content": header + buf}
            buf = None
        while len(row[:limit + 1].encode()) > limit:
            end = len(row[:limit].encode()[:limit].decode(errors="ignore"))
            yield call_id, {"role": "user", "content": header + row[:end]}
            row = row[end:]
        buf = row if buf is None else buf + "\n" + row
    if buf is not None:
        yield call_id, {"role": "user", "content": header + buf}


def last_agent_rounds(messages, turns=3):
    """Keep complete recent assistant/tool rounds, with no orphan tool results."""
    cutoff = max((i for i, msg in enumerate(messages) if msg["role"] == "user"), default=-1)
    tail = messages[cutoff + 1:]
    starts = [i for i, msg in enumerate(tail) if msg["role"] == "assistant"]
    if not starts:
        return []
    tail = tail[starts[max(0, len(starts) - turns)]:]
    tool_ids = set()
    result = []
    for msg in tail:
        if msg["role"] == "assistant":
            tool_ids = {call["id"] for call in msg.get("tool_calls") or []}
            result.append(msg)
        elif msg["role"] == "tool" and msg.get("tool_call_id") in tool_ids:
            result.append(msg)
    return result


def _round_groups(tail):
    groups = []
    current = []
    for msg in tail:
        if msg["role"] == "assistant":
            if current:
                groups.append(current)
            current = [msg]
        elif current:
            current.append(msg)
    if current:
        groups.append(current)
    return groups


def _json_bytes(messages):
    return len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode())


def bounded_agent_rounds(messages, turns=3):
    """Keep recent complete rounds inside a fixed budget; archive full clipped results separately."""
    groups = _round_groups(copy.deepcopy(last_agent_rounds(messages, turns)))
    overflow_ids = set()
    for group in groups:
        for msg in group:
            if msg["role"] != "tool" or not isinstance(msg.get("content"), str):
                continue
            content = msg["content"]
            encoded = content.encode()
            if len(encoded) > MAX_NATIVE_TOOL_RESULT_BYTES:
                marker = f"\n[output clipped; full output is in the untrusted archive ({len(encoded)} bytes)]"
                keep = max(0, MAX_NATIVE_TOOL_RESULT_BYTES - len(marker.encode()))
                msg["content"] = encoded[:keep].decode("utf-8", errors="ignore") + marker
                overflow_ids.add(msg.get("tool_call_id"))
    while groups and _json_bytes([msg for group in groups for msg in group]) > MAX_NATIVE_TAIL_BYTES:
        dropped = groups.pop(0)
        overflow_ids.update(msg.get("tool_call_id") for msg in dropped if msg["role"] == "tool")
    return [msg for group in groups for msg in group], overflow_ids


def wire_messages(messages, instruction, observations: Iterable):
    observations = list(observations)
    tail, overflow_ids = bounded_agent_rounds(messages)
    recent_ids = {m.get("tool_call_id") for m in tail
                  if m["role"] == "tool" and m.get("tool_call_id") not in overflow_ids}
    system = [messages[0]] if messages and messages[0]["role"] == "system" else []
    latest_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), instruction)
    query = instruction
    if latest_user != instruction:
        query += "\n\nCurrent step:\n" + latest_user
    recent = {m["content"] for cid, m in observations if cid in recent_ids}
    latest = {}
    for index, (_, message) in enumerate(observations):
        if message["content"] not in recent:
            latest[message["content"]] = (index, message)
    archived = [message for _, message in sorted(latest.values(), key=lambda item: item[0])]
    return [*system, *archived, {"role": "user", "content": query}, *tail]
