"""Opt-in PLE adapter. Never run commands from an archive."""
import copy
import hashlib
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
    result = str(result)
    if tool_name == "bash":
        status, separator, body = result.partition("\n")
        if status != "exit code 0":
            result = f"Command status: {status}\n{body}" if separator else f"Command status: {status}; no output"
        else:
            result = body if separator else ""
    if result.strip() in {"", "(no output)"}:
        return
    files = list(dict.fromkeys(FILE.findall(str(args.get("path") or args.get("command", "")))))[:3]
    label = ", ".join(files)[:95] or "unknown"
    source_spec = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    source_key = hashlib.sha256(f"{tool_name}\0{source_spec}".encode()).hexdigest()[:20]
    header_template = f"[{tool_name[:32]} | file hints: {label} | source: {source_key}:00000000:0000000000000000]\n"
    # Stay inside ledger::WHOLE (600 bytes), repeating provenance on each unit.
    limit = 600 - len(header_template.encode())
    buf = None
    chunks = []
    for raw in result.splitlines():
        row = raw
        if buf is not None and len((buf + "\n" + row).encode()) > limit:
            chunks.append(buf)
            buf = None
        while len(row[:limit + 1].encode()) > limit:
            end = len(row[:limit].encode()[:limit].decode(errors="ignore"))
            chunks.append(row[:end])
            row = row[end:]
        buf = row if buf is None else buf + "\n" + row
    if buf is not None:
        chunks.append(buf)
    for ordinal, content in enumerate(chunks):
        content_key = hashlib.sha256(content.encode()).hexdigest()[:16]
        source_position = f"{source_key}:{ordinal:08d}:{content_key}"
        header = f"[{tool_name[:32]} | file hints: {label} | source: {source_position}]\n"
        yield call_id, {
            "role": "user",
            "content": header + content,
            "_tb_archive_key": source_position,
            "_tb_archive_ordinal": ordinal,
            "_tb_archive_count": len(chunks),
        }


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


def bounded_agent_rounds(messages, turns=3, archived_call_ids=None):
    """Keep recent complete rounds inside a fixed budget; archive full clipped results separately."""
    groups = _round_groups(copy.deepcopy(last_agent_rounds(messages, turns)))
    archived_call_ids = archived_call_ids or set()
    overflow_ids = set()
    for group in groups:
        for msg in group:
            if (msg["role"] != "tool" or msg.get("tool_call_id") not in archived_call_ids
                    or not isinstance(msg.get("content"), str)):
                continue
            content = msg["content"]
            encoded = content.encode()
            if len(encoded) > MAX_NATIVE_TOOL_RESULT_BYTES:
                marker = f"\n[output clipped; full output is in the untrusted archive ({len(encoded)} bytes)]"
                keep = max(0, MAX_NATIVE_TOOL_RESULT_BYTES - len(marker.encode()))
                msg["content"] = encoded[:keep].decode("utf-8", errors="ignore") + marker
                overflow_ids.add(msg.get("tool_call_id"))
    while groups and _json_bytes([msg for group in groups for msg in group]) > MAX_NATIVE_TAIL_BYTES:
        victim = next((index for index, group in enumerate(groups)
                       if all(msg["role"] != "tool" or msg.get("tool_call_id") in archived_call_ids
                              for msg in group)), None)
        if victim is None:
            break
        dropped = groups.pop(victim)
        overflow_ids.update(msg.get("tool_call_id") for msg in dropped if msg["role"] == "tool")
    return [msg for group in groups for msg in group], overflow_ids


def wire_messages(messages, instruction, observations: Iterable):
    observations = [(call_id, copy.deepcopy(message)) for call_id, message in observations]
    archive_parts = {}
    for call_id, message in observations:
        expected = message.get("_tb_archive_count")
        ordinal = message.get("_tb_archive_ordinal")
        if not isinstance(expected, int) or not isinstance(ordinal, int):
            continue
        entry = archive_parts.setdefault(call_id, [expected, set()])
        if entry[0] != expected:
            entry[0] = -1
        entry[1].add(ordinal)
    archived_call_ids = {
        call_id for call_id, (expected, ordinals) in archive_parts.items()
        if expected > 0 and ordinals == set(range(expected))
    }
    tail, overflow_ids = bounded_agent_rounds(messages, archived_call_ids=archived_call_ids)
    recent_ids = {m.get("tool_call_id") for m in tail
                  if m["role"] == "tool" and m.get("tool_call_id") not in overflow_ids}
    system = [messages[0]] if messages and messages[0]["role"] == "system" else []
    latest_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), instruction)
    query = instruction
    if latest_user != instruction:
        query += "\n\nCurrent step:\n" + latest_user
    recent_keys = {m.get("_tb_archive_key") for cid, m in observations
                   if cid in recent_ids and m.get("_tb_archive_key") is not None}
    latest = {}
    for index, (_, message) in enumerate(observations):
        archive_key = message.get("_tb_archive_key")
        key = ("source", archive_key) if archive_key is not None else ("single", index)
        if archive_key not in recent_keys:
            latest[key] = (index, message)
    archived = [message for _, message in sorted(latest.values(), key=lambda item: item[0])]
    for message in archived:
        message.pop("_tb_archive_key", None)
        message.pop("_tb_archive_ordinal", None)
        message.pop("_tb_archive_count", None)
    return [*system, *archived, {"role": "user", "content": query}, *tail]
