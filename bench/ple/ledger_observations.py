"""Opt-in PLE adapter. Never run commands from an archive."""
import copy
import hashlib
import json
import re
from bisect import bisect_left
from collections.abc import Iterable

FILE = re.compile(r"[\w.-]+\.(?:pdf|xlsx?|csv|txt|docx?|pptx|json|dxf|md)\b", re.I)
SEARCH = re.compile(r"""\b(?:grep|rg)\s+(?:-[\w-]+\s+)*(['"])([^\n]{2,400}?)\1""")
OUTPUT = re.compile(r"\b(?:memo|report|table|letter|reply|spreadsheet|workbook|deliver|prepare|provide|calculate|give me|write|save)\b", re.I)
RULE = re.compile(r"\b(?:must|only|unless|except|if|use|price|round|require|verify|compare|check)\b", re.I)
MAX_NATIVE_TAIL_BYTES = 4_096
MAX_NATIVE_TOOL_RESULT_BYTES = 600


def _tool_args(call):
    args = call.get("function", {}).get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    return args if isinstance(args, dict) else {}


def _source_key(tool_name, args):
    spec = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{tool_name}\0{spec}".encode()).hexdigest()[:20]


def _normalized_output(tool_name, result):
    result = str(result)
    if tool_name == "bash":
        status, separator, body = result.partition("\n")
        # Only the harness's explicit status line is metadata. Raw stdout can
        # legitimately begin with arbitrary comma separated or prose content.
        if separator and re.fullmatch(r"exit code -?\d+", status):
            result = body if status == "exit code 0" else f"Command status: {status}\n{body}"
    if result.strip() in {"", "(no output)"}:
        result = "(no output)"
    return result


def _identity(tool_name, args, result):
    body = _normalized_output(tool_name, result)
    return _source_key(tool_name, args), hashlib.sha256(body.encode()).hexdigest()[:12]


def _call_identity(call):
    tool_name = call.get("function", {}).get("name", "tool")
    args = _tool_args(call)
    return tool_name, args, _source_key(tool_name, args)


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
    result = _normalized_output(tool_name, result)
    files = list(dict.fromkeys(FILE.findall(str(args.get("path") or args.get("command", "")))))[:3]
    label = ", ".join(files)[:95] or "unknown"
    source_key = _source_key(tool_name, args)
    revision_key = hashlib.sha256(result.encode()).hexdigest()[:12]
    header_template = (
        f"[{tool_name[:32]} | file hints: {label} | part 999999999999/999999999999, "
        f"source {source_key[:12]}, rev {revision_key}]\n"
    )
    # Stay inside ledger::WHOLE (600 bytes), repeating provenance on each unit.
    limit = 600 - len(header_template.encode())
    buf = None
    chunks = []
    def split_utf8(text, byte_limit):
        """Split without changing any bytes, including line endings."""
        part = ""
        size = 0
        for char in text:
            n = len(char.encode())
            if size + n > byte_limit and part:
                yield part
                part, size = "", 0
            part += char
            size += n
        if part:
            yield part

    # keepends is essential: each archive unit is serialized as its own user
    # message, so dropping the newline at a chunk boundary changes the source.
    for row in result.splitlines(keepends=True):
        if buf is not None and len((buf + row).encode()) > limit:
            chunks.append(buf)
            buf = None
        if len(row.encode()) > limit:
            if buf is not None:
                chunks.append(buf)
                buf = None
            pieces = list(split_utf8(row, limit))
            chunks.extend(pieces[:-1])
            row = pieces[-1] if pieces else ""
        if row:
            buf = row if buf is None else buf + row
    if buf is not None:
        chunks.append(buf)
    for ordinal, content in enumerate(chunks):
        content_key = hashlib.sha256(content.encode()).hexdigest()[:16]
        source_position = f"{source_key}:{revision_key}:{ordinal:08d}:{content_key}"
        header = f"[{tool_name[:32]} | file hints: {label}]\n"
        yield call_id, {
            "role": "user",
            "content": header + content,
            "_tb_archive_key": source_position,
            "_tb_source_key": source_key,
            "_tb_tool_name": tool_name[:32],
            "_tb_file_hints": label,
            "_tb_archive_body": content,
            "_tb_content_key": content_key,
            "_tb_revision_key": revision_key,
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
    if turns is not None:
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


def _all_tool_rounds(messages):
    """Collect tool rounds across user turns without replaying prior prose."""
    groups = []
    calls = {}
    for message_index, message in enumerate(messages):
        if message["role"] == "assistant":
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                continue
            # Keep the protocol linkage, but omit assistant text/reasoning from
            # previous turns. Only the latest user request belongs in the new
            # prompt; prior instructions must not be replayed as current ones.
            assistant = {"role": "assistant", "tool_calls": copy.deepcopy(tool_calls)}
            assistant["_tb_round_position"] = message_index
            assistant["_tb_call_positions"] = [[message_index, i] for i in range(len(tool_calls))]
            group = [assistant]
            groups.append(group)
            for tool_call in tool_calls:
                if tool_call.get("id") is not None:
                    calls.setdefault(tool_call["id"], []).append(group)
        elif message["role"] == "tool":
            pending = calls.get(message.get("tool_call_id"))
            if pending:
                group = pending.pop(0)
                group.append(copy.deepcopy(message))
    return groups


def _json_bytes(messages):
    visible = [
        {key: value for key, value in message.items() if not key.startswith("_tb_")}
        if isinstance(message, dict) else message
        for message in messages
    ]
    return len(json.dumps(visible, ensure_ascii=False, separators=(",", ":")).encode())


def bounded_agent_rounds(messages, turns=3, archived_call_ids=None):
    """Keep recent complete rounds inside a fixed budget; archive full clipped results separately."""
    groups = _all_tool_rounds(messages)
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
    def drop_oldest_archived_group():
        def complete(group):
            call_ids = {
                call.get("id")
                for message in group if message["role"] == "assistant"
                for call in message.get("tool_calls") or []
            }
            call_ids.update(msg.get("tool_call_id") for msg in group if msg["role"] == "tool")
            return all(call_id in archived_call_ids for call_id in call_ids)

        victim = next((index for index, group in enumerate(groups)
                       if complete(group)), None)
        if victim is None:
            return False
        dropped = groups.pop(victim)
        overflow_ids.update(msg.get("tool_call_id") for msg in dropped if msg["role"] == "tool")
        return True

    while len(groups) > turns:
        if not drop_oldest_archived_group():
            break
    while groups and _json_bytes([msg for group in groups for msg in group]) > MAX_NATIVE_TAIL_BYTES:
        if not drop_oldest_archived_group():
            break
    return [msg for group in groups for msg in group], overflow_ids


def _retain_incomplete_archived_calls(tail, archived_call_ids):
    """Keep native protocol for incomplete calls and all calls after the query."""
    retained = []
    live_call_ids = set()
    for message in tail:
        if message["role"] == "assistant":
            calls = message.get("tool_calls") or []
            incomplete = [call for call in calls if call.get("id") not in archived_call_ids]
            if incomplete:
                copied = copy.deepcopy(message)
                positions = message.get("_tb_call_positions") or []
                copied["_tb_call_positions"] = [
                    positions[index] if index < len(positions) else [message.get("_tb_round_position", -1), index]
                    for index, call in enumerate(calls)
                    if call.get("id") not in archived_call_ids
                ]
                copied["tool_calls"] = incomplete
                retained.append(copied)
                live_call_ids.update(call.get("id") for call in incomplete if call.get("id") is not None)
        elif message["role"] == "tool" and message.get("tool_call_id") in live_call_ids:
            retained.append(message)
    return retained


def wire_messages(messages, instruction, observations: Iterable):
    observations = [(call_id, copy.deepcopy(message)) for call_id, message in observations]
    archive_parts = {}
    for call_id, message in observations:
        expected = message.get("_tb_archive_count")
        ordinal = message.get("_tb_archive_ordinal")
        if not isinstance(expected, int) or not isinstance(ordinal, int):
            continue
        identity = (call_id, message.get("_tb_source_key"), message.get("_tb_revision_key"))
        entry = archive_parts.setdefault(identity, [expected, set()])
        if entry[0] != expected:
            entry[0] = -1
        entry[1].add(ordinal)
    complete_archive_identities = {
        identity for identity, (expected, ordinals) in archive_parts.items()
        if expected > 0 and ordinals == set(range(expected))
    }
    latest_user_index = max((i for i, msg in enumerate(messages) if msg["role"] == "user"), default=-1)
    call_positions = {}
    identity_positions = {}
    identity_round_positions = {}
    pending = {}
    historical_call_ids = set()
    call_id_counts = {}
    expected_by_id = {}
    for message_index, message in enumerate(messages):
        if message["role"] == "assistant":
            for call_index, call in enumerate(message.get("tool_calls") or []):
                call_id = call.get("id")
                if call_id is None:
                    continue
                tool_name, args, source = _call_identity(call)
                position = (message_index, call_index)
                call_positions[call_id] = position
                call_id_counts[call_id] = call_id_counts.get(call_id, 0) + 1
                if message_index < latest_user_index:
                    historical_call_ids.add(call_id)
                pending.setdefault(call_id, []).append((tool_name, args, source, position))
        elif message["role"] == "tool":
            call_id = message.get("tool_call_id")
            queue = pending.get(call_id)
            if queue:
                tool_name, args, source, position = queue.pop(0)
                _, revision = _identity(tool_name, args, message.get("content", ""))
                identity = (call_id, source, revision)
                expected_by_id.setdefault(call_id, set()).add(identity)
                identity_positions[identity] = position
                identity_round_positions[identity] = (position[0], 0)
    archived_call_ids = set()
    observed_ids = {identity[0] for identity in archive_parts}
    for call_id in observed_ids:
        expected = expected_by_id.get(call_id)
        complete = {identity for identity in complete_archive_identities if identity[0] == call_id}
        if expected:
            if expected.issubset(complete_archive_identities):
                archived_call_ids.add(call_id)
        elif call_id_counts.get(call_id, 0) <= 1:
            if complete:
                archived_call_ids.add(call_id)
        elif complete:
            archived_call_ids.add(call_id)
    # ID-level clipping and windowing cannot distinguish multiple occurrences.
    # Keep those native rounds unless all downstream bookkeeping becomes occurrence-aware.
    archived_call_ids.difference_update(call_id for call_id, count in call_id_counts.items() if count > 1)
    tail, overflow_ids = bounded_agent_rounds(messages, archived_call_ids=archived_call_ids)
    tail = _retain_incomplete_archived_calls(tail, archived_call_ids & historical_call_ids)
    recent_identities = set()
    recent_pending = {}
    for message in tail:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                call_id = call.get("id")
                if call_id is not None:
                    tool_name, args, source = _call_identity(call)
                    recent_pending.setdefault(call_id, []).append((tool_name, args, source))
        elif message["role"] == "tool":
            call_id = message.get("tool_call_id")
            queue = recent_pending.get(call_id)
            if queue:
                tool_name, args, source = queue.pop(0)
                _, revision = _identity(tool_name, args, message.get("content", ""))
                if call_id not in overflow_ids:
                    recent_identities.add((call_id, source, revision))
    system = [messages[0]] if messages and messages[0]["role"] == "system" else []
    latest_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), instruction)
    query = instruction
    if latest_user != instruction:
        query += "\n\nCurrent step:\n" + latest_user
    recent_keys = {
        m.get("_tb_archive_key")
        for cid, m in observations
        if (cid, m.get("_tb_source_key"), m.get("_tb_revision_key")) in recent_identities
        and m.get("_tb_archive_key") is not None
    }
    latest = {}
    for index, (call_id, message) in enumerate(observations):
        archive_key = message.get("_tb_archive_key")
        key = ("source", archive_key) if archive_key is not None else ("single", index)
        if archive_key not in recent_keys:
            latest[key] = (index, call_id, message, message.get("_tb_archive_ordinal", 0))
    archived_entries = sorted(latest.values(), key=lambda item: item[0])
    display_sources = {}
    source_revisions = {}
    # Keep revision labels even when the newest revision is represented in the
    # native tail and suppressed from the archive. Otherwise stale shared
    # chunks and trailing parts look like current file contents.
    for _, message in observations:
        source = message.get("_tb_source_key")
        display = (message.get("_tb_tool_name"), message.get("_tb_file_hints"))
        if source is not None:
            display_sources.setdefault(display, set()).add(source)
            source_revisions.setdefault(source, set()).add(message.get("_tb_revision_key"))
    for _, _, message, _ in archived_entries:
        if "_tb_archive_body" in message:
            source = message["_tb_source_key"]
            ordinal = message["_tb_archive_ordinal"]
            count = message["_tb_archive_count"]
            content_key = message["_tb_content_key"]
            revision = message["_tb_revision_key"]
            display = (message["_tb_tool_name"], message["_tb_file_hints"])
            labels = []
            if count > 1:
                labels.append(f"part {ordinal + 1}/{count}")
                labels.extend((f"source {source[:12]}", f"rev {revision[:12]}"))
            else:
                if len(display_sources.get(display, ())) > 1:
                    labels.append(f"source {source[:12]}")
                if len(source_revisions.get(source, ())) > 1:
                    labels.append(f"rev {revision[:12]}")
            suffix = " | " + ", ".join(labels) if labels else ""
            message["content"] = (
                f"[{message['_tb_tool_name']} | file hints: {message['_tb_file_hints']}{suffix}]\n"
                f"{message['_tb_archive_body']}"
            )
    prior_items = []
    current_items = []
    # Anchor archive-list positions to the actual native rounds when identities
    # survive in the request history. Keep all observation entries as anchors,
    # including partial parts that are suppressed from archive output.
    observation_anchors = []
    for observation_index, (call_id, message) in enumerate(observations):
        identity = (call_id, message.get("_tb_source_key"), message.get("_tb_revision_key"))
        position = identity_round_positions.get(identity)
        has_source_revision = identity[1] is not None or identity[2] is not None
        if position is None and not has_source_revision and call_id_counts.get(call_id, 0) == 1:
            position = call_positions.get(call_id)
        if position is not None:
            observation_anchors.append((observation_index, position))
    anchor_indexes = [index for index, _ in observation_anchors]

    for serial, (index, call_id, message, ordinal) in enumerate(archived_entries):
        identity = (call_id, message.get("_tb_source_key"), message.get("_tb_revision_key"))
        position = identity_positions.get(identity)
        has_source_revision = identity[1] is not None or identity[2] is not None
        if position is None and not has_source_revision and call_id_counts.get(call_id, 0) == 1:
            position = call_positions.get(call_id)
        if position is not None:
            sort_key = (position[0], position[1], 1, index, ordinal, serial)
        else:
            anchor_index = bisect_left(anchor_indexes, index)
            previous = observation_anchors[anchor_index - 1] if anchor_index else None
            following = observation_anchors[anchor_index] if anchor_index < len(observation_anchors) else None
            if following is not None:
                # Place missing older observations immediately before their next
                # surviving native round; never move them to the newest edge.
                sort_key = (following[1][0], following[1][1] - 1, 1, index, ordinal, serial)
            elif previous is not None:
                sort_key = (previous[1][0], previous[1][1] + 1, 1, index, ordinal, serial)
            else:
                # With no surviving identity anchor, preserve archive chronology
                # at the beginning of retained history rather than implying recency.
                sort_key = (-1, 0, 1, index, ordinal, serial)
        item = (sort_key, [message])
        prior_items.append(item)
    native_round = []
    round_serial = 0

    def append_native_round():
        nonlocal native_round, round_serial
        if not native_round:
            return
        assistant = native_round[0]
        ids = [call.get("id") for call in assistant.get("tool_calls") or []]
        position = assistant.get("_tb_round_position")
        if not isinstance(position, int):
            positions = [call_positions[cid] for cid in ids if cid in call_positions]
            position = min(positions)[0] if positions else fallback + round_serial
        position = (position, 0)
        item = ((position[0], position[1], 0, round_serial, 0), native_round)
        (prior_items if position[0] < latest_user_index else current_items).append(item)
        native_round = []
        round_serial += 1

    for message in tail:
        if message["role"] == "assistant":
            append_native_round()
            native_round = [message]
        elif native_round:
            native_round.append(message)
    append_native_round()

    prior = [message for _, group in sorted(prior_items, key=lambda item: item[0]) for message in group]
    current = [message for _, group in sorted(current_items, key=lambda item: item[0]) for message in group]
    result = [*system, *prior, {"role": "user", "content": query}, *current]
    for message in result:
        if isinstance(message, dict):
            for key in [key for key in message if key.startswith("_tb_")]:
                message.pop(key, None)
    return result
