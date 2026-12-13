import unittest
import ledger_observations as lo


def chunks(result, cid="1"):
    return list(lo.observation_chunks("bash", {"command": "cat price.csv"}, result, cid))


class Tests(unittest.TestCase):
    def test_archive(self):
        for body in ("exit code 0\n(no output)", "exit code 0\n"):
            empty = chunks(body)
            self.assertEqual(len(empty), 1)
            self.assertIn("(no output)", empty[0][1]["content"])
        failed = chunks("exit code 2\nmissing")
        self.assertIn("Command status: exit code 2", failed[0][1]["content"])
        self.assertIn("missing", failed[0][1]["content"])
        error = list(lo.observation_chunks("read_file", {"path": "A.txt"}, "error: timeout", "err"))
        self.assertIn("error: timeout", error[0][1]["content"])
        rows = chunks("exit code 0\n" + "深" * 700 + "\npipe $56")
        self.assertTrue(all(len(m["content"].encode()) <= 600 for _, m in rows))
        self.assertTrue(all("price.csv" in m["content"] for _, m in rows))
        self.assertEqual(sum(m["content"].count("深") for _, m in rows), 700)
        self.assertIn("pipe $56", rows[-1][1]["content"])
        repeated = chunks("exit code 0\n" + "valve,2,USD 9\n" * 100)
        self.assertEqual(len(repeated), 3)
        prompt = lo.wire_messages([], "sum the rows", repeated)
        self.assertEqual(sum(m["content"].count("valve,2,USD 9") for m in prompt[:-1]), 100)

    def test_preserves_whitespace(self):
        rows = chunks("exit code 0\n  group:\n\n    price: USD 9\ncode    stays    spaced")
        text = "\n".join(message["content"] for _, message in rows)
        self.assertIn("\n  group:\n\n    price: USD 9\ncode    stays    spaced", text)

    def test_archive_preserves_exact_line_terminators_through_wire(self):
        for body in ("A" * 496 + "\nB", "A" * 497 + "B", "first\r\nsecond\n", "ends with newline\n"):
            records = list(lo.observation_chunks("read_file", {"path": "A.txt"}, body, "wire"))
            wire = lo.wire_messages([], "task", records)
            serialized_body = "".join(message["content"].split("\n", 1)[1] for message in wire[:-1])
            self.assertEqual(serialized_body, body)
            self.assertTrue(all(len(message["content"].encode()) <= 600 for message in wire[:-1]))

    def test_bash_stdout_is_not_misread_as_status(self):
        for stdout in ("valve,2,USD 9", "exit code unknown\nvalve,2,USD 9"):
            record = chunks(stdout)[0][1]["content"].split("\n", 1)[1]
            self.assertEqual(record, stdout)
        status = chunks("exit code 2\nvalve,2,USD 9")[0][1]["content"].split("\n", 1)[1]
        self.assertEqual(status, "Command status: exit code 2\nvalve,2,USD 9")

    def test_recent(self):
        archive = chunks("exit code 0\nvalve") + chunks("exit code 0\nvalve", "2")
        self.assertEqual(len(lo.wire_messages([], "task", archive)), 2)
        self.assertEqual(lo.wire_messages([], "task", iter(archive)),
                         lo.wire_messages([], "task", archive))
        tail = [{"role": "user", "content": "task"},
                {"role": "assistant", "tool_calls": [{"id": "2"}]},
                {"role": "tool", "tool_call_id": "2", "content": "valve"}]
        prompt = lo.wire_messages(tail, "task", archive)
        self.assertEqual(prompt[-3:], tail)
        self.assertTrue(any("valve" in message.get("content", "") for message in prompt))
        user_index = prompt.index({"role": "user", "content": "task"})
        self.assertTrue(all("file hints:" not in message.get("content", "") for message in prompt[user_index + 1:]))

    def test_reused_call_ids_keep_each_tool_round_and_source_position_distinct(self):
        a_call = {"id": "reused", "function": {"name": "read_file", "arguments": {"path": "/docs/A.txt"}}}
        b_call = {"id": "reused", "function": {"name": "read_file", "arguments": {"path": "/docs/B.txt"}}}
        a_result = "Estimate from A: USD 11"
        b_result = "Estimate from B: USD 22"
        messages = [
            {"role": "user", "content": "Original assignment."},
            {"role": "assistant", "tool_calls": [a_call]},
            {"role": "tool", "tool_call_id": "reused", "content": a_result},
            {"role": "user", "content": "Follow-up."},
            {"role": "assistant", "tool_calls": [b_call]},
            {"role": "tool", "tool_call_id": "reused", "content": b_result},
        ]
        observations = [
            *lo.observation_chunks("read_file", {"path": "/docs/A.txt"}, a_result, "reused"),
            *lo.observation_chunks("read_file", {"path": "/docs/B.txt"}, b_result, "reused"),
        ]
        result = lo.wire_messages(messages, "Original assignment.", observations)
        self.assertEqual([m["role"] for m in result], ["assistant", "tool", "user", "assistant", "tool"])
        self.assertIn("Estimate from A: USD 11", result[1]["content"])
        self.assertIn("Current step:\nFollow-up.", result[2]["content"])
        self.assertEqual(result[3]["tool_calls"][0]["id"], "reused")
        self.assertIn("Estimate from B: USD 22", result[4]["content"])
        self.assertEqual(result[4]["tool_call_id"], "reused")

    def test_old_complete_revision_cannot_authorize_clipping_current_partial_revision(self):
        old_body = "A historical revision."
        current_body = "current diagnostic " * 100
        current_call = {"id": "reused", "function": {
            "name": "read_file", "arguments": {"path": "/docs/B.txt"}
        }}
        messages = [
            {"role": "user", "content": "Current assignment."},
            {"role": "assistant", "tool_calls": [current_call]},
            {"role": "tool", "tool_call_id": "reused", "content": current_body},
        ]
        old = list(lo.observation_chunks("read_file", {"path": "/docs/A.txt"}, old_body, "reused"))
        current = list(lo.observation_chunks("read_file", {"path": "/docs/B.txt"}, current_body, "reused"))
        self.assertGreater(len(current), 1)
        result = lo.wire_messages(messages, "Current assignment.", [*old, current[0]])
        native = next(message for message in result if message.get("tool_call_id") == "reused")
        self.assertEqual(native["content"], current_body)
        old_archive = next(message for message in result if "A historical revision." in message.get("content", ""))
        self.assertIn("A.txt", old_archive["content"])
        self.assertFalse(any("current diagnostic" in message.get("content", "") for message in result
                             if message.get("role") == "user" and "file hints:" in message.get("content", "")))

    def test_archive_order_uses_last_occurrence(self):
        a = {"role": "user", "content": "A latest", "_tb_archive_key": "A:0"}
        b = {"role": "user", "content": "B latest", "_tb_archive_key": "B:0"}
        result = lo.wire_messages([], "task", [("1", a), ("2", b), ("3", a)])
        self.assertEqual([m["content"] for m in result[:-1]], ["B latest", "A latest"])
        self.assertTrue(all("_tb_archive_key" not in m for m in result))

    def test_repeated_reads_deduplicate_by_source_position(self):
        a1 = chunks("exit code 0\n" + "A row\n" * 3, "a1")
        b = list(lo.observation_chunks("bash", {"command": "cat B.txt"}, "exit code 0\nB row", "b"))
        a2 = chunks("exit code 0\n" + "A row\n" * 3, "a2")
        result = lo.wire_messages([], "task", [*a1, *b, *a2])
        self.assertEqual([m["content"].split("\n", 1)[1] for m in result[:-1]], ["B row", "A row\nA row\nA row\n"])

        old = list(lo.observation_chunks("bash", {"command": "cat A.txt"}, "exit code 0\nA version 1", "old"))
        other = list(lo.observation_chunks("bash", {"command": "cat B.txt"}, "exit code 0\nB version", "other"))
        new = list(lo.observation_chunks("bash", {"command": "cat A.txt"}, "exit code 0\nA version 2", "new"))
        versions = lo.wire_messages([], "task", [*old, *other, *new])
        self.assertEqual([m["content"].split("\n", 1)[1] for m in versions[:-1]],
                         ["A version 1", "B version", "A version 2"])
        headers = [m["content"].split("\n", 1)[0] for m in versions[:-1]]
        self.assertIn("rev ", headers[0])
        self.assertEqual(headers[1], "[bash | file hints: B.txt]")
        self.assertIn("rev ", headers[2])

    def test_reread_preserves_whole_result_revision_boundaries(self):
        args = {"path": "A.txt"}
        old = list(lo.observation_chunks("read_file", args, "x" * 2_000, "old"))
        self.assertGreater(len(old), 1)
        # A later read contains exactly the old first chunk, while the rest of
        # the previous result is stale. All chunks must retain their revision.
        new_body = old[0][1]["_tb_archive_body"]
        new = list(lo.observation_chunks("read_file", args, new_body, "new"))
        self.assertEqual(len(new), 1)
        combined = lo.wire_messages([], "task", [*old, *new])[:-1]
        self.assertEqual(len(combined), len(old) + len(new))
        headers = [item["content"].split("\n", 1)[0] for item in combined]
        self.assertTrue(all("rev " in header for header in headers))
        self.assertTrue(all(f"part {index + 1}/{len(old)}" in headers[index]
                            for index in range(len(old))))
        self.assertTrue(headers[-1].endswith("rev " + new[0][1]["_tb_revision_key"][:12] + "]"))

        # If the shorter reread is still represented by the native tail, only
        # Archived history and its current native tool linkage both remain.
        native = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "tool_calls": [{"id": "new", "function": {"name": "read_file", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "new", "content": new_body},
        ]
        retained = lo.wire_messages(native, "task", [*old, *new])
        archived = [item for item in retained if item.get("role") == "user" and "file hints:" in item["content"]]
        self.assertEqual(len(archived), len(old))
        self.assertTrue(any(item.get("tool_call_id") == "new" for item in retained))
        self.assertTrue(all("rev " in item["content"].split("\n", 1)[0] for item in archived))

    def test_simple_single_chunk_reads_keep_clean_pre_revision_wire(self):
        observations = []
        expected = []
        for index in range(4):
            path = f"/docs/file{index}.txt"
            body = f"contents {index}"
            observations.extend(lo.observation_chunks("read_file", {"path": path}, body, str(index)))
            expected.append({
                "role": "user",
                "content": f"[read_file | file hints: file{index}.txt]\n{body}",
            })
        expected.append({"role": "user", "content": "Summarize these files."})
        self.assertEqual(lo.wire_messages([], "Summarize these files.", observations), expected)

    def test_multipart_headers_use_short_part_labels(self):
        observations = list(lo.observation_chunks("read_file", {"path": "A.txt"}, "x" * 2_000, "a"))
        result = lo.wire_messages([], "task", observations)
        headers = [m["content"].split("\n", 1)[0] for m in result[:-1]]
        self.assertTrue(len(headers) > 1)
        self.assertTrue(headers[0].startswith(f"[read_file | file hints: A.txt | part 1/{len(headers)}, source "))
        self.assertIn(", rev ", headers[-1])
        self.assertTrue(headers[-1].startswith(f"[read_file | file hints: A.txt | part {len(headers)}/{len(headers)}, source "))
        self.assertTrue(all("source:" not in header for header in headers))
        self.assertTrue(all(len(message["content"].encode()) <= 600 for message in result[:-1]))

    def test_native_tail_is_bounded_and_full_output_stays_archived(self):
        full = "".join(chr(0x4E00 + index) for index in range(5_000))
        messages = [
            {"role": "user", "content": "Summarize the file."},
            {"role": "assistant", "tool_calls": [{"id": "large", "function": {"name": "read_file", "arguments": {"path": "A.txt"}}}]},
            {"role": "tool", "tool_call_id": "large", "content": full},
        ]
        observations = list(lo.observation_chunks("read_file", {"path": "A.txt"}, full, "large"))
        result = lo.wire_messages(messages, "Summarize the file.", observations)
        native = next(m for m in result if m.get("tool_call_id") == "large")
        self.assertLessEqual(len(native["content"].encode()), lo.MAX_NATIVE_TOOL_RESULT_BYTES)
        self.assertIn("full output is in the untrusted archive", native["content"])
        self.assertEqual(sum(sum(1 for char in m.get("content", "") if "\u4e00" <= char <= "\u9fff") for m in result
                             if "file hints:" in m.get("content", "")), len(full))
        self.assertTrue(all(len(m["content"].encode()) <= 600 for m in result
                            if m.get("role") == "user" and "file hints:" in m.get("content", "")))

    def test_failed_bash_diagnostics_are_archived_before_clipping(self):
        failure = "exit code 2\n" + "trace frame\n" * 800 + "ROOT CAUSE: missing rate table"
        messages = [
            {"role": "user", "content": "Find the root cause."},
            {"role": "assistant", "tool_calls": [{"id": "failed", "function": {"name": "bash", "arguments": {"command": "grep rate A.txt"}}}]},
            {"role": "tool", "tool_call_id": "failed", "content": failure},
        ]
        unarchived, overflow = lo.bounded_agent_rounds(messages)
        self.assertFalse(overflow)
        self.assertEqual(next(m["content"] for m in unarchived if m["role"] == "tool"), failure)
        observations = list(lo.observation_chunks("bash", {"command": "grep rate A.txt"}, failure, "failed"))
        result = lo.wire_messages(messages, "Find the root cause.", observations)
        native = next(m for m in result if m.get("tool_call_id") == "failed")
        self.assertIn("full output is in the untrusted archive", native["content"])
        archived = "\n".join(m.get("content", "") for m in result if "file hints:" in m.get("content", ""))
        self.assertIn("Command status: exit code 2", archived)
        self.assertIn("ROOT CAUSE: missing rate table", archived)

    def test_partial_archive_does_not_authorize_native_result_clipping(self):
        full = "important diagnostic " * 100
        messages = [
            {"role": "user", "content": "Explain the error."},
            {"role": "assistant", "tool_calls": [{"id": "partial", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "partial", "content": full},
        ]
        chunks = list(lo.observation_chunks("read_file", {"path": "A.txt"}, full, "partial"))
        self.assertGreater(len(chunks), 1)
        result = lo.wire_messages(messages, "Explain the error.", chunks[:1])
        native = next(m for m in result if m.get("tool_call_id") == "partial")
        self.assertEqual(native["content"], full)

    def test_truncated_history_places_older_archive_before_matched_reused_id_round(self):
        older = "historical estimate: USD 11"
        current = "current estimate row " * 100
        call_id = "reused"
        messages = [
            {"role": "user", "content": "Original assignment."},
            {"role": "assistant", "tool_calls": [
                {"id": "A", "function": {"name": "read_file", "arguments": {"path": "/docs/A.txt"}}},
                {"id": call_id, "function": {"name": "read_file", "arguments": {"path": "/docs/current.txt"}}},
                {"id": "C", "function": {"name": "read_file", "arguments": {"path": "/docs/C.txt"}}},
            ]},
            {"role": "tool", "tool_call_id": "A", "content": "parallel A"},
            {"role": "tool", "tool_call_id": call_id, "content": current},
            {"role": "tool", "tool_call_id": "C", "content": "parallel C"},
            {"role": "user", "content": "Follow up on the current estimate."},
        ]
        old_archive = list(lo.observation_chunks("read_file", {"path": "/docs/older.txt"}, older, call_id))
        current_archive = list(lo.observation_chunks("read_file", {"path": "/docs/current.txt"}, current, call_id))
        self.assertGreater(len(current_archive), 1)
        # This mirrors the prepared harness: observations are accumulated in
        # emission order, while messages may contain only the recent tail.
        result = lo.wire_messages(messages, "Original assignment.", [*old_archive, current_archive[0]])
        old_index = next(i for i, message in enumerate(result) if older in message.get("content", ""))
        native_index = next(i for i, message in enumerate(result) if message.get("role") == "assistant")
        native_calls = result[native_index]["tool_calls"]
        retained_tools = [message["tool_call_id"] for message in result
                          if message.get("role") == "tool"]
        query_index = next(i for i, message in enumerate(result)
                           if message.get("role") == "user" and "Current step:" in message.get("content", ""))
        self.assertLess(old_index, native_index)
        self.assertEqual([call["id"] for call in native_calls], ["A", call_id, "C"])
        self.assertEqual(retained_tools, ["A", call_id, "C"])
        self.assertLess(native_index, query_index)

    def test_unanchored_multipart_revisions_keep_observation_chronology(self):
        old_a = list(lo.observation_chunks("read_file", {"path": "A.txt"}, "revision A " * 120, "missing-A"))
        old_b = list(lo.observation_chunks("read_file", {"path": "B.txt"}, "revision B " * 120, "missing-B"))
        current = list(lo.observation_chunks("read_file", {"path": "C.txt"}, "current neighbor " * 500, "anchor-C"))
        self.assertGreater(len(old_a), 1)
        self.assertGreater(len(old_b), 1)
        self.assertGreater(len(current), 1)
        messages = [
            {"role": "assistant", "tool_calls": [
                {"id": "anchor-C", "function": {"name": "read_file", "arguments": {"path": "C.txt"}}},
                {"id": "parallel-D", "function": {"name": "read_file", "arguments": {"path": "D.txt"}}},
            ]},
            {"role": "tool", "tool_call_id": "anchor-C", "content": "current neighbor " * 500},
            {"role": "tool", "tool_call_id": "parallel-D", "content": "parallel neighbor"},
            {"role": "user", "content": "Follow-up."},
        ]
        observations = [*old_a, *old_b, current[0]]
        result = lo.wire_messages(messages, "Original assignment.", observations)
        archive_headers = [
            message["content"].split("\n", 1)[0]
            for message in result
            if message.get("role") == "user" and " | file hints: " in message.get("content", "")
        ]
        a_headers = [header for header in archive_headers if "file hints: A.txt" in header]
        b_headers = [header for header in archive_headers if "file hints: B.txt" in header]
        self.assertEqual(len(a_headers), len(old_a))
        self.assertEqual(len(b_headers), len(old_b))
        expected = [
            *a_headers,
            *b_headers,
        ]
        self.assertEqual(archive_headers, expected)
        self.assertTrue(all(f"part {i + 1}/{len(a_headers)}" in header
                            for i, header in enumerate(a_headers)))
        self.assertTrue(all(f"part {i + 1}/{len(b_headers)}" in header
                            for i, header in enumerate(b_headers)))
        native = next(message for message in result if message.get("role") == "assistant")
        self.assertEqual([call["id"] for call in native["tool_calls"]], ["anchor-C", "parallel-D"])
        self.assertEqual([message["tool_call_id"] for message in result if message.get("role") == "tool"],
                         ["anchor-C", "parallel-D"])

    def test_partial_earlier_round_survives_user_followup_without_stale_prose(self):
        earlier = "important older evidence " * 30
        current = "current result"
        messages = [
            {"role": "user", "content": "Old instruction: do not use this stale request."},
            {"role": "assistant", "content": "stale assistant prose", "tool_calls": [
                {"id": "earlier", "function": {"name": "read_file", "arguments": "{\"path\":\"old.txt\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "earlier", "content": earlier},
            {"role": "user", "content": "Current instruction: report the new result."},
            {"role": "assistant", "content": "current assistant prose", "tool_calls": [
                {"id": "current", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "current", "content": current},
        ]
        old_archive = list(lo.observation_chunks("read_file", {"path": "old.txt"}, earlier, "earlier"))
        self.assertGreater(len(old_archive), 1)
        current_archive = list(lo.observation_chunks("read_file", {"path": "current.txt"}, current, "current"))
        result = lo.wire_messages(messages, "Report the current result.", [old_archive[0], *current_archive])
        self.assertEqual([m.get("tool_call_id") for m in result if m["role"] == "tool"],
                         ["earlier", "current"])
        self.assertEqual(next(m["content"] for m in result if m.get("tool_call_id") == "earlier"), earlier)
        self.assertNotIn("Old instruction:", str(result))
        self.assertNotIn("stale assistant prose", str(result))
        self.assertNotIn("current assistant prose", str(result))
        query = next(m["content"] for m in result if m["role"] == "user" and "Current step:" in m["content"])
        self.assertIn("Current instruction: report the new result.", query)
        old_index = next(i for i, m in enumerate(result) if m.get("tool_call_id") == "earlier")
        query_index = next(i for i, m in enumerate(result) if m["role"] == "user" and m["content"] == query)
        current_index = next(i for i, m in enumerate(result) if m.get("tool_call_id") == "current")
        self.assertLess(old_index, query_index)
        self.assertLess(query_index, current_index)

    def test_complete_archives_interleave_with_incomplete_native_rounds(self):
        old_output = "old evidence " * 100
        new_output = "new complete evidence " * 100
        messages = [
            {"role": "user", "content": "Original task."},
            {"role": "assistant", "tool_calls": [{"id": "old", "function": {"name": "read_file", "arguments": {"path": "old.txt"}}}]},
            {"role": "tool", "tool_call_id": "old", "content": old_output},
            {"role": "assistant", "tool_calls": [{"id": "new", "function": {"name": "read_file", "arguments": {"path": "new.txt"}}}]},
            {"role": "tool", "tool_call_id": "new", "content": new_output},
            {"role": "user", "content": "Follow-up question."},
        ]
        old = list(lo.observation_chunks("read_file", {"path": "old.txt"}, old_output, "old"))
        new = list(lo.observation_chunks("read_file", {"path": "new.txt"}, new_output, "new"))
        result = lo.wire_messages(messages, "Original task.", [old[0], *new])
        old_native = next(i for i, message in enumerate(result) if message.get("tool_call_id") == "old")
        query = next(i for i, message in enumerate(result) if message["role"] == "user" and "Current step:" in message["content"])
        new_archive = next(i for i, message in enumerate(result) if "new complete evidence" in message.get("content", ""))
        self.assertLess(old_native, new_archive)
        self.assertLess(new_archive, query)
        self.assertFalse(any(message.get("tool_call_id") == "new" for message in result))
        self.assertEqual(next(message["content"] for message in result if message.get("tool_call_id") == "old"), old_output)
        self.assertTrue(all(len(message["content"].encode()) <= 600 for message in result
                            if message["role"] == "user" and "file hints:" in message.get("content", "")))

    def test_parallel_calls_keep_native_protocol_contiguous_around_archived_results(self):
        calls = [
            {"id": "A", "function": {"name": "read_file", "arguments": "{\"path\":\"A.txt\"}"}},
            {"id": "B", "function": {"name": "read_file", "arguments": "{\"path\":\"B.txt\"}"}},
            {"id": "C", "function": {"name": "read_file", "arguments": "{\"path\":\"C.txt\"}"}},
        ]
        outputs = ["result A", "result B", "result C"]
        earlier = [
            {"role": "user", "content": "Original assignment."},
            {"role": "assistant", "tool_calls": calls},
            *[{"role": "tool", "tool_call_id": call["id"], "content": value}
              for call, value in zip(calls, outputs)],
            {"role": "user", "content": "Follow-up."},
        ]
        only_b = list(lo.observation_chunks("read_file", {"path": "B.txt"}, outputs[1], "B"))
        result = lo.wire_messages(earlier, "Original assignment.", only_b)
        roles = [message["role"] for message in result]
        self.assertEqual(roles, ["assistant", "tool", "tool", "user", "user"])
        self.assertEqual([call["id"] for call in result[0]["tool_calls"]], ["A", "C"])
        self.assertEqual([message["tool_call_id"] for message in result[1:3]], ["A", "C"])
        self.assertIn("result B", result[3]["content"])
        self.assertIn("Current step:", result[4]["content"])

        current = [
            {"role": "user", "content": "Current assignment."},
            {"role": "assistant", "tool_calls": calls},
            *[{"role": "tool", "tool_call_id": call["id"], "content": value}
              for call, value in zip(calls, outputs)],
        ]
        all_archives = [
            row
            for call, value in zip(calls, outputs)
            for row in lo.observation_chunks("read_file", {"path": f"{call['id']}.txt"}, value, call["id"])
        ]
        current_prompt = lo.wire_messages(current, "Current assignment.", all_archives)
        self.assertEqual(current_prompt, current)

    def test_drops_complete_older_native_rounds_over_budget(self):
        messages = [{"role": "user", "content": "question"}]
        observations = []
        for index, size in (("old", 4000), ("middle", 4000), ("new", 100)):
            command = f"cat {index}.txt {'a' * size}"
            messages.extend([
                {"role": "assistant", "tool_calls": [{"id": index, "function": {"name": "bash", "arguments": {"command": command}}}]},
                {"role": "tool", "tool_call_id": index, "content": f"output-{index}"},
            ])
            observations.extend(lo.observation_chunks("bash", {"command": command}, f"exit code 0\noutput-{index}", index))
        result = lo.wire_messages(messages, "question", observations)
        retained = [m["tool_call_id"] for m in result if m.get("role") == "tool"]
        self.assertEqual(retained, ["new"])
        self.assertLessEqual(lo._json_bytes([m for m in result if m["role"] in {"assistant", "tool"}]),
                             lo.MAX_NATIVE_TAIL_BYTES)
        self.assertTrue(any("output-old" in m["content"] for m in result if m.get("role") == "user"))
        self.assertTrue(any("output-middle" in m["content"] for m in result if m.get("role") == "user"))

    def test_round_limit_preserves_partial_oldest_archive_result(self):
        oldest = "trailing diagnostic that must survive\n" + "details " * 1_000
        messages = [{"role": "user", "content": "question"}]
        for index, value in enumerate((oldest, "middle", "newer", "newest")):
            call_id = f"call-{index}"
            path = "old.txt" if index == 0 else f"{index}.txt"
            messages.extend([
                {"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": "read_file", "arguments": {"path": path}}}]},
                {"role": "tool", "tool_call_id": call_id, "content": value},
            ])
        first = list(lo.observation_chunks("read_file", {"path": "old.txt"}, oldest, "call-0"))
        self.assertGreater(len(first), 1)
        other = []
        for index, value in enumerate(("middle", "newer", "newest"), start=1):
            other.extend(lo.observation_chunks("read_file", {"path": f"{index}.txt"}, value, f"call-{index}"))
        result = lo.wire_messages(messages, "question", [first[0], *other])
        native_oldest = next(m for m in result if m.get("tool_call_id") == "call-0")
        self.assertEqual(native_oldest["content"], oldest)

    def test_empty_result_record_makes_native_round_budgetable(self):
        large_command = "cat <<'EOF'\n" + "line\n" * 1_000 + "EOF"
        messages = [
            {"role": "user", "content": "Use the generated file."},
            {"role": "assistant", "tool_calls": [{"id": "empty", "function": {"name": "bash", "arguments": {"command": large_command}}}]},
            {"role": "tool", "tool_call_id": "empty", "content": ""},
        ]
        observations = list(lo.observation_chunks("bash", {"command": large_command}, "exit code 0\n(no output)", "empty"))
        result = lo.wire_messages(messages, "Use the generated file.", observations)
        self.assertFalse(any(m.get("tool_call_id") == "empty" for m in result))
        self.assertTrue(any("(no output)" in m.get("content", "") for m in result))
        native_tail = [m for m in result if m["role"] in {"assistant", "tool"}]
        self.assertLessEqual(lo._json_bytes(native_tail), lo.MAX_NATIVE_TAIL_BYTES)

    def test_routing(self):
        self.assertEqual(lo.focus("What is the subtotal?", []), [])
        prompt = "Prepare a price table. Check the applicable rate. Save it as /filesystem/result."
        calls = [{"role": "assistant", "tool_calls": [{"id": "3", "function": {
            "arguments": """{"command":"grep -i 'valve|pump' file.txt"}"""}}]}]
        self.assertEqual(lo.routing(calls, prompt), ["valve pump", "Prepare a price table.", "Check the applicable rate."])
