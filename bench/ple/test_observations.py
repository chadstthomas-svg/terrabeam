import unittest
import ledger_observations as lo


def chunks(result, cid="1"):
    return list(lo.observation_chunks("bash", {"command": "cat price.csv"}, result, cid))


class Tests(unittest.TestCase):
    def test_archive(self):
        for body in ("exit code 2\nmissing", "exit code 0\n(no output)", "error: timeout"):
            self.assertEqual(chunks(body), [])
        rows = chunks("exit code 0\n" + "深" * 700 + "\npipe $56")
        self.assertTrue(all(len(m["content"].encode()) <= 600 for _, m in rows))
        self.assertTrue(all("price.csv" in m["content"] for _, m in rows))
        self.assertEqual(sum(m["content"].count("深") for _, m in rows), 700)
        self.assertIn("pipe $56", rows[-1][1]["content"])

    def test_preserves_whitespace(self):
        rows = chunks("exit code 0\n  group:\n\n    price: USD 9\ncode    stays    spaced")
        text = "\n".join(message["content"] for _, message in rows)
        self.assertIn("\n  group:\n\n    price: USD 9\ncode    stays    spaced", text)

    def test_recent(self):
        archive = chunks("exit code 0\nvalve") + chunks("exit code 0\nvalve", "2")
        self.assertEqual(len(lo.wire_messages([], "task", archive)), 2)
        self.assertEqual(lo.wire_messages([], "task", iter(archive)),
                         lo.wire_messages([], "task", archive))
        tail = [{"role": "assistant", "tool_calls": [{"id": "2"}]},
                {"role": "tool", "tool_call_id": "2", "content": "valve"}]
        self.assertEqual(lo.wire_messages(tail, "task", archive)[1:], tail)
        self.assertEqual(len(lo.wire_messages(tail, "task", archive)), 3)

    def test_archive_order_uses_last_occurrence(self):
        a = {"role": "user", "content": "A latest"}
        b = {"role": "user", "content": "B latest"}
        result = lo.wire_messages([], "task", [("1", a), ("2", b), ("3", a)])
        self.assertEqual([m["content"] for m in result[:-1]], ["B latest", "A latest"])

    def test_native_tail_is_bounded_and_full_output_stays_archived(self):
        full = "".join(chr(0x4E00 + index) for index in range(5_000))
        messages = [
            {"role": "user", "content": "Summarize the file."},
            {"role": "assistant", "tool_calls": [{"id": "large", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "large", "content": full},
        ]
        observations = list(lo.observation_chunks("read_file", {"path": "A.txt"}, full, "large"))
        result = lo.wire_messages(messages, "Summarize the file.", observations)
        native = next(m for m in result if m.get("tool_call_id") == "large")
        self.assertLessEqual(len(native["content"].encode()), lo.MAX_NATIVE_TOOL_RESULT_BYTES)
        self.assertIn("full output is in the untrusted archive", native["content"])
        self.assertEqual(sum(sum(1 for char in m.get("content", "") if "\u4e00" <= char <= "\u9fff") for m in result
                             if "file hints:" in m.get("content", "")), len(full))

    def test_drops_complete_older_native_rounds_over_budget(self):
        messages = [{"role": "user", "content": "question"}]
        observations = []
        for index, size in (("old", 4000), ("middle", 4000), ("new", 100)):
            messages.extend([
                {"role": "assistant", "content": "a" * size, "tool_calls": [{"id": index, "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": index, "content": f"output-{index}"},
            ])
            observations.extend(lo.observation_chunks("bash", {"command": "cat A.txt"}, f"exit code 0\noutput-{index}", index))
        result = lo.wire_messages(messages, "question", observations)
        retained = [m["tool_call_id"] for m in result if m.get("role") == "tool"]
        self.assertEqual(retained, ["new"])
        self.assertLessEqual(lo._json_bytes([m for m in result if m["role"] in {"assistant", "tool"}]),
                             lo.MAX_NATIVE_TAIL_BYTES)
        self.assertTrue(any("output-old" in m["content"] for m in result if m.get("role") == "user"))
        self.assertTrue(any("output-middle" in m["content"] for m in result if m.get("role") == "user"))

    def test_routing(self):
        self.assertEqual(lo.focus("What is the subtotal?", []), [])
        prompt = "Prepare a price table. Check the applicable rate. Save it as /filesystem/result."
        calls = [{"role": "assistant", "tool_calls": [{"id": "3", "function": {
            "arguments": """{"command":"grep -i 'valve|pump' file.txt"}"""}}]}]
        self.assertEqual(lo.routing(calls, prompt), ["valve pump", "Prepare a price table.", "Check the applicable rate."])
