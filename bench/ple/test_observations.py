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

    def test_recent(self):
        archive = chunks("exit code 0\nvalve") + chunks("exit code 0\nvalve", "2")
        self.assertEqual(len(lo.wire_messages([], "task", archive)), 2)
        self.assertEqual(lo.wire_messages([], "task", iter(archive)),
                         lo.wire_messages([], "task", archive))
        tail = [{"role": "assistant", "tool_calls": [{"id": "2"}]},
                {"role": "tool", "tool_call_id": "2", "content": "valve"}]
        self.assertEqual(lo.wire_messages(tail, "task", archive)[1:], tail)
        self.assertEqual(len(lo.wire_messages(tail, "task", archive)), 3)

    def test_routing(self):
        self.assertEqual(lo.focus("What is the subtotal?", []), [])
        prompt = "Prepare a price table. Check the applicable rate. Save it as /filesystem/result."
        calls = [{"role": "assistant", "tool_calls": [{"id": "3", "function": {
            "arguments": """{"command":"grep -i 'valve|pump' file.txt"}"""}}]}]
        self.assertEqual(lo.routing(calls, prompt), ["valve pump", "Prepare a price table.", "Check the applicable rate."])
