import json
import unittest
from unittest.mock import AsyncMock, patch
from progress import Progress, evidence
from ple_evidence import MAX_EVIDENCE_ROWS
from test_ple_evidence import claim


class TestProgress(unittest.IsolatedAsyncioTestCase):
    def test_variants(self):
        args = {"mode": "track", "rows": [claim("a", "quantity", "2", "m")]}
        self.assertIn('"selected"', evidence("c", args))
        self.assertIn("Invalid", evidence("d", args))
        args["mode"] = "validate_pricing"
        args["rows"].append(claim("a", "unit_price", "3", "USD/box"))
        self.assertIn("denominator", evidence("d", args))
        self.assertIn("Invalid", evidence("c", args))
        args["rows"][1]["unit"] = "USD/m"
        with patch("progress.subprocess.run", side_effect=OSError):
            self.assertIn("No verified total", evidence("e", args))

    def test_evidence_row_limit_matches_tool_schema(self):
        self.assertIn("Submit between 1", evidence("c", {"mode": "track", "rows": []}))
        rows = [claim(str(i), "note", "x", "text", source="s", evidence="")
                for i in range(MAX_EVIDENCE_ROWS)]
        accepted = evidence("c", {"mode": "track", "rows": rows})
        self.assertIn('"selected"', accepted)
        rejected = evidence("c", {"mode": "track", "rows": rows + [claim("overflow", "note", "x", "text")]})
        self.assertIn(f"Submit between 1 and {MAX_EVIDENCE_ROWS}", rejected)

    def test_repeat_and_reset(self):
        p = Progress()
        for i in range(11):
            self.assertFalse(p.observe("bash", str(i % 3)))
        self.assertIn("same results", p.observe("read_file", "1"))
        p.observe("write_file", "ok")
        self.assertFalse(p.recent)
        self.assertEqual(sum(bool(p.observe("bash", "stuck")) for _ in range(240)), 7)

    async def test_once_only(self):
        session = AsyncMock()
        session.instruction = 'write to output/; echo injected'
        session.exec.return_value = {"exit_code": 1}
        p = Progress()
        self.assertIn("No nonempty", await p.review(session))
        self.assertNotIn("injected", session.exec.call_args.args[0])
        self.assertEqual(await p.review(session), "")
        session.exec.assert_awaited_once()

    async def test_external_records(self):
        session = AsyncMock()
        session.instruction = "Send a document to the project folder"
        self.assertIn("verify", await Progress().review(session))
        session.exec.assert_not_awaited()
