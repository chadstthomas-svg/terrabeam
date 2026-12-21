import copy
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from finance import prepare, review, components


def line(status="approved"):
    return dict(sku="A", current=10, price_cents=25, discount_bp=1000,
                tax_bp=500, pack_size=6, revisions=[
                    dict(revision=5, status=status, unit="pack", quantity=2),
                    dict(revision=3, status="approved", unit="each", quantity=99)])


class TestFinance(unittest.TestCase):
    def test_rounding(self):
        self.assertEqual(components(1, 15, 1000, 5000), (15, 2, 7, 20))
        self.assertEqual(prepare(line())[2]["delta"], 50)
        self.assertEqual(prepare(line())[4], 48)

    def test_no_fallback(self):
        for state in ["withdrawn", "draft", "superseded"]:
            self.assertEqual(prepare(line(state))[2]["units"], 10)
            self.assertEqual(prepare(line(state))[4], 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            prepare(dict(line(), current_revision=6))
        for field, value in [("unit", "box"), ("quantity", True), ("revision", 3)]:
            source = line()
            source["revisions"][0][field] = value
            with self.assertRaises(ValueError):
                prepare(source)
        with self.assertRaises(ValueError):
            review([line(), line()], None, None)

    @patch("finance.subprocess.run")
    def test_receipt(self, run):
        def encode(*args, **kwargs):
            rows = json.loads(kwargs["input"])
            return SimpleNamespace(stdout=json.dumps(dict(rows=rows, status="complete",
                                                         truncated=False, error=None)))
        run.side_effect = encode
        data = line()
        snapshot = copy.deepcopy(data)
        result = review([data], lambda _: "{}", "ple_tdp")
        self.assertEqual(data, snapshot)
        self.assertTrue(result["requires_review"])
        self.assertFalse(result["lines"][0]["exact"])
        self.assertEqual(result["net_delta_cents"], 48)
        run.side_effect = None
        run.return_value.stdout = '{"status":"complete","truncated":false,"rows":[]}'
        with self.assertRaises(ValueError):
            review([data], lambda _: "{}", "ple_tdp")


if __name__ == "__main__":
    unittest.main()
