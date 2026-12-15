import unittest
import re

from schedule_audit import schedule_audit, tool_schema


def payload():
    return {
        "expected_lines": [
            {"line_id": "labor", "description": "Labor", "source": "scope", "evidence": "Labor is in scope"},
        ],
        "draft_lines": [
            {"line_id": "labor", "status": "priced", "quantity": "12", "unit": "ea", "unit_price": "5", "rate_unit": "USD/ea", "extension": "60", "source": "quote", "evidence": "12 units at $5 each"},
        ],
        "conditions": [
            {"charge_id": "overage", "component_line_id": "labor", "measured_quantity": "14", "allowance": "10", "unit": "m", "rate": "2.5", "rate_unit": "USD/m", "extension": "10", "source": "terms", "evidence": "First 10 m included; excess is $2.50/m"},
        ],
        "supplemental": [],
        "submitted_total": "70",
    }


class ScheduleAuditTests(unittest.TestCase):
    def test_tool_schema_is_closed_and_requires_evidence_sections(self):
        schema = tool_schema()["function"]["parameters"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["required"], ["expected_lines", "draft_lines", "conditions", "supplemental", "submitted_total"])
        self.assertIn("rate_unit", schema["properties"]["draft_lines"]["items"]["properties"])
        self.assertNotIn("reason", schema["properties"]["draft_lines"]["items"]["required"])
        decimal_pattern = schema["properties"]["draft_lines"]["items"]["properties"]["unit_price"]["pattern"]
        self.assertIsNone(re.search(decimal_pattern, "70\n"))
        self.assertIn(r"\S", schema["properties"]["draft_lines"]["items"]["properties"]["source"]["pattern"])
        excluded_schema = schema["properties"]["draft_lines"]["items"]["allOf"][0]["then"]["properties"]
        self.assertIn(r"\S", excluded_schema["reason"]["pattern"])

    def test_recalculates_base_and_independent_condition_measurement(self):
        result = schedule_audit(payload())
        self.assertTrue(result["ok"])
        self.assertEqual(result["computed_total"], "70")
        self.assertEqual(result["calculations"][0]["amount"], "60")
        self.assertEqual(result["calculations"][1]["measured_quantity"], "14")
        self.assertEqual(result["calculations"][1]["unit"], "m")
        self.assertEqual(result["calculations"][1]["amount"], "10")

    def test_multiple_charges_can_use_same_component_and_condition_can_be_zero(self):
        data = payload()
        data["conditions"] = [
            dict(data["conditions"][0], charge_id="a", measured_quantity="8", allowance="10", extension="0"),
            dict(data["conditions"][0], charge_id="b", measured_quantity="14", allowance="10", extension="10"),
        ]
        data["submitted_total"] = "70"
        result = schedule_audit(data)
        self.assertTrue(result["ok"])
        self.assertEqual([c["amount"] for c in result["calculations"][1:]], ["0", "10"])

    def test_condition_requires_a_priced_accounted_component(self):
        data = payload()
        data["draft_lines"][0].update(status="excluded", extension="0", reason="Explicitly excluded")
        data["submitted_total"] = "10"
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])
        self.assertTrue(any("priced, accounted component" in error["error"] for error in result["errors"]))

    def test_charge_ids_cannot_collide_with_base_line_ids(self):
        data = payload()
        data["conditions"][0]["charge_id"] = "labor"
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])
        self.assertTrue(any("duplicates a schedule line" in error["error"] for error in result["errors"]))

    def test_supplemental_fixed_and_quantity_pricing(self):
        data = payload()
        data["conditions"] = []
        data["supplemental"] = [
            {"charge_id": "fee", "basis": "fixed", "amount": "3.25", "quantity": "", "unit": "USD", "unit_price": "", "rate_unit": "", "extension": "3.25", "source": "terms", "evidence": "Fixed fee $3.25"},
            {"charge_id": "materials", "basis": "quantity", "amount": "", "quantity": "2", "unit": "box", "unit_price": "4", "rate_unit": "USD/box", "extension": "8", "source": "quote", "evidence": "2 boxes at $4 per box"},
        ]
        data["submitted_total"] = "71.25"
        result = schedule_audit(data)
        self.assertTrue(result["ok"])
        self.assertEqual(result["computed_total"], "71.25")

    def test_documented_exclusion_is_zero_and_counts_as_covered(self):
        data = payload()
        data["conditions"] = []
        data["draft_lines"][0].update(status="excluded", extension="0", reason="Explicitly excluded by scope")
        data["submitted_total"] = "0"
        result = schedule_audit(data)
        self.assertTrue(result["ok"])
        self.assertEqual(result["coverage"], {"expected": 1, "accounted": 1})
        self.assertEqual(result["computed_total"], "0")

    def test_missing_or_unexplained_lines_block_total(self):
        data = payload()
        data["draft_lines"] = []
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])
        self.assertTrue(any("unaccounted" in e["error"] for e in result["errors"]))
        data = payload()
        data["draft_lines"][0].update(status="excluded", extension="0", reason="")
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])

    def test_preserves_recomputed_amount_on_extension_mismatch(self):
        data = payload()
        data["draft_lines"][0]["extension"] = "61"
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])
        self.assertEqual(result["calculations"][0]["amount"], "60")
        self.assertFalse(result["calculations"][0]["matches"])

    def test_submitted_total_must_equal_recalculation_and_units_are_exact(self):
        data = payload()
        data["submitted_total"] = "71"
        self.assertFalse(schedule_audit(data)["ok"])
        data = payload()
        data["draft_lines"][0]["rate_unit"] = "USD/m"
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])
        data = payload()
        data["submitted_total"] = "70\n"
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertTrue(any("submitted_total" in error["error"] for error in result["errors"]))

    def test_duplicate_and_unexpected_rows_are_errors(self):
        data = payload()
        data["draft_lines"].append(dict(data["draft_lines"][0], line_id="unknown"))
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertTrue(any("not in expected" in e["error"] for e in result["errors"]))
        data = payload()
        data["conditions"].append(dict(data["conditions"][0]))
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertTrue(any("duplicates a schedule line or another charge" in e["error"] for e in result["errors"]))

    def test_decimal_math_preserves_wide_values(self):
        data = payload()
        data["conditions"] = []
        data["draft_lines"][0].update(quantity="9" * 50, unit_price="9" * 50, extension=str((10**50 - 1) ** 2))
        data["submitted_total"] = str((10**50 - 1) ** 2)
        result = schedule_audit(data)
        self.assertTrue(result["ok"])
        self.assertEqual(result["computed_total"], str((10**50 - 1) ** 2))

    def test_maximum_decimal_inputs_do_not_overflow_decimal_context(self):
        data = payload()
        data["conditions"] = []
        operand = "9" * 200
        product = str((10**200 - 1) ** 2)
        data["draft_lines"][0].update(quantity=operand, unit_price=operand, extension=product)
        data["submitted_total"] = product
        result = schedule_audit(data)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["computed_total"], product)

    def test_empty_expected_schedule_is_rejected_by_runtime(self):
        data = payload()
        data.update(expected_lines=[], draft_lines=[], conditions=[], supplemental=[], submitted_total="0")
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["computed_total"])
        self.assertIn("at least 1", result["errors"][0]["error"])

    def test_ignored_fields_still_require_declared_string_types(self):
        data = payload()
        data["draft_lines"][0].update(status="excluded", extension="0", reason="Explicit exclusion", quantity={"bad": "type"})
        result = schedule_audit(data)
        self.assertFalse(result["ok"])
        for amount, expected_error in (({}, "all supplemental fields must be strings"), ("123", "quantity charge amount must be blank")):
            data = payload()
            data["conditions"] = []
            data["supplemental"] = [{"charge_id": "x", "basis": "quantity", "amount": amount, "quantity": "1", "unit": "ea", "unit_price": "2", "rate_unit": "USD/ea", "extension": "2", "source": "src", "evidence": "quote"}]
            data["submitted_total"] = "62"
            result = schedule_audit(data)
            self.assertFalse(result["ok"])
            self.assertTrue(any(expected_error in error["error"] for error in result["errors"]))

    def test_excluded_rows_must_keep_decimal_fields_schema_valid(self):
        for field, value in (("quantity", "garbage"), ("unit_price", "-1")):
            data = payload()
            data["conditions"] = []
            data["draft_lines"][0].update(status="excluded", extension="0", reason="Out of scope")
            data["draft_lines"][0][field] = value
            data["submitted_total"] = "0"
            result = schedule_audit(data)
            self.assertFalse(result["ok"])
            self.assertTrue(any(field in error["error"] for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
