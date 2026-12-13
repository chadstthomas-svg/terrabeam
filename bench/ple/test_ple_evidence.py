import unittest

from ple_evidence import MAX_EVIDENCE_ROWS, ple_evidence_reconcile, tool_schema


def claim(row_id, field, value, unit, source="doc-a", revision=0, precedence=0,
          fallback=False, fixed=False, exception=False, evidence="quoted source text",
          booked_amount=None):
    row = {
        "row_id": row_id, "field": field, "value": value, "unit": unit,
        "source": source, "evidence": evidence, "revision": revision,
        "precedence": precedence, "fallback": fallback, "fixed": fixed,
        "exception": exception,
    }
    if booked_amount is not None:
        row["booked_amount"] = booked_amount
    return row


class EvidenceTests(unittest.TestCase):
    def test_schema_locks_requested_mode(self):
        schema = tool_schema("track")
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "ple_evidence_reconcile")
        self.assertEqual(schema["function"]["parameters"]["properties"]["mode"]["enum"], ["track"])
        row_properties = schema["function"]["parameters"]["properties"]["rows"]["items"]["properties"]
        self.assertIn("same row_id", row_properties["row_id"]["description"])
        self.assertIn("USD/<the identical token>", row_properties["unit"]["description"])
        self.assertIn("exception", row_properties["booked_amount"]["description"])
        self.assertEqual(
            schema["function"]["parameters"]["properties"]["rows"]["maxItems"],
            MAX_EVIDENCE_ROWS,
        )
        self.assertEqual(
            schema["function"]["parameters"]["properties"]["rows"]["minItems"], 1
        )
        with self.assertRaises(ValueError):
            tool_schema("answer_question")

    def test_track_reconciles_without_calculating(self):
        rows = [
            claim("item-1", "quantity", "3", "count", "old", revision=1),
            claim("item-1", "quantity", "4", "count", "old", revision=2),
            claim("item-1", "quantity", "9", "count", "fallback", fallback=True),
            claim("item-1", "unit_price", "2.50", "USD/item"),
        ]
        result = ple_evidence_reconcile({"mode": "track", "rows": rows})
        self.assertTrue(result["ok"])
        self.assertEqual(result["calculations"], [])
        self.assertEqual([(r["field"], r["value"]) for r in result["selected"]],
                         [("quantity", "4"), ("unit_price", "2.50")])
        self.assertEqual(len(result["superseded"]), 2)
        self.assertIn("quoted source text", result["selected"][0]["evidence"])

    def test_equal_rank_disagreement_is_unresolved(self):
        rows = [
            claim("x", "note", "red", "text", "A", evidence="A says red"),
            claim("x", "note", "blue", "text", "B", evidence="B says blue"),
        ]
        result = ple_evidence_reconcile({"mode": "track", "rows": rows})
        reversed_result = ple_evidence_reconcile({"mode": "track", "rows": list(reversed(rows))})
        self.assertFalse(result["ok"])
        self.assertEqual(result, reversed_result)
        self.assertEqual(len(result["conflicts"]), 1)
        self.assertEqual(result["selected"], [])

    def test_exact_tie_is_deterministic_corroboration(self):
        a = claim("x", "note", "same", "text", "z-source")
        b = claim("x", "note", "same", "text", "a-source")
        first = ple_evidence_reconcile({"mode": "track", "rows": [a, b]})
        second = ple_evidence_reconcile({"mode": "track", "rows": [b, a]})
        self.assertEqual(first, second)
        self.assertEqual(first["selected"][0]["source"], "a-source")

    def test_same_source_quote_tie_is_independent_of_input_order(self):
        first_quote = claim("x", "note", "same", "text", "same-source", evidence="alpha excerpt")
        second_quote = claim("x", "note", "same", "text", "same-source", evidence="zeta excerpt")
        forward = ple_evidence_reconcile({"mode": "track", "rows": [first_quote, second_quote]})
        reverse = ple_evidence_reconcile({"mode": "track", "rows": [second_quote, first_quote]})
        self.assertEqual(forward, reverse)
        self.assertEqual(forward["selected"][0]["evidence"], "alpha excerpt")

    def test_source_local_revision_numbers_do_not_resolve_cross_source_ties(self):
        result = ple_evidence_reconcile({"mode": "track", "rows": [
            claim("x", "note", "red", "text", "A", revision=1),
            claim("x", "note", "blue", "text", "B", revision=99),
        ]})
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["conflicts"]), 1)

    def test_booked_amount_is_part_of_claim_identity_and_line_consistency(self):
        conflict = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("x", "fixed_amount", "99", "USD", "A", exception=True, booked_amount="80"),
            claim("x", "fixed_amount", "99", "USD", "B", exception=True, booked_amount="81"),
        ]})
        self.assertFalse(conflict["ok"])
        self.assertEqual(len(conflict["conflicts"]), 1)
        inconsistent = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("x", "quantity", "2", "ea", exception=True, booked_amount="80"),
            claim("x", "fixed_amount", "99", "USD", exception=True, booked_amount="81"),
        ]})
        self.assertFalse(inconsistent["ok"])
        self.assertTrue(any("conflicting booked_amount" in error["error"]
                            for error in inconsistent["pricing_errors"]))

    def test_decimal_pricing_and_fixed_amount(self):
        rows = [
            claim("item-1", "quantity", "3", "ea"),
            claim("item-1", "unit_price", "2.50", "USD/ea"),
            claim("item-2", "fixed_amount", "7.25", "USD", fixed=True),
        ]
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": rows})
        self.assertTrue(result["ok"])
        self.assertEqual(result["calculations"], [
            {"row_id": "item-1", "status": "calculated", "amount": "7.5", "unit": "USD"},
            {"row_id": "item-2", "status": "fixed", "amount": "7.25", "unit": "USD"},
            {"row_id": "__total__", "status": "total", "amount": "14.75", "unit": "USD"},
        ])

    def test_exception_is_flagged_and_not_included_in_total(self):
        rows = [
            claim("ok", "quantity", "2", "item"),
            claim("ok", "unit_price", "3", "USD/item"),
            claim("review", "fixed_amount", "99", "USD", exception=True, booked_amount="85"),
        ]
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": rows})
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["exceptions"]), 1)
        self.assertEqual(result["calculations"][1]["booked_amount"], "85")
        self.assertEqual(result["calculations"][-1]["status"], "incomplete_exception")
        self.assertIsNone(result["calculations"][-1]["amount"])

    def test_rejects_coercions_units_and_malformed_fields(self):
        bad_rows = [
            claim("x", "quantity", 3, "count"),
            claim("y", "unit_price", "1e2", "USD/item"),
            claim("z", "quantity", "2", ""),
            dict(claim("n", "note", "ok", "text"), surprise="no"),
        ]
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": bad_rows})
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["rejected"]), 4)
        self.assertEqual(result["selected"], [])

    def test_fixed_amount_cannot_mix_with_unit_calculation(self):
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("x", "fixed_amount", "10", "USD", fixed=True),
            claim("x", "quantity", "2", "count"),
        ]})
        self.assertFalse(result["ok"])
        self.assertTrue(result["pricing_errors"])

    def test_unit_must_match_exactly_and_numbers_are_bounded(self):
        mismatch = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("x", "quantity", "2", "m"),
            claim("x", "unit_price", "3", "USD/ft"),
        ]})
        self.assertFalse(mismatch["ok"])
        self.assertIn("exactly match", mismatch["pricing_errors"][0]["error"])
        too_precise = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("x", "fixed_amount", "1." + "1" * 31, "USD"),
        ]})
        self.assertFalse(too_precise["ok"])
        self.assertIn("precision", too_precise["rejected"][0]["error"])

    def test_wide_decimal_multiplication_has_no_context_roundoff(self):
        operand = "9" * 50
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("wide", "quantity", operand, "ea"),
            claim("wide", "unit_price", operand, "USD/ea"),
        ]})
        expected = str((10 ** 50 - 1) ** 2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["calculations"][0]["amount"], expected)
        self.assertEqual(result["calculations"][1]["amount"], expected)

    def test_total_preserves_small_amounts_across_wide_scales(self):
        wide = "9" * 79
        tiny = "0." + "0" * 29 + "1"
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("wide", "quantity", wide, "ea"),
            claim("wide", "unit_price", wide, "USD/ea"),
            claim("tiny", "quantity", tiny, "ea"),
            claim("tiny", "unit_price", tiny, "USD/ea"),
        ]})
        expected = f"{(int(wide) ** 2)}." + "0" * 59 + "1"
        self.assertTrue(result["ok"])
        self.assertEqual(result["calculations"][-1]["amount"], expected)

    def test_exception_does_not_bypass_fixed_amount_pairing_rule(self):
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
            claim("x", "fixed_amount", "10", "USD", exception=True),
            claim("x", "quantity", "2", "ea", exception=True),
        ]})
        self.assertFalse(result["ok"])
        self.assertIn("cannot be combined", result["pricing_errors"][0]["error"])
        self.assertEqual(result["calculations"][0]["status"], "exception")

    def test_decimal_limits_do_not_inherit_caller_exponent_context(self):
        from decimal import localcontext

        with localcontext() as context:
            context.Emax = 10
            context.Emin = -10
            result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [
                claim("extreme", "quantity", "9" * 30, "ea"),
                claim("extreme", "unit_price", "9" * 30, "USD/ea"),
            ]})
        expected = str((10 ** 30 - 1) ** 2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["calculations"][0]["amount"], expected)

    def test_rejects_invalid_python_types_without_coercion(self):
        self.assertFalse(ple_evidence_reconcile({"mode": [], "rows": []})["ok"])
        row = claim("x", "fixed_amount", "1", "USD", exception=True, booked_amount=1)
        result = ple_evidence_reconcile({"mode": "validate_pricing", "rows": [row]})
        self.assertFalse(result["ok"])
        self.assertIn("decimal string", result["rejected"][0]["error"])

    def test_row_limit_matches_schema(self):
        empty = ple_evidence_reconcile({"mode": "validate_pricing", "rows": []})
        self.assertFalse(empty["ok"])
        self.assertIn("at least 1", empty["error"])
        rows = [claim(f"x-{i}", "note", "ok", "text") for i in range(MAX_EVIDENCE_ROWS)]
        accepted = ple_evidence_reconcile({"mode": "track", "rows": rows})
        rejected = ple_evidence_reconcile({"mode": "track", "rows": rows + [claim("overflow", "note", "x", "text")]})
        self.assertTrue(accepted["ok"])
        self.assertFalse(rejected["ok"])
        self.assertIn(str(MAX_EVIDENCE_ROWS), rejected["error"])


if __name__ == "__main__":
    unittest.main()
