import unittest
from decimal import Decimal

from source_tables import quantity_purpose, text_quantity_bases
from tdp_schedule import _converted, _quantity_basis


class QuantityPurposeTests(unittest.TestCase):
    def test_dimension_does_not_establish_purpose(self):
        bases = [dict(id="Q1", purpose="storage", quantity="2", unit="acre-feet")]
        row = dict(rate_description="Unclassified excavation", unit="CY", quantity_basis="Q1")
        with self.assertRaisesRegex(ValueError, "purpose"):
            _quantity_basis(row, None, Decimal("3226.666"), bases)

    def test_changed_quantity_needs_independent_evidence(self):
        original = dict(description="Excavation", quantity="10", unit="CY")
        row = dict(rate_description="Excavation", unit="CY")
        with self.assertRaisesRegex(ValueError, "independent"):
            _quantity_basis(row, original, Decimal(20), [])
        bases = [dict(id="Q1", purpose="excavation", quantity="20", unit="CY")]
        _quantity_basis(dict(row, quantity_basis="Q1"), original, Decimal(20), bases)
        with self.assertRaisesRegex(ValueError, "differs"):
            _quantity_basis(dict(row, quantity_basis="Q1"), original, Decimal(21), bases)

    def test_exact_conversions_and_booked_purpose(self):
        self.assertEqual(_converted(Decimal(1), "acre-foot", "CY"), _converted(Decimal(43560), "CF", "CY"))
        original = dict(description="Storage capacity", quantity="1", unit="CY")
        with self.assertRaisesRegex(ValueError, "purpose"):
            _quantity_basis(dict(rate_description="Excavation", unit="CY"), original, Decimal(1), [])

    def test_labeled_notes_are_scoped(self):
        bases = text_quantity_bases(["Storage capacity is 2 acre-feet. Excavation is 80 CY."], "plan")
        self.assertEqual([b["purpose"] for b in bases], ["storage", "excavation"])
        self.assertIsNone(quantity_purpose("Storage excavation"))
        self.assertEqual(text_quantity_bases(["Storage and excavation total 80 CY."], "plan"), [])

    def test_detention_volume_phrasings(self):
        pages = ["Detention allocation: 3 acre-feet.",
                 "Detention basin volume: 4 acre-feet stored between elevations.",
                 "The basin is sized to store\n5 acre-feet."]
        self.assertEqual([b["purpose"] for b in text_quantity_bases(pages, "plan")],
                         ["storage", "storage", "storage"])
        self.assertEqual(quantity_purpose("Detention basin excavation"), "excavation")

    def test_empty_basis_rejects_changed_quantity(self):
        original = dict(description="Excavation", quantity="10", unit="CY")
        with self.assertRaisesRegex(ValueError, "independent"):
            _quantity_basis(dict(rate_description="Excavation", unit="CY"),
                            original, Decimal(20), [])

    def test_volume_basis_limit(self):
        with self.assertRaisesRegex(ValueError, "too many volume bases"):
            text_quantity_bases(["Storage is 1 CY. " * 101], "plan")

    def test_missing_allowance_is_rejected(self):
        basis = [dict(id="Q1", purpose="manhole", quantity="1", unit="EA")]
        row = dict(rate_description="Additional manhole depth", unit="VF",
                   quantity_basis="Q1", measurements=["12"])
        with self.assertRaisesRegex(ValueError, "allowance"):
            _quantity_basis(row, None, Decimal(2), basis)

    def test_individual_measurements_must_match(self):
        basis = [dict(id="Q1", purpose="manhole", quantity="2", unit="EA",
                      measurements=["12", "16"], allowance="10")]
        row = dict(rate_description="Additional manhole depth", unit="VF",
                   quantity_basis="Q1", measurements=["12", "16"], allowance="10")
        _quantity_basis(row, None, Decimal(8), basis)
        with self.assertRaisesRegex(ValueError, "measurements"):
            _quantity_basis(dict(row, measurements=["28"]), None, Decimal(18), basis)


if __name__ == "__main__":
    unittest.main()
