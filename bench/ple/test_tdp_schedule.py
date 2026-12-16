import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import tdp_schedule as schedule


def inventory():
    return [
        {"id": "a", "description": "First", "quantity": "2", "unit": "ea",
         "price": "5", "amount": "10", "source": "schedule A"},
        {"id": "b", "description": "Second", "quantity": "3", "unit": "m",
         "price": "4", "amount": "12", "source": "schedule B"},
    ]


def row(ident, action, **kw):
    return dict(id=ident, action=action, reason="Reviewed against scope",
                source="source excerpt", **kw)


class ScheduleTests(unittest.TestCase):
    def calculate(self, data, inv=None):
        with patch.object(schedule, "_encode_frames", side_effect=lambda rows: [{"rows": rows}]):
            return schedule.calculate(inventory() if inv is None else inv, data)

    def test_keeps_flags_and_adds_without_repricing_originals(self):
        inv = inventory()
        inv[0]["amount"] = "9.99"
        result = self.calculate({
            "rows": [row("a", "keep"), row("b", "flag"),
                     row("c", "add", quantity="2.5", unit="ea", price="3")],
            "subtotal": "29.49",
        }, inv)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["subtotal"], "29.49")
        self.assertEqual([r["amount"] for r in result["tdp"][0]["rows"]],
                         ["9.99", "12", "7.5", "29.49"])

    def test_per_measurement_allowance_and_bond_round_up(self):
        result = self.calculate({
            "rows": [row("a", "replace", unit="m", price="2.5",
                         measurements=["8", "12", "15"], allowance="10"),
                     row("b", "keep")],
            "subtotal": "29.5", "bond_base": "70.5", "bond_factor": "0.025",
            "bond_increment": "1", "bond": "3",
        })
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["subtotal"], "29.5")
        self.assertEqual(result["bond"], "3")
        self.assertEqual(result["tdp"][0]["rows"][-1]["amount"], "3")

    def test_exclude_and_exact_decimal_no_rounding(self):
        result = self.calculate({
            "rows": [row("a", "exclude"),
                     row("b", "replace", quantity="0.1", unit="m", price="0.2")],
            "subtotal": "0.02", "bond_base": "0", "bond_factor": "5",
            "bond_increment": "0.1", "bond": "0.1",
        })
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["bond"], "0.1")
        self.assertEqual(result["subtotal"], "0.02")

    def test_missing_or_wrong_claim_returns_preview_but_not_success(self):
        for claim in (None, "", "999"):
            data = {"rows": [row("a", "keep"), row("b", "keep")]}
            if claim is not None:
                data["subtotal"] = claim
            result = self.calculate(data)
            self.assertFalse(result["ok"])
            self.assertEqual(result["subtotal"], "22")
            self.assertTrue(result["tdp"])

    def test_invalid_scope_never_produces_a_total(self):
        cases = [
            [row("a", "keep")],
            [row("a", "keep"), row("a", "flag"), row("b", "keep")],
            [row("a", "keep"), row("b", "keep"), row("a", "add")],
            [row("a", "keep"), row("b", "keep"), row("unknown", "replace")],
            [row("a", "keep"), row("b", "keep"), row("__subtotal__", "add")],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                result = self.calculate({"rows": rows, "subtotal": "22"})
                self.assertFalse(result["ok"])
                self.assertIsNone(result["subtotal"])
                self.assertEqual(result["tdp"], [])
        inv = inventory()
        inv.append(dict(inv[0]))
        self.assertFalse(self.calculate({"rows": [row("a", "keep"), row("b", "keep")],
                                        "subtotal": "22"}, inv)["ok"])

    def test_rejects_invalid_inputs_and_ambiguous_measurements(self):
        for bad in (
            row("a", "replace", quantity="1e2", unit="ea", price="2"),
            row("a", "replace", quantity="2", unit="ea", price="-1"),
            row("a", "replace", quantity="2", unit="ea", price="1",
                measurements=["3"], allowance="1"),
            row("a", "replace", unit="ea", price="1", measurements=["3", "-1"], allowance="1"),
            dict(row("a", "exclude"), reason=" "),
            dict(row("a", "keep"), source=""),
        ):
            with self.subTest(bad=bad):
                result = self.calculate({"rows": [bad, row("b", "keep")], "subtotal": "12"})
                self.assertFalse(result["ok"])
                self.assertIsNone(result["subtotal"])

    def test_bond_fields_and_claims(self):
        base = {"rows": [row("a", "keep"), row("b", "keep")], "subtotal": "22"}
        for fields in (
            {"bond_base": "0"},
            {"bond_base": "0", "bond_factor": "0.1", "bond_increment": "0", "bond": "0"},
            {"bond_base": "0", "bond_factor": "0.1", "bond_increment": "1", "bond": "2"},
        ):
            result = self.calculate(dict(base, **fields))
            self.assertFalse(result["ok"])
            self.assertEqual(result["subtotal"], "22")
        result = self.calculate(dict(base, bond_base="0", bond_factor="0.1",
                                     bond_increment="1", bond="3"))
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["bond"], "3")

    def test_encoder_failure_is_not_reported_as_success(self):
        with patch.object(schedule, "_encode_frames", side_effect=FileNotFoundError()):
            result = schedule.calculate(inventory(), {
                "rows": [row("a", "keep"), row("b", "keep")], "subtotal": "22"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["subtotal"], "22")
        self.assertEqual(result["tdp"], [])
        self.assertTrue(any("TDP encoding failed" in e for e in result["errors"]))

    def test_source_specifications_check_priced_rows(self):
        specs = [dict(kind="access ramp", material="asphalt", source="plan note"),
                 dict(kind="pipe", material="RCP", diameter_in="60", source="profile"),
                 dict(kind="curb inlet", type="G", source="detail")]
        def run(description, unit, action="add", facts=specs):
            rows = [row("a", "keep"), row("b", "keep")]
            ident = "c" if action == "add" else "a"
            priced = row(ident, action, quantity="1", unit=unit, price="5",
                         rate_description=description)
            if action == "replace":
                rows[0] = priced
            else:
                rows.append(priced)
            with patch.object(schedule, "_encode_frames", return_value=[]):
                return schedule.calculate(inventory(), {"rows": rows,
                    "subtotal": "27" if action == "add" else "17"}, specs=facts)
        for description, unit in (("Aggregate access ramp", "ea"),
                                  ("48-inch RCP pipe", "ft"),
                                  ("Type H curb inlet", "ea"),
                                  ("Type G curb inlet", "ft")):
            for action in ("add", "replace"):
                with self.subTest(description=description, action=action):
                    result = run(description, unit, action)
                    self.assertFalse(result["ok"])
                    self.assertIsNone(result["subtotal"])
                    self.assertTrue(any("conflicts" in e for e in result["errors"]))
        for description, unit in (("Asphalt access ramp", "ea"),
                                  ('60-inch RCP pipe', "ft"), ("Type G curb inlet", "ea")):
            self.assertTrue(run(description, unit)["ok"])
        ambiguous = specs + [dict(kind="access ramp", material="aggregate", source="other note")]
        self.assertTrue(run("Aggregate access ramp", "ea", facts=ambiguous)["ok"])

    def test_invalid_specifications_and_missing_rate_description(self):
        data = {"rows": [row("a", "keep"), row("b", "keep"),
                         row("c", "add", quantity="1", unit="ea", price="5")], "subtotal": "27"}
        for specs in ({}, [{"kind": "pipe", "source": "plan", "diameter_in": "-1"}],
                      [{"kind": "pipe", "source": "plan"}]):
            result = schedule.calculate(inventory(), data, specs=specs)
            self.assertFalse(result["ok"])
            self.assertIsNone(result["subtotal"])

    def test_surface_layers_depth_units_and_case(self):
        def check(description, unit, spec):
            rows = [row("a", "keep"), row("b", "keep"),
                    row("c", "add", quantity="1", unit=unit, price="5",
                        rate_description=description)]
            with patch.object(schedule, "_encode_frames", return_value=[]):
                return schedule.calculate(inventory(), {"rows": rows, "subtotal": "27"},
                                          specs=[dict(source="plan", **spec)])
        ramp = dict(kind="access ramp", material="asphalt")
        self.assertFalse(check("Aggregate access ramp", "EA", ramp)["ok"])
        self.assertTrue(check("AC over aggregate access ramp", "EA", ramp)["ok"])
        self.assertFalse(check("AC over aggregate access ramp", "EA",
                               dict(kind="access ramp", material="aggregate"))["ok"])
        self.assertTrue(check("Manhole additional depth", "VF", dict(kind="manhole"))["ok"])
        self.assertFalse(check("Manhole additional depth", "EA", dict(kind="manhole"))["ok"])
        self.assertTrue(check('60-inch rcp pipe', "LF",
                              dict(kind="pipe", material="RCP", diameter_in="60"))["ok"])
        self.assertFalse(check('48-inch rcp pipe', "LF",
                               dict(kind="pipe", material="RCP", diameter_in="60"))["ok"])

    def test_pipe_materials_and_multiple_source_facts(self):
        specs = [dict(kind="pipe", material="PVC", diameter_in="18", source="profile"),
                 dict(kind="pipe", material="HDPE", diameter_in="24", source="detail"),
                 dict(kind="pipe", diameter_in="18", source="reach"),
                 dict(kind="pipe", diameter_in="36", source="other reach")]
        def check(description):
            rows = [row("a", "keep"), row("b", "keep"),
                    row("c", "add", quantity="1", unit="LF", price="5",
                        rate_description=description)]
            with patch.object(schedule, "_encode_frames", return_value=[]):
                return schedule.calculate(inventory(), {"rows": rows, "subtotal": "27"}, specs=specs)
        self.assertTrue(check("18-inch pvc pipe")["ok"])
        self.assertTrue(check("24-inch HDPE pipe")["ok"])
        self.assertTrue(check("36-inch pipe")["ok"])
        self.assertFalse(check("48-inch PVC pipe")["ok"])
        self.assertFalse(check("18-inch HDPE pipe")["ok"])
        self.assertFalse(check("24-inch PVC pipe")["ok"])

    def test_pipe_material_evidence_and_dominance(self):
        specific = dict(kind="pipe", material="PVC", diameter_in="18", source="profile")
        generic = dict(kind="pipe", diameter_in="18", source="reach")
        other = dict(kind="pipe", material="HDPE", diameter_in="18", source="other")
        for facts in ([specific, generic], [generic, specific], [specific]):
            specs = schedule._specifications(facts)
            with self.assertRaisesRegex(ValueError, "lacks required material"):
                schedule._compatible_rate("18-inch pipe", "LF", specs)
            schedule._compatible_rate("18-inch PVC pipe", "LF", specs)
            with self.assertRaisesRegex(ValueError, "material conflicts"):
                schedule._compatible_rate("18-inch HDPE pipe", "LF", specs)
        # A genuinely ambiguous material or a diameter-only source cannot
        # establish a single required material.
        for facts in ([specific, other, generic], [generic]):
            schedule._compatible_rate("18-inch pipe", "LF", schedule._specifications(facts))

    def test_layer_thickness_and_pipe_shorthand(self):
        def check(description, unit, spec):
            rows = [row("a", "keep"), row("b", "keep"),
                    row("c", "add", quantity="1", unit=unit, price="5",
                        rate_description=description)]
            with patch.object(schedule, "_encode_frames", return_value=[]):
                return schedule.calculate(inventory(), {"rows": rows, "subtotal": "27"},
                                          specs=[dict(source="plan", **spec)])
        for description in ('Access ramp, 4-inch AC over 6-inch aggregate base',
                            'Access ramp, AC 3 inches over 8 inches aggregate base',
                            'Access ramp, 2" asphalt over 5" aggregate base',
                            'Access ramp, asphalt 2.5″ over 7.5″ aggregate base'):
            with self.subTest(description=description):
                self.assertTrue(check(description, "EA", dict(kind="access ramp", material="asphalt"))["ok"])
                self.assertFalse(check(description, "EA", dict(kind="access ramp", material="aggregate"))["ok"])
        for description, material in (("18-inch PVC", "PVC"), ('48" HDPE', "HDPE")):
            with self.subTest(description=description):
                diameter = description.split('-')[0] if '-' in description else '48'
                self.assertTrue(check(description, "LF", dict(kind="pipe", material=material,
                                                               diameter_in=diameter))["ok"])
                self.assertFalse(check(description, "LF", dict(kind="pipe", material=material,
                                                                diameter_in="12"))["ok"])

    def test_encoder_splits_large_frames_and_checks_returned_rows(self):
        rows = [{"row_id": str(i), "status": "keep", "amount": "1", "unit": "USD"}
                for i in range(5)]
        def run(_cmd, *, input, **_kw):
            batch = json.loads(input)
            if len(batch) > 2:
                return subprocess.CompletedProcess([], 1, b"", b"frame exceeds 6000 bytes")
            frame = {"status": "complete", "truncated": False, "rows": batch}
            return subprocess.CompletedProcess([], 0, json.dumps(frame).encode(), b"")
        with patch.object(schedule.subprocess, "run", side_effect=run):
            frames = schedule._encode_frames(rows)
        self.assertEqual([r for f in frames for r in f["rows"]], rows)
        with patch.object(schedule.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, b'{"status":"complete","truncated":true,"rows":[]}', b"")):
            with self.assertRaises(ValueError):
                schedule._encode_frames(rows)

    @unittest.skipUnless(os.environ.get("PLE_TDP_TEST_BINARY"), "set PLE_TDP_TEST_BINARY for encoder integration")
    def test_real_encoder(self):
        binary = Path(os.environ["PLE_TDP_TEST_BINARY"])
        with patch.object(schedule, "_encoder_path", return_value=binary):
            result = schedule.calculate(inventory(), {
                "rows": [row("a", "keep"), row("b", "keep")], "subtotal": "22"})
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["tdp"][0]["rows"][-1]["amount"], "22")


if __name__ == "__main__":
    unittest.main()
