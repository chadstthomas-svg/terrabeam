import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import AsyncMock, Mock, patch

from source_gate import Gate, _DOCX_SNAPSHOT, document_amounts, requested_docx


def memo(text):
    file = io.BytesIO()
    with zipfile.ZipFile(file,"w") as doc:
        doc.writestr("word/document.xml", '<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:r><w:t>'+text+'</w:t></w:r></w:p>')
    return file.getvalue()


class TestGate(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = Mock(instruction="Estimate Section 4 bond in Files/Final.docx",workdir="/work",
                            log=AsyncMock(),read_file=AsyncMock(),exec=AsyncMock())
        self.session.time_left.return_value = 420
        self.gate = Gate(self.session)
        self.gate.packet = dict(inventory=[dict(id="4.01",source="book!1")],
            rates=[dict(id="4.02",price="12",unit="LF",description="Extra length beyond standard"),
                   dict(id="4.03",price="Actual, minimum",unit="EA",description="Connector")])

    def test_rates(self):
        row=dict(id="4.01",action="replace",rate_id="4.02",quantity="2")
        for bad in (row,dict(row,price="0"),dict(row,rate_id="4.03"),dict(row,rate_id="unknown")):
            with self.assertRaises(ValueError):
                self.gate.price(bad)
        row.pop("quantity")
        out=self.gate.price(dict(row,measurements=["3","4"],allowance="2"))
        self.assertEqual((out["price"],out["unit"]),("12","LF"))

    async def test_no_inventory(self):
        self.session.exec.return_value=dict(exit_code=0,truncated=True,output="private source content")
        gate=Gate(self.session)
        reason = await gate.load()
        self.assertFalse(gate.packet)
        self.assertIn("truncated", reason)
        self.assertNotIn("private source content", str(self.session.log.await_args_list))
        self.assertIn("INCOMPLETE",await gate.finish("claim"))

    async def test_no_bypass(self):
        gate=self.gate
        for _ in range(3):
            self.assertTrue(await gate.before_final())
        self.assertFalse(await gate.before_final())
        self.assertIn("INCOMPLETE",await gate.finish("done"))
        gate.accepted={"subtotal":"10","bond":"2000"}
        self.assertIn("INCOMPLETE",await gate.finish("cut off"))

    async def test_claims_and_docx(self):
        gate=self.gate
        gate.initial_docs={}
        gate.docx_snapshot=AsyncMock(return_value={"/work/Files/Final.docx":[1, 2]})
        result=dict(ok=True,errors=[],subtotal="12.50",bond="2000",tdp=[{"rows":[]}])
        with patch("source_gate.calculate",return_value=result):
            await gate.submit({"rows":[{"id":"4.01","action":"keep"}]})
        self.session.read_file.return_value=memo("112.50 and $2,000")
        self.assertTrue(await gate.before_final())
        self.session.read_file.return_value=memo("Corrected section subtotal $12.50. Revised rounded bond $2,000.")
        self.assertFalse(await gate.before_final())
        self.assertEqual(await gate.finish("done"),"done")
        self.session.read_file.return_value=memo("Subtotal $10.00. Bond $2,000. Item $12.50.")
        self.assertIn("INCOMPLETE", await gate.finish("changed after check"))
        await gate.submit({"rows":[{"id":"4.01","action":"replace","price":"10"}]})
        self.assertIn("INCOMPLETE",await gate.finish("stale"))

    def test_output_path_and_signed_amounts(self):
        self.assertEqual(requested_docx('Read Input.docx; saved as Correspondence/Client/Memo_to_Callaway_2026-10-31.docx.'),
                         ["Correspondence/Client/Memo_to_Callaway_2026-10-31.docx"])
        self.assertEqual(requested_docx('Read Input.docx and save as "/tmp/Final Report.docx".'),
                         ["/tmp/Final Report.docx"])
        self.assertEqual(requested_docx('Save as Files/Final Report.docx.'), ["Files/Final Report.docx"])
        self.assertEqual(requested_docx('Prepare estimate in Input.docx and save as Output.docx.'), ["Output.docx"])
        for text in ("Reconciled subtotal -$12.50", "Reconciled subtotal ($12.50)",
                     "Reconciled subtotal $-12.50", "Reconciled subtotal $12.50-",
                     "Reconciled subtotal $12.50%", "Reconciled subtotal $12.50 CR",
                     "Reconciled subtotal $12.50 DR", "Reconciled subtotal $12.50abc"):
            self.assertFalse(document_amounts(memo(text))["subtotal"])
        self.assertFalse(document_amounts(memo("Item $12.50"))["subtotal"])
        self.assertFalse(document_amounts(memo("Subtotal $12.50. Bond $2,000."))["subtotal"])
        from decimal import Decimal
        amounts = document_amounts(memo("Original subtotal $10.00. Bond $1,000. "
                                        "Reconciled subtotal: $12.50. Reconciled bond: $2,000."))
        self.assertEqual(amounts, {"subtotal": {Decimal("12.50")}, "bond": {Decimal("2000")}})
        self.assertFalse(document_amounts(memo("Subtotal $12.50. Reconciled subtotal: -$12.50."))["subtotal"])

    def test_table_and_split_runs(self):
        data=io.BytesIO()
        ns='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
        xml=(f'<w:document xmlns:w="{ns}"><w:body><w:tbl><w:tr>'
             '<w:tc><w:p><w:r><w:t>Reconciled Sub</w:t></w:r><w:r><w:t>total</w:t></w:r></w:p></w:tc>'
             '<w:tc><w:p><w:r><w:t>$12.50</w:t></w:r></w:p></w:tc></w:tr>'
             '<w:tr><w:tc><w:p><w:r><w:t>Reconciled Bond</w:t></w:r></w:p></w:tc>'
             '<w:tc><w:p><w:r><w:t>$2,000</w:t></w:r></w:p></w:tc></w:tr>'
             '</w:tbl></w:body></w:document>')
        with zipfile.ZipFile(data, "w") as doc:
            doc.writestr("word/document.xml", xml)
        from decimal import Decimal
        self.assertEqual(document_amounts(data.getvalue()),
                         {"subtotal": {Decimal("12.50")}, "bond": {Decimal("2000")}})

    def test_separate_table_rows_do_not_associate_labels_with_amounts(self):
        data = io.BytesIO()
        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xml = (f'<w:document xmlns:w="{ns}"><w:body><w:tbl>'
               '<w:tr><w:tc><w:p><w:r><w:t>Reconciled bond</w:t></w:r></w:p></w:tc></w:tr>'
               '<w:tr><w:tc><w:p><w:r><w:t>$2,000</w:t></w:r></w:p></w:tc></w:tr>'
               '</w:tbl></w:body></w:document>')
        with zipfile.ZipFile(data, "w") as doc:
            doc.writestr("word/document.xml", xml)
        self.assertEqual(document_amounts(data.getvalue()), {"subtotal": set(), "bond": set()})

    async def test_unnamed_word_output_requires_a_changed_document(self):
        self.session.instruction="Prepare a Word memo with the section subtotal."
        gate=Gate(self.session)
        gate.accepted={"subtotal":"12.50"}
        gate.initial_docs={"Input.docx":[1, 2]}
        with patch.object(gate, "docx_snapshot", new=AsyncMock(return_value={"Input.docx":[1, 2]})):
            self.assertFalse(await gate.verify_memo())
        with patch.object(gate, "docx_snapshot", new=AsyncMock(return_value={"Input.docx":[1, 2], "Memo.docx":[3, 4]})):
            self.session.read_file.return_value=memo("Reconciled subtotal: $12.50")
            self.assertTrue(await gate.verify_memo())

    async def test_any_docx_reference_requires_a_changed_document(self):
        self.session.instruction="Deliver Final.docx"
        gate=Gate(self.session)
        self.assertTrue(gate.word_required)
        gate.accepted={"subtotal":"12.50"}
        gate.initial_docs={"/work/Final.docx":[1, 2]}
        with patch.object(gate, "docx_snapshot", new=AsyncMock(return_value=gate.initial_docs)):
            self.assertFalse(await gate.verify_memo())
        with patch.object(gate, "docx_snapshot", new=AsyncMock(return_value={"/work/Final.docx":[3, 4]})):
            self.session.read_file.return_value=memo("Reconciled subtotal: $12.50")
            self.assertTrue(await gate.verify_memo())

    async def test_wrong_named_output(self):
        self.session.instruction="Save as Client/Final.docx"
        gate=Gate(self.session)
        gate.accepted={"subtotal":"12.50"}
        gate.initial_docs={}
        self.session.read_file.return_value=memo("Reconciled subtotal: $12.50")
        gate.docx_snapshot=AsyncMock(return_value={"/work/Other.docx":[3,4]})
        self.assertFalse(await gate.verify_memo())
        gate.docx_snapshot=AsyncMock(return_value={"/work/Client/Final.docx":[3,4]})
        self.assertTrue(await gate.verify_memo())

    async def test_claim_requires_bond(self):
        with patch("source_gate.calculate",return_value=dict(ok=True,errors=[],subtotal="1",tdp=[{}])):
            answer=json.loads(await self.gate.submit({"rows":[]}))
        self.assertFalse(answer["ok"])
        self.assertIsNone(self.gate.accepted)


class OutputPathTests(unittest.TestCase):
    def test_snapshot_includes_absolute_paths(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as external:
            local = Path(root) / "Local.docx"
            other = Path(external) / "External report.docx"
            local.write_bytes(b"local")
            other.write_bytes(b"external")
            result = subprocess.run([sys.executable, "-I", "-c", _DOCX_SNAPSHOT, json.dumps([str(other)])],
                                    cwd=root, capture_output=True, text=True, check=True)
            self.assertEqual(set(json.loads(result.stdout)), {str(local), str(other)})

    def test_intervening_description_before_explicit_path(self):
        from source_gate import requested_docx
        instruction = "Prepare this in a memo for review, dated tomorrow, saved as Client/Final memo.docx."
        self.assertEqual(requested_docx(instruction), ["Client/Final memo.docx"])


class TestCoverage(unittest.TestCase):
    def test_scheduled_reaches_and_uncandidated_manholes(self):
        from source_gate import review_candidates, plan_specifications
        inventory = [dict(id="a", description="18-inch PVC pipe", unit="LF", quantity="40.5"),
                     dict(id="b", description="18-inch PVC pipe", unit="LF", quantity="9.5"),
                     dict(id="c", description="118-inch PVC pipe", unit="LF", quantity="100")]
        rates = [dict(id="r", description="18-inch PVC pipe", unit="LF"),
                 dict(id="m", description="Manhole, 48-inch", unit="EA")]
        plan = dict(specs=[dict(kind="manhole", diameter_in="48", source="plan")],
                    candidates=[dict(kind="scheduled reaches", source="sheet", diameter_in="18", length_ft="55"),
                                dict(kind="pipe", source="plan", diameter_in="18", material="PVC")])
        checks = review_candidates(dict(plan=plan, inventory=inventory, rates=rates))
        reaches = next(c for c in checks if c["kind"] == "scheduled reaches")
        self.assertEqual(reaches["booked_ids"], ["a", "b"])
        self.assertEqual(reaches["booked_length_ft"], "50.0")
        self.assertEqual(reaches["rate_candidates"], ["r"])
        self.assertEqual(checks[-1]["related_rates"], ["m"])
        specs = plan_specifications(plan)
        self.assertEqual(specs[1], dict(kind="pipe", source="sheet", diameter_in="18"))
        self.assertEqual(specs[2], dict(kind="pipe", source="plan", diameter_in="18", material="PVC"))

    def test_unbooked_and_related(self):
        from source_gate import review_candidates
        rates = [dict(id="a", description="18-inch PVC", unit="LF"),
                 dict(id="b", description="118-inch PVC", unit="LF"),
                 dict(id="c", description="Access ramp, asphalt", unit="SY")]
        plan = dict(candidates=[dict(kind="pipe", material="PVC", diameter_in="18", source="sheet")],
                    specs=[dict(kind="access ramp", material="aggregate")])
        checks = review_candidates(dict(plan=plan,inventory=rates[1:2],rates=rates))
        self.assertEqual(checks[0]["booked_ids"], [])
        self.assertEqual(checks[0]["rate_candidates"], ["a"])
        self.assertEqual(checks[1]["related_rates"], ["c"])

    def test_description_comes_from_schedule(self):
        gate = Gate(Mock(instruction="estimate"))
        gate.packet = dict(rates=[dict(id="r", description="Pipe", price="3", unit="LF")])
        row = dict(action="add",rate_id="r",quantity="2")
        self.assertEqual(gate.price(row)["rate_description"],"Pipe")
        with self.assertRaises(ValueError):
            gate.price(dict(row, rate_description="Other"))


class TestReconciliationRetries(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        encoder = patch("tdp_schedule._encode_frames", return_value=[{"rows": []}])
        encoder.start()
        self.addCleanup(encoder.stop)
        self.session = Mock(instruction="Estimate", log=AsyncMock(), time_left=Mock(return_value=420))
        self.gate = Gate(self.session)
        self.gate.packet = dict(inventory=[dict(id="A", description="Work", quantity="1",
                                                 unit="EA", price="10", amount="10", source="ledger")],
                                rates=[])

    async def test_repeated_failure_breaks_and_changed_valid_proposal_recovers(self):
        from source_gate import calculate
        bad = dict(rows=[dict(id="A", action="keep", reason="unchanged", source="ledger")], subtotal="9")
        with patch("source_gate.calculate", wraps=calculate) as calc:
            for _ in range(7):
                result = json.loads(await self.gate.submit(bad))
            self.assertEqual(calc.call_count, 4)
            self.assertIn("retry_limit", result)
            self.assertEqual(result["tdp"], [])
            self.assertIn("subtotal", result["retry_guidance"])
            exhausted = json.loads(await self.gate.submit(bad))
            self.assertTrue(exhausted["exhausted"])
            self.assertFalse(await self.gate.before_final())
            from source_gate import ReconciliationStopped
            for _ in range(2):
                self.assertTrue(json.loads(await self.gate.submit(bad))["exhausted"])
            with self.assertRaises(ReconciliationStopped):
                await self.gate.submit(bad)
            good = json.loads(await self.gate.submit(dict(bad, subtotal="10")))
            self.assertTrue(good["ok"])
            self.assertIsNotNone(self.gate.accepted)
            self.assertEqual(self.gate.failure_count, 0)

    async def test_targeted_update_preserves_other_rows_and_rechecks_claims(self):
        self.gate.packet["inventory"].append(dict(id="B", description="Other", quantity="1",
                                                   unit="EA", price="5", amount="5", source="ledger"))
        rows = [dict(id=i, action="keep", reason="unchanged", source="ledger") for i in ("A", "B")]
        preview = json.loads(await self.gate.submit(dict(rows=rows, subtotal="14")))
        self.assertEqual(preview["subtotal"], "15")
        corrected = json.loads(await self.gate.submit(dict(update_rows=[dict(rows[1], action="exclude")],
                                                              subtotal="10")))
        self.assertTrue(corrected["ok"])
        self.assertEqual(self.gate.last_rows[0], rows[0])
        missing_claim = json.loads(await self.gate.submit(dict(update_rows=[rows[1]])))
        self.assertFalse(missing_claim["ok"])
        self.assertEqual(missing_claim["subtotal"], "15")
        self.assertIsNone(self.gate.accepted)

    async def test_invalid_updates_do_not_certify(self):
        result = json.loads(await self.gate.submit(dict(update_rows=[])))
        self.assertFalse(result["ok"])
        row = dict(id="A", action="keep", reason="same", source="ledger")
        await self.gate.submit(dict(rows=[row], subtotal="10"))
        result = json.loads(await self.gate.submit(dict(update_rows=[row, row], subtotal="10")))
        self.assertFalse(result["ok"])
        self.assertIsNone(self.gate.accepted)

    async def test_malformed_requests_cannot_bypass_cutoff(self):
        from source_gate import ReconciliationStopped
        for payload in (dict(update_rows=[]), dict(restore_last_valid=True),
                        dict(restore_last_valid=True, rows=[])):
            gate = Gate(self.session)
            gate.packet = self.gate.packet
            for _ in range(10):
                result = json.loads(await gate.submit(payload))
            self.assertTrue(result["exhausted"])
            with self.assertRaises(ReconciliationStopped):
                await gate.submit(payload)
            good = dict(rows=[dict(id="A", action="keep", reason="same", source="ledger")], subtotal="10")
            self.assertTrue(json.loads(await gate.submit(good))["ok"])

    async def test_nonword_restore_returns_revalidated_result(self):
        good = dict(rows=[dict(id="A", action="keep", reason="same", source="ledger")], subtotal="10")
        await self.gate.submit(good)
        for _ in range(8):
            await self.gate.submit(dict(good, subtotal="9"))
        self.assertIn("Subtotal: $10", await self.gate.finish("old draft"))
        self.assertTrue(self.gate.checked)

    async def test_failed_update_keeps_comparison_without_certifying(self):
        good = dict(rows=[dict(id="A", action="keep", reason="unchanged", source="ledger")], subtotal="10")
        self.assertTrue(json.loads(await self.gate.submit(good))["ok"])
        bad = dict(rows=[dict(id="A", action="replace", rate_id="missing", reason="x", source="s")])
        result = json.loads(await self.gate.submit(bad))
        self.assertIn("id=A", result["errors"][0])
        self.assertEqual(result["previous_valid"]["subtotal"], "10")
        self.assertIsNone(self.gate.accepted)
        self.assertIsNotNone(self.gate.last_valid)
        self.assertIn("INCOMPLETE", await self.gate.finish("stale"))
        self.assertTrue(json.loads(await self.gate.submit({"restore_last_valid": True}))["ok"])
        self.assertIsNotNone(self.gate.accepted)

    async def test_calculator_error_names_row(self):
        bad = dict(rows=[dict(id="wrong", action="keep", reason="x", source="s")])
        result = json.loads(await self.gate.submit(bad))
        self.assertTrue(any("id=wrong" in e for e in result["errors"]))
        self.assertTrue(any("missing inventory id: A" in e for e in result["errors"]))

    async def test_memo_diagnostic_shows_expected_and_found(self):
        gate = self.gate
        self.session.instruction = "Write as Final.docx"
        self.session.workdir = "/work"
        self.session.read_file = AsyncMock(return_value=memo("Reconciled subtotal: $9"))
        gate = Gate(self.session)
        gate.accepted = dict(subtotal="10")
        gate.packet = {"inventory": []}
        gate.initial_docs = {}
        gate.docx_snapshot = AsyncMock(return_value={"/work/Final.docx": [1, 2]})
        message = await gate.before_final()
        self.assertIn("$10", message)
        self.assertIn("9", message)


class TestMemoRecovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / "Final.docx"
        async def execute(command, timeout):
            proc = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True)
            return dict(exit_code=proc.returncode, output=proc.stdout)
        async def read(path):
            return Path(path).read_bytes()
        self.session = Mock(instruction="Save as Final.docx", workdir=str(self.root),
                            log=AsyncMock(), exec=AsyncMock(side_effect=execute),
                            read_file=AsyncMock(side_effect=read), time_left=Mock(return_value=420))
        self.gate = Gate(self.session)
        self.gate.initial_docs = {}
        self.gate.packet = dict(inventory=[dict(id="A", description="Work", quantity="1",
                                               unit="EA", price="10", amount="10", source="ledger")],
                                rates=[])
        encoder = patch("tdp_schedule._encode_frames", return_value=[{"rows": []}])
        encoder.start()
        self.addCleanup(encoder.stop)

    def write_memo(self, text):
        ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
        with zipfile.ZipFile(self.output, "w") as doc:
            doc.writestr("word/document.xml", f'<w:document xmlns:w="{ns}"><w:body>'
                         f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>')

    def proposal(self, subtotal):
        return dict(rows=[dict(id="A", action="keep", reason="same", source="ledger")], subtotal=subtotal)

    async def test_exhausted_restores_verified_memo_and_revalidates(self):
        self.session.instruction = "Save as Final.docx"
        self.write_memo("Reconciled subtotal: $10")
        self.assertTrue(json.loads(await self.gate.submit(self.proposal("10")))["ok"])
        self.assertFalse(await self.gate.before_final())
        await self.gate.submit(self.proposal("9"))
        self.assertTrue(self.gate.memo_checkpoint["verified"])
        self.write_memo("Reconciled subtotal: $9")
        for _ in range(7):
            result = json.loads(await self.gate.submit(self.proposal("9")))
        self.assertTrue(result["exhausted"])
        self.assertIn("Reconciled calculation restored", await self.gate.finish("done"))
        self.assertTrue(self.gate.checked)
        self.assertIn("10", str(document_amounts(self.output.read_bytes())["subtotal"]))

    async def test_unverified_draft_is_marked_without_changing_figures(self):
        self.write_memo("Subtotal: $9")
        for _ in range(8):
            result = json.loads(await self.gate.submit(self.proposal("9")))
        self.assertTrue(result["exhausted"])
        self.assertFalse(await self.gate.before_final())
        answer = await self.gate.finish("done")
        self.assertIn("UNVERIFIED DRAFT", answer)
        with zipfile.ZipFile(self.output) as doc:
            xml = doc.read("word/document.xml")
        self.assertIn(b"UNVERIFIED DRAFT", xml)
        self.assertIn(b"$9", xml)
        self.assertIsNone(self.gate.accepted)

    async def test_terminal_recovery_is_idempotent(self):
        self.write_memo("Reconciled subtotal: $10")
        await self.gate.submit(self.proposal("10"))
        await self.gate.before_final()
        for _ in range(8):
            await self.gate.submit(self.proposal("9"))
        first = await self.gate.finish("done")
        self.assertIn("Reconciled calculation restored", first)
        self.assertFalse(self.gate.exhausted)
        checkpoint = self.gate.memo_checkpoint
        with patch("source_gate.calculate", side_effect=AssertionError("unexpected revalidation")):
            self.assertFalse(await self.gate.before_final())
            self.assertEqual(await self.gate.finish("different"), first)
        self.assertEqual(self.gate.memo_checkpoint, checkpoint)

    async def test_failed_restore_preserves_verified_checkpoint_and_draft_is_idempotent(self):
        self.write_memo("Reconciled subtotal: $10")
        await self.gate.submit(self.proposal("10"))
        await self.gate.before_final()
        for _ in range(8):
            await self.gate.submit(self.proposal("9"))
        checkpoint = self.gate.memo_checkpoint
        self.write_memo("Reconciled subtotal: $9")
        with patch("source_gate.calculate", return_value=dict(ok=False, errors=["invalid"], subtotal=None, tdp=[])):
            first = await self.gate.finish("done")
        self.assertIn("UNVERIFIED DRAFT", first)
        self.assertEqual(self.gate.memo_checkpoint, checkpoint)
        self.assertTrue(checkpoint["verified"])
        self.assertFalse(self.gate.exhausted)
        data = self.output.read_bytes()
        with zipfile.ZipFile(io.BytesIO(data)) as doc:
            xml = doc.read("word/document.xml")
            self.assertIn(b"$9", xml)
            self.assertNotIn(b"$10", xml)
        self.assertEqual(await self.gate.finish("again"), first)
        self.assertFalse(json.loads(await self.gate.submit(self.proposal("10")))["ok"])
        self.assertEqual(await self.gate.finish("again"), first)
        self.assertEqual(self.output.read_bytes(), data)
        self.assertIsNone(self.gate.accepted)

    async def test_restored_calculation_requires_exact_labelled_amount(self):
        self.write_memo("Subtotal: $9")
        await self.gate.submit(self.proposal("10"))
        for _ in range(8):
            await self.gate.submit(self.proposal("9"))
        answer = await self.gate.finish("done")
        self.assertIn("UNVERIFIED DRAFT", answer)
        self.assertIsNone(self.gate.accepted)

    async def test_checkpoint_does_not_follow_a_different_file(self):
        self.write_memo("Subtotal: $9")
        await self.gate.submit(self.proposal("9"))
        checkpoint = self.gate.memo_checkpoint
        self.output.rename(self.root / "Other.docx")
        await self.gate.checkpoint_memo()
        self.assertEqual(self.gate.memo_checkpoint, checkpoint)
        for _ in range(7):
            await self.gate.submit(self.proposal("9"))
        answer = await self.gate.finish("done")
        self.assertIn("INCOMPLETE", answer)
        self.assertFalse(self.output.exists())
        with zipfile.ZipFile(self.root / "Other.docx") as doc:
            self.assertNotIn(b"UNVERIFIED DRAFT", doc.read("word/document.xml"))

    async def test_failed_revalidation_never_certifies_old_memo(self):
        self.write_memo("Reconciled subtotal: $10")
        await self.gate.submit(self.proposal("10"))
        await self.gate.before_final()
        for _ in range(8):
            await self.gate.submit(self.proposal("9"))
        with patch("source_gate.calculate", return_value=dict(ok=False, errors=["invalid"], subtotal=None, tdp=[])):
            answer = await self.gate.finish("done")
        self.assertIn("UNVERIFIED DRAFT", answer)
        self.assertIsNone(self.gate.accepted)


class TestQuantityRoundingPermission(unittest.TestCase):
    def test_rounding_requires_quantity_context(self):
        from source_gate import quantity_round_up_requested
        self.assertFalse(quantity_round_up_requested("Round up the bond to the next increment."))
        self.assertTrue(quantity_round_up_requested("Round quantities up to whole units."))
        self.assertTrue(quantity_round_up_requested("Round pipe lengths to the next whole foot."))
        self.assertTrue(quantity_round_up_requested("Use the ceiling of each measured length."))
        self.assertFalse(quantity_round_up_requested("Round the bond up. Check quantities."))
