import io
import json
import unittest
import zipfile
from unittest.mock import AsyncMock, Mock, patch

from source_gate import Gate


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
        self.session.exec.return_value=dict(exit_code=0,truncated=True,output="{}")
        gate=Gate(self.session)
        await gate.load()
        self.assertFalse(gate.packet)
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
        result=dict(ok=True,errors=[],subtotal="12.50",bond="2000",tdp=[{"rows":[]}])
        with patch("source_gate.calculate",return_value=result):
            await gate.submit({"rows":[{"id":"4.01","action":"keep"}]})
        self.session.read_file.return_value=memo("112.50 and $2,000")
        self.assertTrue(await gate.before_final())
        self.session.read_file.return_value=memo("$12.50 and $2,000.")
        self.assertFalse(await gate.before_final())
        self.assertEqual(await gate.finish("done"),"done")
        await gate.submit({"rows":[{"id":"4.01","action":"replace","price":"10"}]})
        self.assertIn("INCOMPLETE",await gate.finish("stale"))

    async def test_claim_requires_bond(self):
        with patch("source_gate.calculate",return_value=dict(ok=True,errors=[],subtotal="1",tdp=[{}])):
            answer=json.loads(await self.gate.submit({"rows":[]}))
        self.assertFalse(answer["ok"])
        self.assertIsNone(self.gate.accepted)
