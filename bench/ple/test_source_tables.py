import unittest
from source_tables import rates, section_rows


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [["SECTION 4 — Site work"],
                     ["Item","Description","Quantity","Unit","Unit Price","Extended Cost"],
                     ["4.10","Trench",3,"LF","2.05","6.15"],
                     [None,"Section 4 Subtotal",None,None,None,"6.15"]]

    def test_provenance_and_scope(self):
        self.assertEqual(section_rows(self.rows,"3","x"),[])
        row, = section_rows(self.rows,"4","workbook/sheet")
        self.assertEqual((row["id"], row["amount"], row["source"]), ("4.10","6.15","workbook/sheet!3"))

    def test_no_silent_partial_inventory(self):
        for rows in (self.rows[:-1],self.rows[:2]+self.rows[3:],self.rows[:3]+self.rows[2:],
                     self.rows[:2]+[["4.1","bad"]]+self.rows[3:]):
            with self.assertRaises(ValueError):
                section_rows(rows,"4","x")
        self.rows[2][-1] = "6"
        with self.assertRaisesRegex(ValueError,"subtotal"):
            section_rows(self.rows,"4","x")

    def test_published_rates(self):
        text="4.10\nTrench\nLF\n$1,220.00\n4.20\nValve\nEA\nActual, ≥ $100\n5.01\nOther\nEA\n$5.00"
        rows=list(rates(text,"4","schedule p4"))
        self.assertEqual([r["price"] for r in rows], ["1220.00","Actual, ≥ $100"])
        self.assertEqual(rows[0]["source"],"schedule p4")
