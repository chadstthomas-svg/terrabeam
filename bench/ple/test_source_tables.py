import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from source_tables import matches_schedule, pdf_rates, rates, read_source, schedule_references, section_rows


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

    def test_section_boundaries_and_duplicate_tables(self):
        subsection = [["SECTION 4.1 — Site work"], *self.rows[1:-1],
                      [None, "Section 4.1 Subtotal", None, None, None, "6.15"]]
        self.assertEqual(section_rows(subsection, "4", "x"), [])
        wrong_footer = [*self.rows[:-1], [None, "Section 4.1 Subtotal", None, None, None, "6.15"]]
        with self.assertRaisesRegex(ValueError, "unmatched section subtotal"):
            section_rows(wrong_footer, "4", "x")
        with self.assertRaisesRegex(ValueError, "multiple section tables"):
            section_rows(self.rows + self.rows, "4", "x")

    def test_published_rates(self):
        text="4.10\nTrench\nLF\n$1,220.00\n4.20\nValve\nEA\nActual, ≥ $100\n5.01\nOther\nEA\n$5.00"
        rows=list(rates(text,"4","schedule p4"))
        self.assertEqual([r["price"] for r in rows], ["1220.00","Actual, ≥ $100"])
        self.assertEqual(rows[0]["source"],"schedule p4")

    def test_malformed_scoped_rates_are_not_silently_omitted(self):
        for tail in ("4.20\nValve\nEA\n$oops", "4.20\nValve\n???\n$2.00", "4.20\nValve"):
            with self.assertRaisesRegex(ValueError, "scoped rate"):
                list(rates("4.10\nTrench\nLF\n$1.00\n" + tail, "4", "schedule"))

    def test_source_snapshot_rejects_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real").mkdir()
            (root / "real" / "data").write_bytes(b"source")
            (root / "file-link").symlink_to(root / "real" / "data")
            (root / "dir-link").symlink_to(root / "real", target_is_directory=True)
            self.assertEqual(read_source(root, root / "real" / "data"), b"source")
            for path in (root / "file-link", root / "dir-link" / "data"):
                with self.assertRaises((OSError, ValueError)):
                    read_source(root, path)

    def test_schedule_identity_and_effective_date(self):
        refs = schedule_references("Prices per Clark County Uniform Unit Cost Schedule, effective 01/01/2026.")
        self.assertEqual(refs, {("clark county", "01/01/2026")})
        identity, = refs
        self.assertTrue(matches_schedule("CLARK COUNTY\nUNIFORM UNIT COST SCHEDULE\nEffective Date: 01/01/2026", identity))
        self.assertFalse(matches_schedule("Other County Uniform Unit Cost Schedule Effective 01/01/2026", identity))
        self.assertFalse(matches_schedule("Clark County Uniform Unit Cost Schedule Effective 01/01/2025", identity))
        self.assertFalse(matches_schedule("Clark County Uniform Unit Cost Schedule Effective 01/01/2027 "
                                          "Supersedes 01/01/2026", identity))

    def test_invalid_pdf_worker_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "invalid, mismatched, or oversized"):
            pdf_rates(b"not a PDF", "4", "schedule.pdf", ("clark county", "01/01/2026"))
