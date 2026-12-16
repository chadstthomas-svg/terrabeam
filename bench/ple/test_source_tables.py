import importlib.util
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from source_tables import (extract, matches_schedule, pdf_rates, rates, read_source, run_worker,
                           schedule_references, section_rows, sheet_schedule_references)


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

    def test_line_extensions_are_checked(self):
        self.rows[2][2] = 9
        with self.assertRaisesRegex(ValueError, "extension mismatch"):
            section_rows(self.rows, "4", "x")

    def test_adjacent_schedule_dates_and_named_places(self):
        for place in ("State of California", "City of Austin", "District of Columbia"):
            title = f"{place.upper()} UNIFORM UNIT COST SCHEDULE"
            expected = {(place.casefold(), "01/01/2026")}
            self.assertEqual(sheet_schedule_references([[title], ["Effective 01/01/2026"]]), expected)
            self.assertEqual(sheet_schedule_references([[title, "Effective 01/01/2026"]]), expected)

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
        self.assertFalse(matches_schedule("NORTH CLARK COUNTY UNIFORM UNIT COST SCHEDULE "
                                          "Effective 01/01/2026", identity))
        self.assertEqual(schedule_references("CLARK COUNTY UNIFORM UNIT COST SCHEDULE, EFFECTIVE 01/01/2026"), refs)
        self.assertFalse(matches_schedule("Notice effective 01/01/2026.\n"
                                          "CLARK COUNTY UNIFORM UNIT COST SCHEDULE\nEffective 01/01/2025", identity))
        self.assertFalse(matches_schedule("CLARK COUNTY UNIFORM UNIT COST SCHEDULE Effective 01/01/2026\n"
                                          "Other notice effective 01/01/2025", identity))
        self.assertEqual(schedule_references("Clark County Uniform Unit Cost Schedule. "
                                             "Prior contract effective 01/01/2026."), set())

    def test_named_schedule_with_spaces(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Estimate.xlsx").write_bytes(b"workbook")
            (root / "Clark County Price Schedule.pdf").write_bytes(b"pdf")
            packet = {"inventory": [{"id": "4.10"}, {"id": "4.20"}], "references": [],
                      "identities": [["clark county", "01/01/2026"]]}
            with patch("source_tables.run_worker", return_value=packet), patch(
                    "source_tables.pdf_rates", return_value=[{"id": "4.10"}]):
                result = extract(root, "Section 4 Estimate: use Clark County Price Schedule.pdf")
            self.assertEqual(result["rates"][0]["id"], "4.10")
            self.assertEqual([r["id"] for r in result["inventory"]], ["4.10", "4.20"])

    @unittest.skipUnless(importlib.util.find_spec("pymupdf"), "PyMuPDF not installed")
    def test_valid_pdf_worker(self):
        import pymupdf
        with pymupdf.open() as doc:
            cover = doc.new_page()
            cover.insert_text((72, 72), "Cover page")
            page = doc.new_page()
            page.insert_text((72, 72), "Clark County Public Works - Uniform Unit Cost Schedule\n"
                             "Effective 01/01/2026\n4.10\nTrench\nLF\n$1.00")
            data = doc.tobytes()
        result = pdf_rates(data, "4", "schedule.pdf", ("clark county", "01/01/2026"))
        self.assertEqual([(r["id"], r["price"]) for r in result], [("4.10", "1.00")])

    @unittest.skipUnless(importlib.util.find_spec("openpyxl"), "openpyxl not installed")
    def test_workbook_worker_bounds_expanded_references(self):
        import openpyxl
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.title = "Summary"
        for _ in range(100):
            sheet.append([1, "x" * 1000])
        data = io.BytesIO()
        book.save(data)
        with self.assertRaisesRegex(ValueError, "invalid, mismatched, or oversized"):
            run_worker("--workbook-worker", ["4", "Estimate.xlsx"], data.getvalue())

    def test_invalid_pdf_worker_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "invalid, mismatched, or oversized"):
            pdf_rates(b"not a PDF", "4", "schedule.pdf", ("clark county", "01/01/2026"))
