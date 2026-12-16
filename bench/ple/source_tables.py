"""Read only assignment-named workbooks and local price schedules in the task sandbox."""
import json
import os
import re
import sys
import zipfile
from decimal import Decimal
from pathlib import Path


def number(value):
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,10})?", text):
        raise ValueError("missing or invalid numeric cell")
    return text


def section_rows(rows, section, source):
    """Require a bounded table, explicit section footer and matching carried sum."""
    active = header = False
    found = {}
    for n, row in enumerate(rows, 1):
        cells = [str(c).strip() if c is not None else "" for c in row]
        if not any(cells):
            continue
        label = " ".join(cells[:2]).strip()
        if not active:
            active = bool(re.match(rf"section\s+{re.escape(section)}\b", label, re.I))
            continue
        if re.search(r"\bsubtotal\b", label, re.I):
            if not re.search(rf"section\s+{re.escape(section)}\b", label, re.I):
                raise ValueError("unmatched section subtotal")
            if not found or len(cells) < 6 or Decimal(number(cells[5])) != sum(Decimal(r["amount"]) for r in found.values()):
                raise ValueError("source subtotal mismatch")
            return list(found.values())
        if not header:
            header = [x.lower() for x in cells[:6]] == [
                "item", "description", "quantity", "unit", "unit price", "extended cost"]
            if not header:
                raise ValueError("unsupported schedule columns")
            continue
        if len(cells) < 6:
            raise ValueError("short schedule row")
        item, description, qty, unit, price, amount = cells[:6]
        if (not re.fullmatch(re.escape(section) + r"\.\d+", item)
                or item in found or not description or not unit or len(found) >= 100):
            raise ValueError("ambiguous schedule row")
        found[item] = dict(id=item, description=description, quantity=number(qty),
                           unit=unit, price=number(price), amount=number(amount),
                           source=f"{source}!{n}")
    if active:
        raise ValueError("missing section subtotal")
    return []


def rates(text, section, source):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    for i, item in enumerate(lines[:-3]):
        if not re.fullmatch(re.escape(section) + r"\.\d+", item):
            continue
        description, unit, raw = lines[i+1:i+4]
        if not re.fullmatch(r"[A-Za-z]{1,8}", unit):
            continue
        if re.match(r"^actual\b", raw, re.I):
            price = raw
        elif re.fullmatch(r"\$(?:\d+|\d{1,3}(?:,\d{3})+)\.\d{2}", raw):
            price = number(raw[1:].replace(",", ""))
        else:
            continue
        yield dict(id=item, description=description, unit=unit, price=price, source=source)


def extract(root, instruction):
    import openpyxl
    sections = set(re.findall(r"\bsection\s+(\d+)\b", instruction, re.I))
    if len(sections) != 1:
        raise ValueError("one numbered section required")
    section = sections.pop()
    books, pdfs = [], []
    for parent, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for filename in files:
            p = Path(parent) / filename
            if p.is_symlink() or not p.is_file() or p.stat().st_size > 16000000:
                continue
            if p.suffix.lower() == ".xlsx" and re.search(
                    r"(?<!\w)" + re.escape(p.stem) + r"(?!\w)", instruction, re.I):
                books.append(p)
            if p.suffix.lower() == ".pdf" and re.search(
                    r"(cost|price|rate)[ _-]*(schedule|list|sheet)", p.stem, re.I):
                pdfs.append(p)
    if not 1 <= len(books) <= 8 or len(pdfs) != 1:
        raise ValueError("ambiguous or missing sources")
    result = dict(section=section, inventory=[], references=[], rates=[])
    for p in sorted(books):
        with zipfile.ZipFile(p) as z:
            if sum(x.file_size for x in z.infolist()) > 32000000:
                raise ValueError("oversized workbook")
        book = openpyxl.load_workbook(p, data_only=True, read_only=True, keep_links=False)
        try:
            for sheet in book:
                if not sheet.max_row or sheet.max_row > 2000 or not sheet.max_column or sheet.max_column > 80:
                    raise ValueError("unsupported sheet dimensions")
                source = f"{p.name}/{sheet.title}"
                rows = list(sheet.values)
                items = section_rows(rows, section, source)
                if items:
                    if result["inventory"]:
                        raise ValueError("multiple source tables")
                    result["inventory"] = items
                if re.search(r"\b(schedule|summary)\b", sheet.title, re.I):
                    for i,row in enumerate(rows,1):
                        if any(isinstance(x,(int,float)) for x in row) or str(row[0]).lower() in ("reach","item"):
                            result["references"].append([f"{source}!{i}", *row])
        finally:
            book.close()
    if not result["inventory"]:
        raise ValueError("no complete source table")
    import fitz
    with fitz.open(pdfs[0]) as doc:
        if len(doc) > 200:
            raise ValueError("oversized schedule")
        for n,page in enumerate(doc,1):
            result["rates"].extend(rates(page.get_text(), section, f"{pdfs[0].name} p{n}"))
    ids = [r["id"] for r in result["rates"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("ambiguous or missing published prices")
    return result


if __name__ == "__main__":
    data = extract(Path.cwd(), json.loads(sys.stdin.read()))
    output = json.dumps(data, separators=(",", ":"), default=str)
    if len(output) > 48000:
        raise ValueError("oversized source packet")
    print(output)
