"""Read only assignment-named workbooks and local price schedules in the task sandbox."""
import json
import io
import os
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path

MAX_FILE = 16_000_000
MAX_PACKET = 48_000


def read_source(root, path):
    """Snapshot a regular file without following links in any path component."""
    relative = path.relative_to(root)
    if not relative.parts or any(p in (".", "..") for p in relative.parts):
        raise ValueError("invalid source path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE:
            raise ValueError("unsupported source file")
        data = f.read(MAX_FILE + 1)
        after = os.fstat(f.fileno())
        if (len(data) > MAX_FILE or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("source changed or exceeds size limit")
        return data


def schedule_date(tail):
    # The effective date must belong directly to this schedule title.
    match = re.match(r"\s*(?:for\s+Bonding\s+of\s+Subdivision\s+Improvements\s*)?"
                     r"[,;:–—-]?\s*effective(?:\s+date)?\s*:?\s*(\d{2}/\d{2}/\d{4})", tail, re.I)
    return match[1] if match else None


def schedule_references(text):
    """Extract the jurisdiction and effective date cited by the named estimate."""
    found = set()
    pattern = r"\b([a-z][a-z'-]*(?:[ \t]+[a-z][a-z'-]*){0,5})[ \t]+Uniform Unit Cost Schedule\b"
    for match in re.finditer(pattern, text, re.I):
        words = match[1].casefold().split()
        markers = {"per", "the", "with", "by", "in", "for"}
        start = max((i for i, word in enumerate(words) if word in markers), default=-1)
        words = words[start + 1:]
        named_place = len(words) >= 3 and words[0] in {"state", "city", "district"} and words[1] == "of"
        if not named_place and (not words or words[-1] not in {"county", "city", "parish", "state", "district", "municipality"}):
            continue
        date = schedule_date(text[match.end():match.end() + 160])
        if date:
            found.add((" ".join(words), date))
    return found


def matches_schedule(text, identity):
    jurisdiction, date = identity
    title = re.search(r"(?im)^([^\n]{0,100}?)\buniform\s+unit\s+cost\s+schedule\b", text)
    if not title:
        return False
    prefix = title[1].strip(" \t–—-:,")
    if not prefix:
        preceding = text[:title.start()].rstrip().splitlines()
        prefix = preceding[-1].strip() if preceding else ""
    prefix = re.sub(r"\s+public\s+works$", "", prefix, flags=re.I)
    parsed_jurisdiction = " ".join(re.findall(r"[a-z0-9]+", prefix.casefold()))
    effective = schedule_date(text[title.end():title.end() + 200])
    dates = set(re.findall(r"\beffective(?:\s+date)?\s*:?\s*(\d{2}/\d{2}/\d{4})", text, re.I))
    return parsed_jurisdiction == jurisdiction and effective == date and dates == {date}


def sheet_schedule_references(rows):
    """Pair a title only with an adjacent, explicit effective-date cell."""
    refs = set()
    title_end = re.compile(r"\bUniform Unit Cost Schedule(?:\s+for Bonding of Subdivision Improvements)?\s*[,;:]?\s*$", re.I)
    date_cell = re.compile(r"\s*effective(?:\s+date)?\s*:?\s*\d{2}/\d{2}/\d{4}\s*", re.I)
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            if not isinstance(cell, str):
                continue
            refs.update(schedule_references(cell))
            if len(cell) > 256 or not title_end.search(cell):
                continue
            neighbors = [row[j + 1] if j + 1 < len(row) else None,
                         rows[i + 1][j] if i + 1 < len(rows) and j < len(rows[i + 1]) else None]
            for neighbor in neighbors:
                if isinstance(neighbor, str) and len(neighbor) <= 100 and date_cell.fullmatch(neighbor):
                    refs.update(schedule_references(cell + " " + neighbor))
    return refs


def number(value):
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,10})?", text):
        raise ValueError("missing or invalid numeric cell")
    return text


def section_rows(rows, section, source):
    """Require a bounded table, explicit section footer and matching carried sum."""
    section_label = re.compile(rf"section\s+{re.escape(section)}\b(?!\.\d)", re.I)
    active = header = False
    found = {}
    result = None
    for n, row in enumerate(rows, 1):
        cells = [str(c).strip() if c is not None else "" for c in row]
        if not any(cells):
            continue
        label = " ".join(cells[:2]).strip()
        if not active:
            if section_label.match(label):
                if result is not None:
                    raise ValueError("multiple section tables")
                active = True
            continue
        if re.search(r"\bsubtotal\b", label, re.I):
            if not section_label.search(label):
                raise ValueError("unmatched section subtotal")
            if not found or len(cells) < 6 or Decimal(number(cells[5])) != sum(Decimal(r["amount"]) for r in found.values()):
                raise ValueError("source subtotal mismatch")
            result = list(found.values())
            active = False
            continue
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
        qty, price, amount = number(qty), number(price), number(amount)
        with localcontext() as ctx:
            ctx.prec = 64
            extension = Decimal(qty) * Decimal(price)
            rounded = {extension, extension.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
                       extension.quantize(Decimal("1"), rounding=ROUND_HALF_UP)}
            if Decimal(amount) not in rounded:
                raise ValueError("source line extension mismatch")
        found[item] = dict(id=item, description=description, quantity=qty,
                           unit=unit, price=price, amount=amount,
                           source=f"{source}!{n}")
    if active:
        raise ValueError("missing section subtotal")
    return result or []


def rates(text, section, source):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    for i, item in enumerate(lines):
        if not re.fullmatch(re.escape(section) + r"\.\d+", item):
            continue
        if i + 3 >= len(lines):
            raise ValueError("incomplete scoped rate row")
        description, unit, raw = lines[i+1:i+4]
        if (not description or len(description) > 2048 or len(raw) > 256
                or not re.fullmatch(r"[A-Za-z]{1,8}", unit)):
            raise ValueError("invalid scoped rate row")
        if re.match(r"^actual\b", raw, re.I):
            price = raw
        elif re.fullmatch(r"\$(?:\d+|\d{1,3}(?:,\d{3})+)\.\d{2}", raw):
            price = number(raw[1:].replace(",", ""))
        else:
            raise ValueError("invalid scoped rate price")
        yield dict(id=item, description=description, unit=unit, price=price, source=source)


def worker_setup():
    """Limit native parsers and keep their diagnostics out of the result."""
    import resource
    for kind, limit in ((resource.RLIMIT_AS, 512 * 1024 * 1024),
                        (resource.RLIMIT_CPU, 15), (resource.RLIMIT_FSIZE, 65536),
                        (resource.RLIMIT_CORE, 0)):
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(kind, (limit, limit))
    output = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
    data = sys.stdin.buffer.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("oversized source")
    return output, data


def worker_write(output, value):
    encoded = json.dumps(value, separators=(",", ":"), default=str).encode()
    if len(encoded) > MAX_PACKET:
        raise ValueError("oversized source packet")
    with os.fdopen(output, "wb") as f:
        f.write(encoded)


def pdf_worker(section, source, identity):
    output, data = worker_setup()
    import pymupdf
    rows, total_chars, identified = [], 0, False
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if not 1 <= len(doc) <= 200:
            raise ValueError("unsupported PDF page count")
        for n, page in enumerate(doc, 1):
            text = page.get_text()
            total_chars += len(text)
            if len(text) > 1_000_000 or total_chars > 4_000_000:
                raise ValueError("oversized PDF text")
            if n <= 5:
                title = re.search(r"(?im)^([^\n]{0,100}?)\buniform\s+unit\s+cost\s+schedule\b", text)
                if title and schedule_date(text[title.end():title.end() + 200]):
                    if not matches_schedule(text, identity):
                        raise ValueError("PDF does not match the estimate's schedule reference")
                    identified = True
            for row in rates(text, section, f"{source} p{n}"):
                if len(rows) >= 500:
                    raise ValueError("too many rate rows")
                rows.append(row)
    if not identified:
        raise ValueError("PDF schedule identity missing from front matter")
    worker_write(output, rows)


def workbook_worker(section, filename):
    output, data = worker_setup()
    import openpyxl
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries = z.infolist()
        if len(entries) > 512 or sum(x.file_size for x in entries) > 32000000:
            raise ValueError("oversized workbook")
    book = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True, keep_links=False)
    result = dict(inventory=[], references=[], identities=[])
    book_refs, cells_seen, reference_bytes = set(), 0, 2
    try:
        if len(book.worksheets) > 64:
            raise ValueError("too many worksheets")
        for sheet in book:
            if not sheet.max_row or sheet.max_row > 2000 or not sheet.max_column or sheet.max_column > 80:
                raise ValueError("unsupported sheet dimensions")
            cells_seen += sheet.max_row * sheet.max_column
            if cells_seen > 250000:
                raise ValueError("too many workbook cells")
            source = f"{filename}/{sheet.title}"
            rows = list(sheet.values)
            book_refs.update(sheet_schedule_references(rows))
            items = section_rows(rows, section, source)
            if items:
                if result["inventory"]:
                    raise ValueError("multiple source tables")
                result["inventory"] = items
            if re.search(r"\b(schedule|summary)\b", sheet.title, re.I):
                for i, row in enumerate(rows, 1):
                    if any(isinstance(x, (int, float)) for x in row) or str(row[0]).lower() in ("reach", "item"):
                        entry = [f"{source}!{i}", *row]
                        # Shared strings can be repeated in every cell. Bound the
                        # expanded row before JSON encoding, then count its bytes.
                        if sum(len(str(x)) for x in entry) + reference_bytes > MAX_PACKET:
                            raise ValueError("oversized workbook references")
                        reference_bytes += len(json.dumps(entry, separators=(",", ":"), default=str)) + 1
                        if reference_bytes > MAX_PACKET:
                            raise ValueError("oversized workbook references")
                        result["references"].append(entry)
    finally:
        book.close()
    if result["inventory"]:
        result["identities"] = sorted(book_refs)
    worker_write(output, result)


def run_worker(mode, args, data):
    # Only bounded JSON from the limited parser process is read by the parent.
    script = globals().get("__file__")
    if script and not script.startswith("<"):
        command = [sys.executable, "-I", str(Path(script).resolve())]
    else:
        # The task harness executes this module with `python -I -c <source>`.
        try:
            source_code = sys.orig_argv[sys.orig_argv.index("-c") + 1]
        except (AttributeError, ValueError, IndexError) as exc:
            raise ValueError("cannot start isolated PDF parser") from exc
        command = [sys.executable, "-I", "-c", source_code]
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.run(
                [*command, mode, *args], input=data, stdout=out,
                stderr=subprocess.DEVNULL, timeout=20, check=False,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired as exc:
            raise ValueError("source document exceeded processing time") from exc
        if proc.returncode:
            raise ValueError("invalid, mismatched, or oversized source document")
        out.seek(0)
        encoded = out.read(MAX_PACKET + 1)
    if len(encoded) > MAX_PACKET:
        raise ValueError("oversized source packet")
    return json.loads(encoded)


def pdf_rates(data, section, source, identity):
    return run_worker("--pdf-worker", [section, source, json.dumps(identity)], data)


def plan_evidence(pages, filename):
    """Capture measurements, not arbitrary plan text. Retain PDF page provenance."""
    evidence = dict(structures=[], specs=[], offsets=[], slopes=[])
    header = 'Structure Type Station Rim Elev. (ft) Invert In (ft) Invert Out (ft)'
    number = r'(?:\d{1,3}(?:,\d{3})+|\d{1,6})(?:\.\d{1,6})?'
    structure = re.compile(
        rf'\b([A-Za-z]+-\d+) (.{{1,96}}?) \d+\+\d+(?:\.\d+)? '
        rf'({number}) (?:{number}|—) ({number})(?= |$)')
    pipe = r'(\d{1,3})(?:″|"|-inch) (RCP|HDPE|PVC) '
    for n, page in enumerate(pages, 1):
        text = ' '.join(page.split())
        source = f'{filename} p{n}'
        if header in text:
            for key, label, rim, out in structure.findall(text.split(header, 1)[1]):
                if not re.search(r'\bmanhole\b', label, re.I):
                    continue
                depth = Decimal(rim.replace(',', '')) - Decimal(out.replace(',', ''))
                evidence['structures'].append(dict(id=key, rim=rim, invert_out=out,
                                                   depth_ft=str(depth), source=source))
        specs = evidence['specs']
        for diameter in re.findall(r'All manholes are (\d+(?:\.\d+)?)-foot inside diameter', text, re.I):
            specs.append(dict(kind='manhole', diameter_in=str(Decimal(diameter)*12), source=source))
        for style in re.findall(r'(?i:curb inlets are type) ([A-Z]\d*)\b', text):
            specs.append(dict(kind='curb inlet', type=style, source=source))
        for match in re.finditer(r'(?:ramp surface to be|Detail — Access Ramp.{0,140}?Surface:) '
                                 r'\d+(?:-inch|″|") (aggregate|asphalt)\b', text, re.I):
            specs.append(dict(kind='access ramp', material=match[1].lower(), source=source))
        for part in text.split('•'):
            match = re.match(pipe, part.strip(), re.I)
            if not match:
                continue
            info = dict(diameter_in=match[1], material=match[2].upper(), source=source)
            ends = re.search(rf'invert at [^;]{{1,70}}? ({number})[′\x27]?, invert at '
                             rf'[^;]{{1,70}}? ({number})[′\x27]', part, re.I)
            if ends:
                evidence['offsets'].append(dict(info, start=ends[1], end=ends[2]))
            grade = re.search(rf'invert at [^;]{{1,70}}? ({number})[′\x27]?, sloped at '
                              r'(\d+(?:\.\d+)?)%', part, re.I)
            if grade:
                evidence['slopes'].append(dict(info, start=grade[1], percent=grade[2]))
    return evidence


# A unit identifies a dimension. The named work or capacity identifies what
# was measured. Keep these independent when joining quantities to rates.
_PURPOSES = {
    'storage': r'\b(?:storage|stored\s+water|stored\s+between|reservoir\s+capacity|detention\s+(?:capacity|allocation)|retention\s+capacity|(?:detention|retention)\s+basin\s+volume|basin\s+is\s+sized\s+to\s+store)\b',
    'excavation': r'\b(?:excavat(?:ion|e|ed|ing)|earthwork\s+cut|unclassified\s+cut)\b',
    'fill': r'\b(?:embankment|earth\s+fill|structural\s+fill|compacted\s+fill)\b',
    'pipe': r'\b(?:pipes?|RCP|HDPE|PVC)\b',
    'manhole': r'\bmanholes?\b',
    'curb inlet': r'\bcurb\s+inlets?\b',
    'access ramp': r'\b(?:access|curb|pedestrian)\s+ramps?\b',
}


def quantity_purpose(text):
    """Return a purpose only when the text identifies one unambiguous subject."""
    found = [name for name, pattern in _PURPOSES.items() if re.search(pattern, text, re.I)]
    return found[0] if len(found) == 1 else None


def quantity_bases(plan, filename):
    """Expose only independently observed measurements with stable source IDs."""
    bases = []
    def add(purpose, quantity, unit, source, **extra):
        bases.append(dict(id=f'Q{len(bases)+1}', purpose=purpose, quantity=str(quantity),
                          unit=unit, source=source, **extra))
    for candidate in plan.get('candidates', []):
        if candidate['kind'] in ('pipe', 'scheduled reaches'):
            details = {k: candidate[k] for k in ('diameter_in', 'material') if k in candidate}
            add('pipe', candidate['length_ft'], 'LF', candidate['source'], **details)
        elif candidate['kind'] == 'manhole':
            add('manhole', candidate['count'], 'EA', ' / '.join(
                sorted({s['source'] for s in plan['structures']})),
                measurements=candidate['measurements'], allowance=candidate['allowance'])
    return bases


def text_quantity_bases(pages, filename):
    """Extract explicitly labeled volumes from plan notes within one clause."""
    unit = r'(?:acre[- ]feet|acre[- ]foot|acre[- ]ft|ac[- ]ft|cubic\s+yards?|cu\.?\s*yd|CY|cubic\s+feet|cu\.?\s*ft|CF|m³|cubic\s+met(?:er|re)s?|m3)'
    number = r'\d+(?:,\d{3})*(?:\.\d+)?'
    result = []
    size = 2
    for page, text in enumerate(pages, 1):
        for clause in re.split(r';|(?<=[.!?])\s+', ' '.join(text.split())):
            purpose = quantity_purpose(clause)
            if purpose is None:
                continue
            matches = list(re.finditer(rf'(?<![\w.])({number})\s*[- ]?\s*({unit})(?!\w)', clause, re.I))
            if len(matches) == 1:
                m = matches[0]
                entry = dict(purpose=purpose, quantity=m[1].replace(',', ''),
                             unit=m[2], source=f'{filename} p{page}')
                size += len(json.dumps(entry, separators=(',', ':')).encode()) + 1
                if size > MAX_PACKET or len(result) >= 100:
                    raise ValueError('too many volume bases')
                result.append(entry)
    return result


def plan_worker(filename):
    output, data = worker_setup()
    import pymupdf
    with pymupdf.open(stream=data, filetype='pdf') as doc:
        if not 1 <= len(doc) <= 200:
            raise ValueError("unsupported plan length")
        pages, total = [], 0
        for page in doc:
            text = page.get_text()
            total += len(text)
            if len(text) > 1_000_000 or total > 4_000_000:
                raise ValueError("oversized plan text")
            pages.append(text)
        evidence = plan_evidence(pages, filename)
    evidence['volume_bases'] = text_quantity_bases(pages, filename)
    worker_write(output, evidence)


def plan_checks(plan, rates, references):
    """Join only unambiguous candidates. The agent must check scope and exceptions."""
    checks = []
    structures = plan['structures']
    diameters = {Decimal(s['diameter_in']) for s in plan['specs'] if s['kind']=='manhole'}
    if (structures and len(diameters)==1 and len({s['id'] for s in structures}) == len(structures)
            and all(Decimal(s['depth_ft']) > 0 for s in structures)):
        matches = []
        for rate in rates:
            m = re.search(r'manhole, (\d+)-inch dia\., depth ≤ (\d+) ft', rate['description'], re.I)
            if m and Decimal(m[1]) in diameters and rate['unit']=='EA':
                matches.append((rate['id'], m[2]))
        if len(matches)==1:
            rate, limit = matches[0]
            depths = [s['depth_ft'] for s in structures]
            extra = sum(max(Decimal(d)-Decimal(limit), Decimal(0)) for d in depths)
            checks.append(dict(kind='manhole', candidate_rate=rate, count=len(depths),
                               measurements=depths, allowance=limit, excess_ft=str(extra)))
    for span in plan['offsets']:
        def key(row):
            return (row['diameter_in'], row['material'], row['start'])
        slopes = [s for s in plan['slopes'] if key(s)==key(span)]
        if len(slopes)!=1 or sum(key(s)==key(span) for s in plan['offsets'])!=1:
            continue
        drop = Decimal(span['start'].replace(',', '')) - Decimal(span['end'].replace(',', ''))
        pct = Decimal(slopes[0]['percent'])
        if drop > 0 and pct > 0:
            checks.append(dict(kind='pipe', **span, slope_source=slopes[0]['source'],
                               drop_ft=str(drop), slope_pct=str(pct), length_ft=str(drop*100/pct)))
    groups, seen, invalid, reach_ids = {}, set(), set(), set()
    sheet = None
    for row in references:
        name = row[0].rsplit('!', 1)[0]
        if row[1:6] == ['Reach','From Node','To Node','Length (LF)','Diameter (in)']:
            if name in seen:
                invalid.add(name)
            seen.add(name)
            sheet = name
        elif name == sheet:
            valid = (len(row) >= 6 and all(isinstance(x, str) and x.strip() for x in row[1:4])
                     and row[2] != row[3] and all(type(x) in (int, float) and
                     Decimal(str(x)).is_finite() and x > 0 for x in row[4:6]))
            if not valid or (sheet, row[1]) in reach_ids:
                invalid.add(sheet)
                continue
            reach_ids.add((sheet, row[1]))
            key = (sheet, row[5])
            groups[key] = groups.get(key, Decimal(0)) + Decimal(str(row[4]))
    for (name, diameter), length in groups.items():
        if name in invalid:
            continue
        checks.append(dict(kind='scheduled reaches', source=name, diameter_in=str(diameter),
                           length_ft=str(length)))
    return checks


def extract(root, instruction):
    sections = set(re.findall(r"\bsection\s+(\d+)\b(?!\.\d)", instruction, re.I))
    if len(sections) != 1:
        raise ValueError("one numbered section required")
    section = sections.pop()
    books, pdfs, plans = [], [], []
    for parent, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for filename in files:
            p = Path(parent) / filename
            if p.suffix.lower() == ".xlsx" and re.search(
                    r"(?<!\w)" + re.escape(p.stem) + r"(?!\w)", instruction, re.I):
                books.append(p)
            if p.suffix.lower() == ".pdf" and re.search(
                    r"(cost|price|rate)[ _-]*(schedule|list|sheet)", p.stem, re.I):
                pdfs.append(p)
            elif p.suffix.lower() == ".pdf" and re.search(
                    r"(?<!\w)" + re.escape(p.stem) + r"(?!\w)", instruction, re.I):
                plans.append(p)
    if not 1 <= len(books) <= 8 or len(pdfs) != 1:
        raise ValueError("ambiguous or missing sources")
    if re.search(r"\.pdf\b", instruction, re.I) and not re.search(
            r"(?<![\w.-])" + re.escape(pdfs[0].name) + r"(?![\w.-])", instruction, re.I):
        raise ValueError("PDF does not match the named schedule")
    result = dict(section=section, inventory=[], references=[], rates=[])
    identities = set()
    for p in sorted(books):
        packet = run_worker("--workbook-worker", [section, p.name], read_source(root, p))
        if packet["inventory"]:
            if result["inventory"]:
                raise ValueError("multiple source tables")
            result["inventory"] = packet["inventory"]
            identities.update(tuple(identity) for identity in packet["identities"])
        result["references"].extend(packet["references"])
        if len(json.dumps(result["references"], separators=(",", ":"))) > MAX_PACKET:
            raise ValueError("oversized workbook references")
    if not result["inventory"]:
        raise ValueError("no complete source table")
    if len(identities) != 1:
        raise ValueError("missing or ambiguous schedule reference in estimate")
    result["rates"] = pdf_rates(read_source(root, pdfs[0]), section, pdfs[0].name,
                                next(iter(identities)))
    ids = [r["id"] for r in result["rates"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("ambiguous or missing published prices")
    if len(plans) > 1:
        raise ValueError("ambiguous plan PDFs")
    if plans:
        plan = run_worker("--plan-worker", [plans[0].name], read_source(root, plans[0]))
        plan['candidates'] = plan_checks(plan, result['rates'], result['references'])
        bases = quantity_bases(plan, plans[0].name)
        for entry in plan.pop('volume_bases', []):
            bases.append(dict(id=f'Q{len(bases)+1}', **entry))
        result['quantity_bases'] = bases
        result['plan'] = plan
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--pdf-worker":
        pdf_worker(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--plan-worker":
        plan_worker(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--workbook-worker":
        workbook_worker(sys.argv[2], sys.argv[3])
    else:
        data = extract(Path.cwd(), json.loads(sys.stdin.read()))
        output = json.dumps(data, separators=(",", ":"), default=str)
        if len(output) > MAX_PACKET:
            raise ValueError("oversized source packet")
        print(output)
