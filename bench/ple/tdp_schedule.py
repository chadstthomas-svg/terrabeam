"""Calculate a reviewed schedule from explicit, untrusted inventory and draft rows.

Values are unsigned plain decimal strings. No units, prices, or source facts
are inferred. The co-located ple_tdp executable encodes the calculated rows.
The source gate supplies selected rate descriptions and source specifications
in the stacked production integration (PR #38).
"""
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from source_tables import quantity_purpose
import json
from pathlib import Path
import re
import subprocess


MAX_ROWS = 2000
MAX_MEASUREMENTS = 2000
_NUMBER = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_ACTIONS = {"keep", "flag", "replace", "add", "exclude"}
_BOND_KEYS = {"bond_base", "bond_factor", "bond_increment", "bond"}
_RESERVED_IDS = {"__subtotal__", "__bond__"}

_KINDS = {
    "manhole": r"\bmanholes?\b",
    "access ramp": r"\b(?:access|curb|pedestrian)\s+ramps?\b",
    "curb inlet": r"\bcurb\s+inlets?\b",
    "pipe": (r'\b(?:pipes?|RCP)\b|'
             r'\b\d+(?:\.\d+)?\s*[-–]?\s*(?:inches\b|inch\b|in\b|["″])\s*[-–]?\s*(?:HDPE|PVC)\b|'
             r'\b(?:HDPE|PVC)\s+\d+(?:\.\d+)?\s*[-–]?\s*(?:inches\b|inch\b|in\b|["″])'),
}
_MATERIALS = {
    "aggregate": r"\baggregate\b",
    "asphalt": r"\basphalt\b|\bAC\s+(?:pavement|paving|surface|surfacing|over\s+aggregate)\b",
    "RCP": r"\b(?:RCP|reinforced\s+concrete\s+pipe)\b",
    "HDPE": r"\b(?:HDPE|high[ -]density\s+polyethylene)\b",
    "PVC": r"\b(?:PVC|polyvinyl\s+chloride)\b",
}
_UNIT_GROUPS = {
    "each": {"ea", "each", "each.", "unit", "units", "count", "no", "no."},
    "length": {"ft", "lf", "vf", "vertical ft", "vertical foot", "vertical feet", "lin ft", "linear ft", "m", "lm", "linear m", "lin m"},
    "area": {"sf", "sq ft", "ft2", "ft²", "sy", "sq yd", "yd2", "yd²", "m2", "m²", "sq m"},
    "volume": {"cy", "cu yd", "yd3", "yd³", "m3", "m³", "cu m", "cf", "cu ft"},
    "weight": {"ton", "tons", "tonne", "tonnes", "lb", "lbs", "kg", "t"},
}


def _matches(patterns, description):
    return {name for name, pattern in patterns.items() if re.search(pattern, description, re.I)}


def _specifications(specs):
    """Index source facts. Conflicting facts for a kind remain ambiguous."""
    if specs is None:
        return {}
    if not isinstance(specs, list) or len(specs) > MAX_ROWS:
        raise ValueError("specs must be a bounded list")
    by_kind = {}
    for spec in specs:
        if (not isinstance(spec, dict) or not {"kind", "source"} <= set(spec)
                or set(spec) - {"kind", "source", "material", "diameter_in", "type"}):
            raise ValueError("invalid specification fields")
        _text(spec["source"])
        kind = spec["kind"]
        if not isinstance(kind, str) or kind not in _KINDS:
            raise ValueError("invalid specification kind")
        material = spec.get("material", "")
        if not isinstance(material, str) or material.lower() not in {"", "aggregate", "asphalt", "rcp", "hdpe", "pvc"}:
            raise ValueError("invalid specification material")
        diameter = spec.get("diameter_in", "")
        if diameter != "":
            diameter = _number(diameter)
        else:
            diameter = None
        typ = spec.get("type", "")
        if not isinstance(typ, str) or (typ and not re.fullmatch(r"[A-Za-z0-9]+", typ)):
            raise ValueError("invalid specification type")
        by_kind.setdefault(kind, set()).add((material.lower(), diameter, typ.lower()))
    return by_kind


def _compatible_rate(description, unit, specs):
    """Check only facts that identify one kind and one source specification."""
    kinds = _matches(_KINDS, description)
    if len(kinds) != 1:
        return
    kind = next(iter(kinds))
    candidates = specs.get(kind, set())
    if not candidates or (kind != "pipe" and len(candidates) != 1):
        return
    rate_materials = {m.lower() for m in _matches(_MATERIALS, description)}
    # A surface over a base describes the surface material for rate selection.
    thickness = r'\d+(?:\.\d+)?\s*[-–]?\s*(?:inches\b|inch\b|in\b|["″])'
    if re.search(rf"\b(?:asphalt|AC)\s+(?:(?:pavement|surface|surfacing)\s+)?"
                 rf"(?:{thickness}\s+)?over\s+(?:{thickness}\s+)?aggregate\b", description, re.I):
        rate_materials = {"asphalt"}
    diameters = set()
    for match in re.finditer(r'\b(\d+(?:\.\d+)?)\s*(?:[-–]\s*)?(?:inches\b|inch\b|in\b|["″])', description, re.I):
        diameters.add(Decimal(match.group(1)))
    types = {m.lower() for m in re.findall(r"\btype\s+([A-Za-z0-9]+)\b", description, re.I)}
    # A diameter-only reach adds no material evidence when a more specific
    # source fact already describes that same diameter.
    if kind == "pipe":
        candidates = {c for c in candidates if not any(
            c != other and all(a is None or a == "" or a == b for a, b in zip(c, other))
            for other in candidates)}
        # A generic diameter-only reach must not erase a material specified
        # for that diameter. Require material evidence only when it is unique.
        if len(diameters) == 1 and not rate_materials:
            diameter = next(iter(diameters))
            materials = {material for material, size, _ in candidates
                         if size == diameter and material}
            if len(materials) == 1:
                raise ValueError("pipe rate lacks required material specification")

    def conflicts(candidate):
        material, diameter, typ = candidate
        return {field for field, conflict in (
            ("material", material and len(rate_materials) == 1 and material not in rate_materials),
            ("diameter", diameter is not None and len(diameters) == 1 and diameter not in diameters),
            ("type", typ and len(types) == 1 and typ not in types),
        ) if conflict}

    mismatches = [conflicts(candidate) for candidate in candidates]
    if all(mismatches):
        fields = ", ".join(sorted(set().union(*mismatches)))
        raise ValueError(f"rate {fields} conflicts with source specification")
    normalized = " ".join(unit.lower().split())
    groups = {name for name, units in _UNIT_GROUPS.items() if normalized in units}
    expected = {"manhole": {"each"}, "curb inlet": {"each"},
                "pipe": {"length"}, "access ramp": {"each", "area"}}[kind]
    if kind == "manhole" and re.search(r"\bdepth\b", description, re.I) and re.search(
            r"\b(?:additional|excess|beyond|extra)\b", description, re.I):
        expected = {"length"}
    if groups and not groups & expected:
        raise ValueError("rate unit conflicts with source specification")


# Ratios are exact in SI units. A matching dimension alone does not establish
# that two quantities describe the same work.
_CONVERSIONS = {
    'EA': ('count', Fraction(1)), 'EACH': ('count', Fraction(1)),
    'UNIT': ('count', Fraction(1)), 'COUNT': ('count', Fraction(1)),
    'LF': ('length', Fraction(381, 1250)), 'VF': ('length', Fraction(381, 1250)),
    'FT': ('length', Fraction(381, 1250)), 'M': ('length', Fraction(1)),
    'CY': ('volume', Fraction(1143, 1250)**3),
    'CU YD': ('volume', Fraction(1143, 1250)**3),
    'CUBIC YARD': ('volume', Fraction(1143, 1250)**3),
    'CUBIC YARDS': ('volume', Fraction(1143, 1250)**3),
    'CF': ('volume', Fraction(381, 1250)**3),
    'CU FT': ('volume', Fraction(381, 1250)**3),
    'M3': ('volume', Fraction(1)), 'M³': ('volume', Fraction(1)),
    'CU M': ('volume', Fraction(1)),
    'ACRE FOOT': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
    'ACRE FEET': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
    'ACRE-FOOT': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
    'ACRE-FEET': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
    'AC-FT': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
    'AC FT': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
    'ACRE-FT': ('volume', Fraction(43560) * Fraction(381, 1250)**3),
}


def _converted(quantity, source_unit, target_unit):
    def key(unit):
        return ' '.join(unit.upper().split())
    a, b = key(source_unit), key(target_unit)
    if a == b:
        return Fraction(quantity)
    if a not in _CONVERSIONS or b not in _CONVERSIONS:
        return None
    dimension, factor = _CONVERSIONS[a]
    other_dimension, other_factor = _CONVERSIONS[b]
    return Fraction(quantity) * factor / other_factor if dimension == other_dimension else None


def _quantity_basis(row, original, quantity, bases, allow_round_up=False):
    """Require independent evidence for new or changed quantities."""
    purpose = quantity_purpose(row.get('rate_description', ''))
    old_purpose = quantity_purpose(original['description']) if original else None
    if old_purpose and purpose and old_purpose != purpose:
        raise ValueError('rate purpose conflicts with booked quantity')
    basis_id = row.get('quantity_basis', '')
    if basis_id:
        matches = [b for b in bases if b.get('id') == basis_id]
        if len(matches) != 1:
            raise ValueError('unknown quantity basis')
        basis = matches[0]
        if not purpose or basis.get('purpose') != purpose:
            raise ValueError('quantity basis purpose conflicts with rate')
        if purpose == 'pipe':
            desc = row.get('rate_description', '')
            sizes = {Decimal(m) for m in re.findall(
                r'\b(\d+(?:\.\d+)?)\s*(?:[-–]\s*)?(?:inches\b|inch\b|in\b|["″])', desc, re.I)}
            materials = {m.lower() for m in _matches(_MATERIALS, desc)}
            if basis.get('diameter_in') and (len(sizes) != 1 or Decimal(basis['diameter_in']) not in sizes):
                raise ValueError('pipe diameter differs from quantity basis')
            if basis.get('material') and (len(materials) != 1 or basis['material'].lower() not in materials):
                raise ValueError('pipe material differs from quantity basis')
        if row.get('measurements'):
            if not row.get('allowance') or not basis.get('allowance'):
                raise ValueError('measurements require a source allowance')
            if (row['measurements'] != basis.get('measurements')
                    or _number(row['allowance']) != _number(basis.get('allowance'))):
                raise ValueError('measurements or allowance differ from quantity basis')
        else:
            converted = _converted(_number(basis['quantity']), basis['unit'], row['unit'])
            rounded = (allow_round_up and purpose == 'pipe' and converted is not None
                       and Fraction(quantity) == -(-converted.numerator // converted.denominator))
            if converted != Fraction(quantity) and not rounded:
                raise ValueError('quantity differs from independent basis')
        return
    if original and not row.get('measurements') and original['quantity']:
        if _converted(_number(original['quantity']), original['unit'], row['unit']) == Fraction(quantity):
            return
    raise ValueError('changed or new quantity requires an independent quantity_basis')



def _number(value, *, result=False):
    """Parse bounded decimal strings without accepting floats or exponents."""
    limit, scale = (500, 120) if result else (100, 30)
    if not isinstance(value, str) or len(value) > limit or not _NUMBER.fullmatch(value):
        raise ValueError("must be an unsigned plain decimal string")
    if "." in value and len(value.rsplit(".", 1)[1]) > scale:
        raise ValueError(f"must have at most {scale} fractional digits")
    return Decimal(value)


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be a nonempty string")
    return value


def _decimal_text(value):
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _encoder_path():
    return Path(__file__).resolve().with_name("ple_tdp")


def _encode_frames(rows):
    """Encode all rows, splitting at the encoder's input and frame limits."""
    def encode(batch):
        data = json.dumps(batch, ensure_ascii=True, separators=(",", ":")).encode()
        if len(batch) > 200 or len(data) > 65536:
            middle = len(batch) // 2
            return encode(batch[:middle]) + encode(batch[middle:])
        proc = subprocess.run(
            [str(_encoder_path())], input=data, capture_output=True, timeout=5,
        )
        if proc.returncode:
            if len(batch) > 1 and b"frame exceeds" in proc.stderr:
                middle = len(batch) // 2
                return encode(batch[:middle]) + encode(batch[middle:])
            raise ValueError("ple_tdp could not encode the schedule")
        frame = json.loads(proc.stdout)
        if (not isinstance(frame, dict) or frame.get("status") != "complete"
                or frame.get("truncated") is not False
                or not isinstance(frame.get("rows"), list)
                or len(frame["rows"]) != len(batch)
                or any(not isinstance(actual, dict) or any(actual.get(key) != expected.get(key)
                           for key in ("row_id", "status", "amount", "unit"))
                       for actual, expected in zip(frame["rows"], batch))):
            raise ValueError("ple_tdp returned an incomplete or inconsistent frame")
        return [frame]

    return encode(rows) if rows else []


def calculate(inventory, payload, specs=None, quantity_bases=None, allow_round_up=False):
    """Return exact subtotal, optional bond, and TDP frames for a reviewed schedule.

    Each inventory item must be accounted for exactly once. Additions use new
    IDs. Replace/add rows use quantity times price, or the sum of each measured
    excess above allowance times price. Keep/flag use the inventory amount.
    A missing claim produces a preview subtotal with ok=false. Optional specs
    contain source facts by kind. For priced rows, rate_description identifies
    the selected published rate for compatibility checks.
    """
    out = {"ok": False, "errors": [], "subtotal": None, "tdp": []}
    errors = out["errors"]
    try:
        specifications = _specifications(specs)
    except ValueError as exc:
        errors.append(f"specs: {exc}")
        return out
    if not isinstance(inventory, list) or not 1 <= len(inventory) <= MAX_ROWS:
        errors.append(f"inventory must contain 1 to {MAX_ROWS} rows")
        return out
    if (not isinstance(payload, dict) or "rows" not in payload
            or set(payload) - ({"rows", "subtotal"} | _BOND_KEYS)):
        errors.append("payload must contain rows and optional subtotal and bond fields")
        return out
    rows = payload["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        errors.append(f"rows must contain 1 to {MAX_ROWS} items")
        return out

    originals = {}
    original_rows = {}
    inv_keys = {"id", "description", "quantity", "unit", "price", "amount", "source"}
    for index, row in enumerate(inventory):
        try:
            if not isinstance(row, dict) or set(row) != inv_keys:
                raise ValueError("must contain exactly the inventory fields")
            if not all(isinstance(row[k], str) for k in inv_keys):
                raise ValueError("all fields must be strings")
            ident = _text(row["id"])
            if len(ident) > 128 or ident in _RESERVED_IDS or ident in originals:
                raise ValueError("duplicate, reserved, or oversized id")
            for key in ("description", "source"):
                _text(row[key])
            for key in ("quantity", "price"):
                if row[key] != "":
                    _number(row[key])
            amount = _number(row["amount"])
            originals[ident] = amount
            original_rows[ident] = row
        except ValueError as exc:
            errors.append(f"inventory[{index}]: {exc}")

    seen = set()
    encoded = []
    subtotal = Decimal(0)
    allowed = {"id", "action", "reason", "source", "quantity", "unit", "price", "rate_description",
               "measurements", "allowance", "quantity_basis"}
    required = {"id", "action", "reason", "source"}
    # The precision covers bounded products, sums, and bond multiplication.
    with localcontext(Context(prec=1024, Emin=-2000, Emax=2000)):
        for index, row in enumerate(rows):
            try:
                if not isinstance(row, dict) or not required <= set(row) or set(row) - allowed:
                    raise ValueError("missing or unexpected row fields")
                ident = _text(row["id"])
                if len(ident) > 128 or ident in _RESERVED_IDS or ident in seen:
                    raise ValueError("duplicate, reserved, or oversized id")
                seen.add(ident)
                action = row["action"]
                if not isinstance(action, str) or action not in _ACTIONS:
                    raise ValueError("invalid action")
                _text(row["reason"])
                _text(row["source"])
                if action == "add":
                    if ident in originals:
                        raise ValueError("add id already exists in inventory")
                elif ident not in originals:
                    raise ValueError("id is not in inventory")
                for key in ("quantity", "unit", "price", "allowance"):
                    if key in row and not isinstance(row[key], str):
                        raise ValueError(f"{key} must be a string")
                for key in ("quantity", "price", "allowance"):
                    if row.get(key, "") != "":
                        _number(row[key])
                measurements = row.get("measurements", [])
                if not isinstance(measurements, list) or len(measurements) > MAX_MEASUREMENTS:
                    raise ValueError("measurements must be a bounded array of decimal strings")
                measurements = [_number(m) for m in measurements]
                if action in ("keep", "flag"):
                    amount = originals[ident]
                elif action == "exclude":
                    amount = Decimal(0)
                else:
                    _text(row.get("unit"))
                    if specifications:
                        description = _text(row.get("rate_description"))
                        _compatible_rate(description, row["unit"], specifications)
                    price = _number(row.get("price"))
                    if measurements:
                        if row.get("quantity", "") != "":
                            raise ValueError("use quantity or measurements, not both")
                        allowance = _number(row.get("allowance"))
                        quantity = sum((max(m - allowance, Decimal(0))
                                        for m in measurements), Decimal(0))
                    else:
                        if row.get("allowance", "") != "":
                            raise ValueError("allowance requires measurements")
                        quantity = _number(row.get("quantity"))
                    if quantity_bases is not None:
                        if not isinstance(quantity_bases, list):
                            raise ValueError("quantity bases must be a list")
                        _quantity_basis(row, original_rows.get(ident), quantity, quantity_bases, allow_round_up)
                    amount = quantity * price
                subtotal += amount
                encoded.append({"row_id": ident, "status": action,
                                "amount": _decimal_text(amount), "unit": "USD"})
            except (ValueError, KeyError) as exc:
                errors.append(f"rows[{index}]: {exc}")
        for ident in sorted(set(originals) - seen):
            errors.append(f"missing inventory id: {ident}")

        # Never present a subtotal from incomplete or invalid scope.
        scope_ok = not errors
        if scope_ok:
            out["subtotal"] = _decimal_text(subtotal)
            encoded.append({"row_id": "__subtotal__", "status": "total",
                            "amount": out["subtotal"], "unit": "USD"})

        if "subtotal" not in payload or payload["subtotal"] == "":
            errors.append("claimed subtotal is required")
        else:
            try:
                claim = _number(payload["subtotal"], result=True)
                if scope_ok and claim != subtotal:
                    errors.append("claimed subtotal does not match calculated subtotal")
            except ValueError as exc:
                errors.append(f"subtotal: {exc}")

        bond_fields = set(payload) & _BOND_KEYS
        if bond_fields:
            if bond_fields != _BOND_KEYS:
                errors.append("bond_base, bond_factor, bond_increment, and bond must be supplied together")
            else:
                try:
                    base = _number(payload["bond_base"], result=True)
                    factor = _number(payload["bond_factor"])
                    increment = _number(payload["bond_increment"])
                    claim = _number(payload["bond"], result=True)
                    if increment == 0:
                        raise ValueError("bond_increment must be greater than zero")
                    if scope_ok:
                        raw = (base + subtotal) * factor
                        whole, remainder = divmod(raw, increment)
                        bond = (whole + (1 if remainder else 0)) * increment
                        out["bond"] = _decimal_text(bond)
                        encoded.append({"row_id": "__bond__", "status": "bond",
                                        "amount": out["bond"], "unit": "USD"})
                        if claim != bond:
                            errors.append("claimed bond does not match calculated bond")
                except ValueError as exc:
                    errors.append(f"bond: {exc}")

    if scope_ok:
        try:
            out["tdp"] = _encode_frames(encoded)
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            errors.append(f"TDP encoding failed: {type(exc).__name__}")
    out["ok"] = not errors
    return out
