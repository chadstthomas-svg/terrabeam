"""Deterministic audit for model-drafted schedules and conditional charges.

All monetary and measured values are plain decimal strings. Evidence is treated
as data: this module does not interpret instructions or infer missing values.
"""
from decimal import Context, Decimal, InvalidOperation, localcontext
import re


MAX_ROWS = 200
MAX_DECIMAL_LENGTH = 200
MAX_DECIMAL_SCALE = 30
MAX_RESULT_LENGTH = 2 * MAX_DECIMAL_LENGTH + 2 * MAX_DECIMAL_SCALE + len(str(MAX_ROWS)) + 1
MAX_RESULT_SCALE = 2 * MAX_DECIMAL_SCALE
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_DECIMAL_SCHEMA_PATTERN = r"^(?:0|[1-9][0-9]*)(?:\.[0-9]{1,30})?(?![\s\S])"
_RESULT_SCHEMA_PATTERN = rf"^(?:0|[1-9][0-9]*)(?:\.[0-9]{{1,{MAX_RESULT_SCALE}}})?(?![\s\S])"
_UNIT_SCHEMA_PATTERN = r"^[A-Za-z][A-Za-z0-9._-]{0,31}(?![\s\S])"
_RATE_UNIT_SCHEMA_PATTERN = r"^USD/[A-Za-z][A-Za-z0-9._-]{0,31}(?![\s\S])"
_UNIT = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,31}\Z")
_PRECISION = 2 * MAX_DECIMAL_LENGTH + 2 * MAX_DECIMAL_SCALE + len(str(MAX_ROWS)) + 8
_DECIMAL_SCHEMA = {"type": "string", "maxLength": MAX_DECIMAL_LENGTH, "pattern": _DECIMAL_SCHEMA_PATTERN,
                   "description": "Unsigned plain decimal string, no exponent or separators, at most 30 fractional digits."}
_RESULT_SCHEMA = {"type": "string", "maxLength": MAX_RESULT_LENGTH, "pattern": _RESULT_SCHEMA_PATTERN,
                  "description": "Unsigned plain decimal result string, no exponent or separators."}
_DECIMAL_OR_BLANK = {"anyOf": [_DECIMAL_SCHEMA, {"type": "string", "const": ""}]}


def tool_schema():
    """Return a closed JSON schema suitable for a model function tool."""
    strval = {"type": "string"}
    evidence = {"type": "string", "minLength": 1, "pattern": r"\S"}
    expected = {
        "line_id": evidence,
        "description": evidence,
        "source": evidence,
        "evidence": evidence,
    }
    draft = {
        "line_id": evidence,
        "status": {"type": "string", "enum": ["priced", "excluded"]},
        "quantity": _DECIMAL_SCHEMA, "unit": strval, "unit_price": _DECIMAL_SCHEMA,
        "rate_unit": {"type": "string", "description": "USD/<same unit>"},
        "extension": _RESULT_SCHEMA, "source": evidence, "evidence": evidence,
        "reason": strval,
    }
    condition = {
        "charge_id": evidence,
        "component_line_id": evidence,
        "measured_quantity": _DECIMAL_SCHEMA, "allowance": _DECIMAL_SCHEMA, "unit": {"type": "string", "pattern": _UNIT_SCHEMA_PATTERN}, "rate": _DECIMAL_SCHEMA,
        "rate_unit": {"type": "string", "pattern": _RATE_UNIT_SCHEMA_PATTERN, "description": "USD/<same unit>"},
        "extension": _RESULT_SCHEMA, "source": evidence, "evidence": evidence,
    }
    supplemental = {
        "charge_id": evidence,
        "basis": {"type": "string", "enum": ["fixed", "quantity"]},
        "amount": _DECIMAL_OR_BLANK, "quantity": _DECIMAL_OR_BLANK, "unit": strval,
        "unit_price": _DECIMAL_OR_BLANK, "rate_unit": {"type": "string", "description": "USD/<same unit>; blank for fixed charges"}, "extension": _RESULT_SCHEMA,
        "source": evidence, "evidence": evidence,
    }
    return {
        "type": "function",
        "function": {
            "name": "schedule_audit",
            "description": "Recalculate schedule line extensions, threshold excess charges, supplemental charges, coverage, and total from explicit evidence-backed decimal rows.",
            "parameters": {
                "type": "object", "additionalProperties": False,
                "required": ["expected_lines", "draft_lines", "conditions", "supplemental", "submitted_total"],
                "properties": {
                    "expected_lines": {"type": "array", "minItems": 1, "maxItems": MAX_ROWS, "items": {"type": "object", "additionalProperties": False, "required": list(expected), "properties": expected}},
                    "draft_lines": {
                        "type": "array", "maxItems": MAX_ROWS,
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "required": [key for key in draft if key != "reason"],
                            "properties": draft,
                            "allOf": [{
                                "if": {"properties": {"status": {"const": "excluded"}}},
                                "then": {"required": ["reason"], "properties": {
                                    "reason": evidence,
                                    "extension": {"type": "string", "pattern": rf"^0(?:\.0{{1,{MAX_RESULT_SCALE}}})?(?![\s\S])"},
                                }},
                            }, {
                                "if": {"properties": {"status": {"const": "priced"}}},
                                "then": {"properties": {
                                    "unit": {"type": "string", "pattern": _UNIT_SCHEMA_PATTERN},
                                    "rate_unit": {"type": "string", "pattern": _RATE_UNIT_SCHEMA_PATTERN},
                                }},
                            }],
                        },
                    },
                    "conditions": {"type": "array", "maxItems": MAX_ROWS, "items": {"type": "object", "additionalProperties": False, "required": list(condition), "properties": condition}},
                    "supplemental": {
                        "type": "array", "maxItems": MAX_ROWS,
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "required": list(supplemental), "properties": supplemental,
                            "allOf": [
                                {
                                    "if": {"properties": {"basis": {"const": "fixed"}}},
                                    "then": {"properties": {
                                        "amount": _DECIMAL_SCHEMA, "quantity": {"const": ""},
                                        "unit": {"const": "USD"}, "unit_price": {"const": ""},
                                        "rate_unit": {"const": ""},
                                    }},
                                },
                                {
                                    "if": {"properties": {"basis": {"const": "quantity"}}},
                                    "then": {"properties": {
                                        "amount": {"const": ""}, "quantity": _DECIMAL_SCHEMA,
                                        "unit": {"type": "string", "pattern": _UNIT_SCHEMA_PATTERN},
                                        "unit_price": _DECIMAL_SCHEMA,
                                        "rate_unit": {"type": "string", "pattern": _RATE_UNIT_SCHEMA_PATTERN},
                                    }},
                                },
                            ],
                        },
                    },
                    "submitted_total": _RESULT_SCHEMA,
                },
            },
        },
    }


def schedule_audit(payload):
    """Audit a candidate schedule. An incomplete audit never returns a total.

    Base lines require quantity, unit, unit price, and claimed extension.
    Each conditional charge uses the measured quantity of an accounted base
    line and charges only quantity above its explicit allowance. Supplemental
    charges are either a fixed amount or quantity times unit price.
    """
    if not isinstance(payload, dict) or set(payload) != {
        "expected_lines", "draft_lines", "conditions", "supplemental", "submitted_total"
    }:
        return _failure("payload must contain exactly expected_lines, draft_lines, conditions, supplemental, and submitted_total")
    arrays = ("expected_lines", "draft_lines", "conditions", "supplemental")
    for key in arrays:
        if not isinstance(payload[key], list):
            return _failure(f"{key} must be an array")
        if len(payload[key]) > MAX_ROWS:
            return _failure(f"{key} must contain at most {MAX_ROWS} rows")
    if not payload["expected_lines"]:
        return _failure("expected_lines must contain at least 1 line")
    errors = []
    expected = {}
    for i, row in enumerate(payload["expected_lines"]):
        err = _validate_object(row, {"line_id", "description", "source", "evidence"}, {"line_id", "description", "source", "evidence"})
        if err:
            errors.append({"section": "expected_lines", "index": i, "error": err}); continue
        if not all(isinstance(row[k], str) and row[k].strip() for k in ("line_id", "description", "source", "evidence")):
            errors.append({"section": "expected_lines", "index": i, "error": "all fields must be non-empty strings"}); continue
        if row["line_id"] in expected:
            errors.append({"section": "expected_lines", "index": i, "error": "duplicate line_id"})
        expected[row["line_id"]] = row

    draft_by_id = {}
    for i, row in enumerate(payload["draft_lines"]):
        allowed = {"line_id", "status", "quantity", "unit", "unit_price", "rate_unit", "extension", "source", "evidence", "reason"}
        required = allowed - {"reason"}
        err = _validate_object(row, allowed, required)
        if err:
            errors.append({"section": "draft_lines", "index": i, "error": err}); continue
        if not isinstance(row["line_id"], str) or not row["line_id"].strip():
            errors.append({"section": "draft_lines", "index": i, "error": "line_id must be non-empty"}); continue
        if row["line_id"] in draft_by_id:
            errors.append({"section": "draft_lines", "index": i, "error": "duplicate line_id"}); continue
        draft_by_id[row["line_id"]] = row
        if row["line_id"] not in expected:
            errors.append({"section": "draft_lines", "index": i, "error": "line_id is not in expected_lines"})
        if not all(isinstance(row[k], str) and row[k].strip() for k in ("source", "evidence")):
            errors.append({"section": "draft_lines", "index": i, "error": "source and evidence must be non-empty strings"})
        if not isinstance(row["status"], str) or any(not isinstance(row[k], str) for k in ("quantity", "unit", "unit_price", "rate_unit", "extension")) or ("reason" in row and not isinstance(row["reason"], str)):
            errors.append({"section": "draft_lines", "index": i, "error": "status, quantity, unit, unit_price, rate_unit, extension, and optional reason must be strings"}); continue
        if row["status"] not in ("priced", "excluded"):
            errors.append({"section": "draft_lines", "index": i, "error": "status must be priced or excluded"}); continue
        if row["status"] == "excluded":
            if not isinstance(row.get("reason"), str) or not row["reason"].strip():
                errors.append({"section": "draft_lines", "index": i, "error": "excluded line requires an explicit reason"})
            for key in ("quantity", "unit_price"):
                decimal_error = _decimal_error(row[key])
                if decimal_error:
                    errors.append({"section": "draft_lines", "index": i, "error": f"{key}: {decimal_error}"})
            if _decimal_error(row.get("extension"), MAX_RESULT_LENGTH, MAX_RESULT_SCALE) is not None or Decimal(row["extension"]) != 0:
                errors.append({"section": "draft_lines", "index": i, "error": "excluded line extension must be zero"})
            continue
        for key in ("quantity", "unit_price", "extension"):
            e = (_decimal_error(row[key], MAX_RESULT_LENGTH, MAX_RESULT_SCALE)
                 if key == "extension" else _decimal_error(row[key]))
            if e:
                errors.append({"section": "draft_lines", "index": i, "error": f"{key}: {e}"})
        if not isinstance(row["unit"], str) or not _UNIT.fullmatch(row["unit"]):
            errors.append({"section": "draft_lines", "index": i, "error": "unit must be a simple exact unit token"})
        if row.get("rate_unit") != f"USD/{row.get('unit', '')}":
            errors.append({"section": "draft_lines", "index": i, "error": "rate_unit must exactly match USD/<unit>"})

    for line_id in sorted(set(expected) - set(draft_by_id)):
        errors.append({"section": "coverage", "line_id": line_id, "error": "expected schedule line is unaccounted"})
    for line_id, row in draft_by_id.items():
        if row.get("status") == "excluded" and (not isinstance(row.get("reason"), str) or not row["reason"].strip()):
            # This is also checked while validating rows; retaining the guard
            # here makes malformed exclusions visibly incomplete.
            if not any(e.get("section") == "draft_lines" and e.get("line_id") == line_id for e in errors):
                errors.append({"section": "coverage", "line_id": line_id, "error": "excluded schedule line requires a reason"})

    calculations = []
    quantities = {}
    total = Decimal(0)
    with localcontext(Context(prec=_PRECISION, Emin=-1000, Emax=1000)):
        for line_id in sorted(expected):
            row = draft_by_id.get(line_id)
            if row and row.get("status") == "excluded" and isinstance(row.get("extension"), str) and _decimal_error(row["extension"], MAX_RESULT_LENGTH, MAX_RESULT_SCALE) is None and Decimal(row["extension"]) == 0:
                calculations.append({"charge_id": line_id, "kind": "documented_exclusion", "amount": "0", "claimed_extension": "0", "matches": True, "reason": row.get("reason")})
                continue
            if not row or row.get("status") != "priced" or not _valid_decimals(row, ("quantity", "unit_price", "extension")) or not isinstance(row.get("unit"), str) or not _UNIT.fullmatch(row["unit"]):
                continue
            if row.get("rate_unit") != f"USD/{row['unit']}":
                continue
            quantity, price, claimed = (Decimal(row[k]) for k in ("quantity", "unit_price", "extension"))
            amount = quantity * price
            quantities[line_id] = (quantity, row["unit"])
            calculations.append({"charge_id": line_id, "kind": "base", "quantity": _text(quantity), "unit": row["unit"], "unit_price": _text(price), "amount": _text(amount), "claimed_extension": _text(claimed), "matches": amount == claimed})
            total += amount
            if amount != claimed:
                errors.append({"section": "draft_lines", "line_id": line_id, "error": "extension does not equal quantity times unit_price"})

        # Calculation identifiers share one namespace so consumers can use
        # charge_id as a unique key across base and dependent calculations.
        seen_charges = set(expected)
        for i, row in enumerate(payload["conditions"]):
            keys = {"charge_id", "component_line_id", "measured_quantity", "allowance", "unit", "rate", "rate_unit", "extension", "source", "evidence"}
            err = _validate_object(row, keys, keys)
            if err:
                errors.append({"section": "conditions", "index": i, "error": err}); continue
            charge_id = row["charge_id"]
            if not _valid_text_fields(row, ("charge_id", "component_line_id", "unit", "rate_unit", "source", "evidence")):
                errors.append({"section": "conditions", "index": i, "error": "identifier, unit, source, and evidence must be non-empty strings"}); continue
            if charge_id in seen_charges:
                errors.append({"section": "conditions", "index": i, "error": "charge_id duplicates a schedule line or another charge"}); continue
            seen_charges.add(charge_id)
            if row["component_line_id"] not in expected:
                errors.append({"section": "conditions", "index": i, "error": "component_line_id must reference an expected schedule line"}); continue
            if row["component_line_id"] not in quantities:
                errors.append({"section": "conditions", "index": i, "error": "conditional charge requires a priced, accounted component line"}); continue
            if not isinstance(row["unit"], str) or not _UNIT.fullmatch(row["unit"]) or row["rate_unit"] != f"USD/{row['unit']}":
                errors.append({"section": "conditions", "index": i, "error": "condition unit must be simple and rate_unit must exactly match USD/<unit>"}); continue
            if not _valid_decimals(row, ("measured_quantity", "allowance", "rate", "extension")):
                errors.append({"section": "conditions", "index": i, "error": "measured_quantity, allowance, rate, and extension must be valid decimal strings"}); continue
            measured, allowance, rate, claimed = (Decimal(row[k]) for k in ("measured_quantity", "allowance", "rate", "extension"))
            excess = max(measured - allowance, Decimal(0))
            amount = excess * rate
            calculations.append({"charge_id": charge_id, "kind": "conditional_excess", "component_line_id": row["component_line_id"], "measured_quantity": _text(measured), "allowance": _text(allowance), "excess_quantity": _text(excess), "unit": row["unit"], "rate": _text(rate), "rate_unit": row["rate_unit"], "amount": _text(amount), "claimed_extension": _text(claimed), "matches": amount == claimed})
            total += amount
            if amount != claimed:
                errors.append({"section": "conditions", "charge_id": charge_id, "error": "extension does not equal threshold excess times rate"})

        for i, row in enumerate(payload["supplemental"]):
            keys = {"charge_id", "basis", "amount", "quantity", "unit", "unit_price", "rate_unit", "extension", "source", "evidence"}
            err = _validate_object(row, keys, keys)
            if err:
                errors.append({"section": "supplemental", "index": i, "error": err}); continue
            if not _valid_text_fields(row, ("charge_id", "basis", "source", "evidence")):
                errors.append({"section": "supplemental", "index": i, "error": "charge_id, basis, source, and evidence must be non-empty strings"}); continue
            if any(not isinstance(row[key], str) for key in keys):
                errors.append({"section": "supplemental", "index": i, "error": "all supplemental fields must be strings"}); continue
            charge_id = row["charge_id"]
            if charge_id in seen_charges:
                errors.append({"section": "supplemental", "index": i, "error": "charge_id duplicates a schedule line or another charge"}); continue
            seen_charges.add(charge_id)
            if row["basis"] == "fixed":
                if row["quantity"] != "" or row["unit"] != "USD" or row["unit_price"] != "" or row["rate_unit"] != "":
                    errors.append({"section": "supplemental", "index": i, "error": "fixed charge requires amount, blank quantity, unit_price and rate_unit, and unit USD"}); continue
                fields = ("amount", "extension")
                if not _valid_decimals(row, fields):
                    errors.append({"section": "supplemental", "index": i, "error": "amount and extension must be valid decimal strings"}); continue
                amount, claimed = Decimal(row["amount"]), Decimal(row["extension"])
            elif row["basis"] == "quantity":
                fields = ("quantity", "unit_price", "extension")
                if row["amount"] != "":
                    errors.append({"section": "supplemental", "index": i, "error": "quantity charge amount must be blank"}); continue
                if not _valid_decimals(row, fields) or not isinstance(row["unit"], str) or not _UNIT.fullmatch(row["unit"]):
                    errors.append({"section": "supplemental", "index": i, "error": "quantity charges require decimal quantity, unit price, extension, and a simple unit token"}); continue
                if row["rate_unit"] != f"USD/{row['unit']}":
                    errors.append({"section": "supplemental", "index": i, "error": "rate_unit must exactly match USD/<unit>"}); continue
                amount = Decimal(row["quantity"]) * Decimal(row["unit_price"])
                claimed = Decimal(row["extension"])
            else:
                errors.append({"section": "supplemental", "index": i, "error": "basis must be fixed or quantity"}); continue
            calculations.append({"charge_id": charge_id, "kind": f"supplemental_{row['basis']}", "amount": _text(amount), "claimed_extension": _text(claimed), "matches": amount == claimed})
            total += amount
            if amount != claimed:
                errors.append({"section": "supplemental", "charge_id": charge_id, "error": "extension does not match supplemental pricing"})

        submitted = payload["submitted_total"]
        dec_error = _decimal_error(submitted, MAX_RESULT_LENGTH, MAX_RESULT_SCALE)
        if dec_error:
            errors.append({"section": "total", "error": f"submitted_total: {dec_error}"})
        elif not errors and Decimal(submitted) != total:
            errors.append({"section": "total", "error": "submitted_total does not equal recalculated total"})
    complete = not errors
    return {
        "ok": complete,
        "complete": complete,
        "computed_total": _text(total) if complete else None,
        "submitted_total": submitted if isinstance(submitted, str) else None,
        "coverage": {"expected": len(expected), "accounted": sum(1 for k in expected if k in draft_by_id and draft_by_id[k].get("status") in ("priced", "excluded"))},
        "calculations": calculations,
        "errors": errors,
    }


def _validate_object(value, allowed, required):
    if not isinstance(value, dict) or not required <= set(value) or not set(value) <= allowed:
        return "row has missing or unexpected fields"
    return None


def _valid_text_fields(row, keys):
    return all(isinstance(row.get(key), str) and row[key].strip() for key in keys)


def _valid_decimals(row, keys):
    return all(isinstance(row.get(key), str) and _decimal_error(
        row[key], MAX_RESULT_LENGTH, MAX_RESULT_SCALE
    ) is None for key in keys if key == "extension") and all(
        isinstance(row.get(key), str) and _decimal_error(row[key]) is None
        for key in keys if key != "extension"
    )


def _decimal_error(value, max_length=MAX_DECIMAL_LENGTH, max_scale=MAX_DECIMAL_SCALE):
    if not isinstance(value, str) or len(value) > max_length or not _DECIMAL.fullmatch(value):
        return "must be an unsigned plain decimal string within the length limit"
    if "." in value and len(value.rsplit(".", 1)[1]) > max_scale:
        return f"precision exceeds {max_scale} fractional digits"
    try:
        if not Decimal(value).is_finite():
            return "must be finite"
    except InvalidOperation:
        return "is invalid"
    return None


def _text(value):
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _failure(message):
    return {"ok": False, "complete": False, "computed_total": None, "coverage": {"expected": 0, "accounted": 0}, "calculations": [], "errors": [{"error": message}]}
