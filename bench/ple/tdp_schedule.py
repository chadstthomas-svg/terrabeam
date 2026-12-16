"""Calculate a reviewed schedule from explicit, untrusted inventory and draft rows.

Values are unsigned plain decimal strings. No units, prices, or source facts
are inferred. The co-located ple_tdp executable encodes the calculated rows.
"""
from decimal import Context, Decimal, localcontext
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


def calculate(inventory, payload):
    """Return exact subtotal, optional bond, and TDP frames for a reviewed schedule.

    Each inventory item must be accounted for exactly once. Additions use new
    IDs. Replace/add rows use quantity times price, or the sum of each measured
    excess above allowance times price. Keep/flag use the inventory amount.
    A missing claim produces a preview subtotal with ok=false.
    """
    out = {"ok": False, "errors": [], "subtotal": None, "tdp": []}
    errors = out["errors"]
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
        except ValueError as exc:
            errors.append(f"inventory[{index}]: {exc}")

    seen = set()
    encoded = []
    subtotal = Decimal(0)
    allowed = {"id", "action", "reason", "source", "quantity", "unit", "price",
               "measurements", "allowance"}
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
