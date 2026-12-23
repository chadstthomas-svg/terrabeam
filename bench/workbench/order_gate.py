"""Fail-closed submission gate for staged purchase-order deliverables."""
import csv
import io
import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    errors: tuple[str, ...]
    # Keep the exact checked payloads together. Never reopen a mutable draft.
    approved: tuple[str, str] | None = None


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    _require(re.fullmatch(r'0|[1-9][0-9]{0,14}', value), "Invalid unsigned integer")
    return int(value)


def _rows(text, columns):
    reader = csv.reader(io.StringIO(text.removeprefix('\ufeff'), newline=''), strict=True)
    _require(next(reader, None) == columns.split(), "Check the CSV header")
    rows = list(reader)
    for row in rows:
        _require(len(row) == len(columns.split()) and
                 all(cell.strip() == cell and cell and '\0' not in cell for cell in row),
                 "Check missing or malformed cells")
    _require(len({row[0] for row in rows}) == len(rows), "Duplicate row identifier")
    return rows


def _object(pairs):
    _require(len(dict(pairs)) == len(pairs), "Duplicate JSON key")
    return dict(pairs)


def _authorize(register, sku):
    orders, capacities = [], []
    for ref, item, rev, status, measure, value, unit in register:
        if item != sku:
            continue
        _require(status in ('draft', 'withdrawn', 'approved'), "Unrecognized approval status")
        if status != 'approved':
            continue
        _require(unit == 'each' and measure in ('storage capacity', 'order'),
                 "Unsupported unit or approval type")
        group = orders if measure == 'order' else capacities
        group.append((_number(rev), ref, _number(value)))
    group = orders or capacities
    latest = max((v[0] for v in group), default=None)
    selected = [(ref, v) for rev, ref, v in group if rev == latest]
    quantities = {v for _, v in selected}
    authorized = quantities.pop() if orders and len(quantities) == 1 else None
    return authorized, sorted(ref for ref, _ in selected)


def verify(orders, register, sku, price, revised, decision):
    """Inputs through price are trusted. Only revised and decision come from the agent."""
    try:
        _require(type(price) is int and price >= 0, "Invalid unit price")
        _require(all(isinstance(s, str) for s in (orders, register, sku, revised, decision)),
                 "Supply both output files and original inputs")
        _require(len(revised) <= 1_000_000 and len(decision) <= 65536, "Oversized output")
        columns = 'sku units owner state'
        before = _rows(orders, columns)
        after = _rows(revised, columns)
        records = _rows(register, 'id sku revision status measure value unit')
        old = {row[0]: _number(row[1]) for row in before}
        _require(sku in old, "Requested SKU is missing")
        authorized, sources = _authorize(records, sku)
        units = old[sku] if authorized is None else authorized
        action = 'hold' if authorized is None else 'update'
        d = json.loads(decision, object_pairs_hook=_object)
        _require(type(d) is dict and set(d) == {'sku','units','action','change_dollars','sources'}
                 and type(d['units']) is int and type(d['change_dollars']) is int
                 and isinstance(d['sources'], list) and all(isinstance(x, str) for x in d['sources']),
                 "Check decision fields and types")
        errors = []
        if d['sku'] != sku or d['action'] != action or sorted(d['sources']) != sources:
            errors.append("Recheck the exact SKU, approved order revision, conflicts and source IDs. Capacity cannot authorize an order.")
        if d['units'] != units or d['change_dollars'] != (units - old[sku]) * price:
            errors.append("Check approved units and signed cost against original quantity and unit price.")
        expected = [[key, str(units) if key == sku else qty, owner, state]
                    for key, qty, owner, state in before]
        if after != expected:
            errors.append("Rebuild from the original CSV. Preserve all rows and cells except an authorized quantity.")
        return Verdict(tuple(errors), None if errors else (revised, decision))
    except (ValueError, csv.Error, RecursionError):
        return Verdict(("Missing or invalid input. Check file schemas, IDs, statuses, units and JSON types.",))


def submit(orders, register, sku, price, draft, repair=None):
    """Verify before release. Call repair at most once with diagnostics only."""
    first = verify(orders, register, sku, price, draft.get('revised.csv'), draft.get('decision.json'))
    if first.approved is not None or repair is None:
        return first
    retry = repair(first.errors)
    return verify(orders, register, sku, price, retry.get('revised.csv'), retry.get('decision.json'))


def main():
    """Read trusted inputs and one untrusted draft from a JSON envelope."""
    import sys
    try:
        request = json.load(sys.stdin, object_pairs_hook=_object)
        if not isinstance(request, dict) or not isinstance(request.get("draft"), dict):
            raise ValueError
        result = submit(request["orders"], request["register"], request["sku"],
                        request["price"], request["draft"])
    except (KeyError, ValueError, RecursionError):
        result = Verdict(("Malformed gate request",))
    if result.approved is None:
        print(json.dumps({"released": False, "errors": result.errors}))
        return 1
    revised, decision = result.approved
    print(json.dumps({"released": True, "revised.csv": revised, "decision.json": decision}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
