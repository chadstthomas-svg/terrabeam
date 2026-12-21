"""Read-only order review for host-owned, complete revision snapshots."""
import json
import re
import subprocess


def number(value, maximum=999999999):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("invalid unsigned amount")
    return value


def components(units, price, discount, tax):
    gross = units * price
    rebate = (gross * discount + 5000) // 10000
    levy = ((gross - rebate) * tax + 5000) // 10000
    return gross, rebate, levy, gross - rebate + levy


def prepare(line):
    sku = line["sku"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", sku):
        raise ValueError("invalid SKU")
    old = number(line["current"])
    price = number(line["price_cents"])
    discount = number(line["discount_bp"], 10000)
    tax = number(line["tax_bp"], 10000)
    size = number(line["pack_size"], 10000)
    if not size:
        raise ValueError("empty pack")
    revisions = {}
    for row in line["revisions"]:
        rev = number(row["revision"])
        if not rev or rev in revisions:
            raise ValueError("ambiguous revision")
        status = row["status"]
        if status not in ("approved", "draft", "withdrawn", "superseded"):
            raise ValueError("unknown authorization")
        factor = {"each": 1, "pack": size}.get(row["unit"])
        if not factor:
            raise ValueError("unsupported unit")
        revisions[rev] = status, number(number(row["quantity"]) * factor)
    if not revisions:
        raise ValueError("no revision")
    rev = max(revisions)
    if number(line.get("current_revision", rev)) != rev:
        raise ValueError("revision watermark mismatch")
    status, requested = revisions[rev]
    approved = status == "approved"
    units = requested if approved else old
    diff = units - old
    before = components(old, price, discount, tax)
    after = components(units, price, discount, tax)
    expected = dict(units=units, difference=diff, magnitude=abs(diff)*price,
                    sign=(diff > 0)-(diff < 0), delta=diff*price)
    prompt = (f"Existing {old} units, requested {requested}, status {status}, "
              f"USD cents {price} per unit. Only approved changes apply. "
              "Return JSON with units, difference, magnitude, sign (-1,0,1), delta.")
    rows = []
    for key, a, b in zip(("units", "gross", "discount", "tax", "net"),
                         (old, *before), (units, *after)):
        rows.append(dict(row_id=f"{sku}/{rev}/{key}", status="update" if approved else "hold",
                         amount=str(b), booked_amount=str(a),
                         unit="each" if key == "units" else "USD_cent"))
    return sku, prompt, expected, rows, after[-1] - before[-1]


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def review(lines, ask, encoder):
    """The host supplies the snapshot, model callback and trusted ple_tdp executable."""
    if not 1 <= len(lines) <= 5:
        raise ValueError("expected one to five distinct SKUs")
    prepared = [prepare(line) for line in lines]
    if len({item[0] for item in prepared}) != len(lines):
        raise ValueError("duplicate SKU")
    results, rows = [], []
    total = 0
    for sku, prompt, expected, detail, net in prepared:
        raw = ask(prompt)
        try:
            draft = json.loads(raw, object_pairs_hook=unique_fields)
        except ValueError:
            draft = None
        exact = draft == expected and all(type(v) is int for v in draft.values())
        results.append(dict(sku=sku, raw=raw, exact=exact, checked=expected, net_delta_cents=net))
        rows.extend(detail)
        if detail[0]["status"] == "update":
            total += net
        elif net != 0:
            raise ValueError("nonzero held change")
    rows.append(dict(row_id="total/change", status="staged", unit="USD_cent",
                     amount=str(total), booked_amount="0"))
    output = subprocess.run([str(encoder)], input=json.dumps(rows), text=True,
                            check=True, capture_output=True, timeout=5)
    frame = json.loads(output.stdout)
    if (frame.get("status") != "complete" or frame.get("truncated") is not False
            or frame.get("error") is not None or frame.get("rows") != rows):
        raise ValueError("missing, incomplete or altered TDP receipt")
    return dict(staged_only=True, requires_review=any(not r["exact"] for r in results),
                lines=results, net_delta_cents=total, tdp=frame)
