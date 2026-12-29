"""The result of reading a document, built from labelled pieces of text."""
import re
from collections import Counter
from itertools import product
from dataclasses import dataclass, field

from .parse import HOME_CURRENCY, parse_currency, parse_date, parse_document_no, parse_number

LINE_LABELS = ("item", "quantity", "unit_price", "amount")
AMOUNT_LABELS = ("unit_price", "amount", "subtotal", "tax", "total")
PARSERS = dict(document_no=parse_document_no, po_ref=parse_document_no, document_date=parse_date)
LABELS = ("supplier_name", "document_no", "document_date", "po_ref", *LINE_LABELS, "subtotal", "tax", "total")


@dataclass(frozen=True)
class Tag:
    """A piece of text and the field it belongs to. Boxes are on the straightened page."""
    label: str
    text: str
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0  # how sure the OCR was of this text

    @property
    def y(self):
        return (self.bbox[1] + self.bbox[3]) / 2


@dataclass
class LineItem:
    item: str | None = None
    quantity: int | float | None = None
    unit_price: int | float | None = None
    amount: int | float | None = None


@dataclass
class ExtractedDocument:
    document_type: str | None
    supplier_name: str | None = None
    document_no: str | None = None
    document_date: str | None = None
    po_ref: str | None = None
    lines: list[LineItem] = field(default_factory=list)
    subtotal: int | float | None = None
    tax: int | float | None = None
    total: int | float | None = None
    confidence: dict[str, float] = field(default_factory=dict)  # how sure the OCR was of each header field
    currency: str | None = None  # printed with the amounts. None if only numbers are shown

    @property
    def foreign(self) -> bool:
        return self.currency not in (None, HOME_CURRENCY)

    def problems(self) -> list[str]:
        """Reasons for a person to look. A supplier's own arithmetic error shows up here too, so never auto-correct."""
        needed = ["supplier_name", "document_no", "document_date", "subtotal", "tax", "total"]
        if self.document_type == "invoice":
            needed.append("po_ref")
        found = [f"{name} not found" for name in needed if getattr(self, name) is None]
        if self.document_type is None:
            found.append("document type not recognised")
        if self.foreign:
            found.append(f"amounts are in {self.currency}, but orders are in {HOME_CURRENCY}")
        if not self.lines:
            found.append("no line items found")
        for n, line in enumerate(self.lines, 1):
            missing = [name for name in LINE_LABELS if getattr(line, name) is None]
            if missing:
                found.append(f"line {n}: {', '.join(missing)} not found")
            elif abs(line.quantity * line.unit_price - line.amount) > 1:
                found.append(f"line {n}: quantity x price is not the amount")
        amounts = [line.amount for line in self.lines]
        if amounts and None not in amounts and self.subtotal is not None and abs(sum(amounts) - self.subtotal) > 1:
            found.append("lines do not add up to the subtotal")
        if None not in (self.subtotal, self.tax, self.total) and abs(self.subtotal + self.tax - self.total) > 1:
            found.append("subtotal plus tax is not the total")
        return found


def disagreements(first: ExtractedDocument, second: ExtractedDocument) -> list[str]:
    """Values that two methods both found but read differently. A value only one of them found is not listed."""
    def differ(a, b):
        return a is not None and b is not None and a != b

    found = [f"{name}: {getattr(first, name)} or {getattr(second, name)}" for name in LABELS
             if name not in LINE_LABELS and differ(getattr(first, name), getattr(second, name))]
    if first.lines and second.lines and len(first.lines) != len(second.lines):
        found.append(f"line items: {len(first.lines)} or {len(second.lines)}")
    for n, (a, b) in enumerate(zip(first.lines, second.lines), 1):
        found += [f"line {n} {name}: {getattr(a, name)} or {getattr(b, name)}" for name in LINE_LABELS
                  if differ(getattr(a, name), getattr(b, name))]
    return [f"methods disagree on {x}" for x in found]


def _rows(tags):
    """Group tags at the same height, top to bottom."""
    rows = []
    for tag in sorted(tags, key=lambda t: t.y):
        if rows and tag.y - rows[-1][-1].y < 0.6 * (tag.bbox[3] - tag.bbox[1]):
            rows[-1].append(tag)
        else:
            rows.append([tag])
    return rows


def _apart(row):
    """Split a row where there is a wide gap, because the pieces are then separate texts."""
    parts = []
    for tag in sorted(row, key=lambda t: t.bbox[0]):
        if parts and tag.bbox[0] - parts[-1][-1].bbox[2] < 2 * (tag.bbox[3] - tag.bbox[1]):
            parts[-1].append(tag)
        else:
            parts.append([tag])
    return parts


def _stacked(above, below):
    """Is this the next line of the same name: just below, the same size, and lined up?"""
    a, b = above[0].bbox, below[0].bbox
    height, right_a, right_b = a[3] - a[1], above[-1].bbox[2], below[-1].bbox[2]
    in_line = min(abs(a[0] - b[0]), abs(right_a - right_b), abs(a[0] + right_a - b[0] - right_b) / 2) < 0.7 * height
    return in_line and 0 < b[1] - a[1] < 1.6 * height and abs(b[3] - b[1] - height) < 0.2 * height


def _printed_lines(tags):
    """Split the tags of one table cell into its printed lines, top to bottom, each read left to right."""
    lines = []
    for tag in sorted(tags, key=lambda t: t.y):
        if lines and tag.y - lines[-1][0].y < 0.5 * (tag.bbox[3] - tag.bbox[1]):
            lines[-1].append(tag)
        else:
            lines.append([tag])
    return [sorted(line, key=lambda t: t.bbox[0]) for line in lines]


def _join(tags):
    return " ".join(t.text for line in _printed_lines(tags) for t in line) or None


def _value(label, candidates):
    if label in AMOUNT_LABELS or label == "quantity":
        return next(iter(_numbers(label, candidates)), None)
    text = _join([t for t in candidates if t.label == label])
    return PARSERS[label](text) if text and label in PARSERS else text


def _number(label, text):
    number = parse_number(text)
    if number is None and label == "quantity" and (m := re.fullmatch(r"\s*(\d+(\.\d+)?)\s*[A-Za-z]{2,6}\.?\s*", text)):
        number = parse_number(m[1])  # with its unit, as in 2 BTL
    return number


def _numbers(label, candidates):
    """The numbers these words can stand for, topmost first. Words close together are first read as one number."""
    found = []
    for line in _printed_lines([t for t in candidates if t.label == label]):
        for part in _apart(line):
            joined = _number(label, _join(part))
            found += [] if joined is None else [joined]
            if joined is None or len(part) > 1:
                found += [n for t in part if (n := _number(label, t.text)) is not None]
    return found


def read_lines(tags) -> list[tuple[LineItem, bool]]:
    """The line items, and for each whether quantity x price gives the amount, or the value before tax.

    If a column holds several numbers, such as a price and the old price, those that multiply correctly are used.
    """
    results = []
    rows = _rows([t for t in tags if t.label in (*LINE_LABELS, "net")])
    whole = [row for row in rows if {t.label for t in row} - {"unit_price", "net"}]
    for row in rows:
        if row not in whole:  # an old price above or below the line it belongs to
            y, height = row[0].y, row[0].bbox[3] - row[0].bbox[1]
            near = min(whole, key=lambda other: min(abs(t.y - y) for t in other), default=None)
            if near and min(abs(t.y - y) for t in near) < 1.5 * height:
                near += row
            elif any(t.label == "unit_price" for t in row):
                whole.append(row)
    for row in sorted(whole, key=lambda row: min(t.y for t in row)):
        found = {k: _value(k, row) for k in LINE_LABELS}
        quantities, prices, amounts, nets = (_numbers(k, row) for k in ("quantity", "unit_price", "amount", "net"))
        fits = next((c for c in product(quantities, prices, amounts) if abs(c[0] * c[1] - c[2]) < 0.01), None)
        if fits is None and amounts:  # a printed price is rounded, so many of them can be a little out
            fits = next(((q, p, amounts[0]) for q, p, n in product(quantities, prices, nets) if abs(q * p - n) <= 0.005 * q + 0.01), None)
        if fits:
            found.update(zip(("quantity", "unit_price", "amount"), fits))
        results.append((LineItem(**found), fits is not None))
    return results


def tax_parts(tags) -> list[float]:
    """Taxes printed separately, such as CGST and SGST. The tax on the invoice is their sum."""
    return [n for t in tags if t.label == "tax_part" and (n := parse_number(t.text)) is not None]


def build_document(document_type: str | None, tags: list[Tag]) -> ExtractedDocument:
    def header(label):
        # If a field was found in several places, use the topmost one that can be understood.
        rows = [part for row in _rows([t for t in tags if t.label == label]) for part in _apart(row)]
        for n, row in enumerate(rows):
            found = _value(label, row)
            if found is not None:
                if label == "supplier_name":  # a name can be stacked, as in a logo
                    for below in rows[n + 1:]:
                        if not _stacked(row, below):
                            break
                        found, row = f"{found} {_value(label, below)}", below
                confidence[label] = min(t.confidence for t in row)
                return found
        return None

    confidence = {}
    document = ExtractedDocument(document_type, **{k: header(k) for k in LABELS if k not in LINE_LABELS})
    document.confidence = confidence
    currencies = Counter(filter(None, (parse_currency(t.text) for t in tags if t.label in AMOUNT_LABELS)))
    document.currency = currencies.most_common(1)[0][0] if currencies else None
    document.lines = [line for line, _ in read_lines(tags)]
    parts = tax_parts(tags)
    if document.tax is None and parts:
        document.tax = round(sum(parts), 2)
    return document
