"""The result of reading a document, built from labelled pieces of text."""
from dataclasses import dataclass, field

from .parse import parse_date, parse_document_no, parse_number

LINE_LABELS = ("item", "quantity", "unit_price", "amount")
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

    def problems(self) -> list[str]:
        """Reasons for a person to look. A supplier's own arithmetic error shows up here too, so never auto-correct."""
        needed = ["supplier_name", "document_no", "document_date", "subtotal", "tax", "total"]
        if self.document_type == "invoice":
            needed.append("po_ref")
        found = [f"{name} not found" for name in needed if getattr(self, name) is None]
        if self.document_type is None:
            found.append("document type not recognised")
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


def _join(tags):
    return " ".join(t.text for t in sorted(tags, key=lambda t: t.bbox[0])) or None


def build_document(document_type: str | None, tags: list[Tag]) -> ExtractedDocument:
    parsers = dict(document_no=parse_document_no, po_ref=parse_document_no, document_date=parse_date,
                   subtotal=parse_number, tax=parse_number, total=parse_number,
                   quantity=parse_number, unit_price=parse_number, amount=parse_number)

    def value(label, candidates):
        text = _join([t for t in candidates if t.label == label])
        return parsers[label](text) if text and label in parsers else text

    def header(label):
        # If a field was found in several places, use the topmost one that can be understood.
        for row in _rows([t for t in tags if t.label == label]):
            found = value(label, row)
            if found is not None:
                confidence[label] = min(t.confidence for t in row)
                return found
        return None

    confidence = {}
    document = ExtractedDocument(document_type, **{k: header(k) for k in LABELS if k not in LINE_LABELS})
    document.confidence = confidence
    for row in _rows([t for t in tags if t.label in LINE_LABELS]):
        document.lines.append(LineItem(**{k: value(k, row) for k in LINE_LABELS}))
    return document
