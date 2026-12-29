"""Baseline: find fields by their printed labels and positions."""
import re

from .document import Tag
from .parse import parse_date, parse_document_no, parse_number

NUMBER_LABEL = r"(invoice|inv|bill|document|doc|quotation|quote|purchase order|po|ref(erence)?)\.?\s*(no|number|num|#)\.?"
HEADER_LABELS = [  # first match wins
    ("po_ref", r"(po|purchase order)\s*(ref(erence)?|no|number|#)\.?", parse_document_no),
    ("document_no", NUMBER_LABEL, parse_document_no),
    ("document_date", r"((invoice|quotation|quote|order|po|bill|issue|issued)\s*)?date(\s*of\s*issue)?", parse_date),
    ("supplier_name", r"supplier|vendor|seller|sold by|(bill(ed)?\s*)?from", None),
]
COLUMNS = [("item", r"((line\s*)?items?\s*)?(&\s*)?(description|details|name)|items?|particulars|products?|services?"), ("quantity", r"qty|quantity"),
           ("unit_price", r"(unit\s*)?(rate|price)(\s*/\s*(item|unit))?"), ("amount", r"(line\s*)?(amount|total)"),
           ("net", r"taxable\s*(value|amount)|net(\s*(value|amount))?")]
TOTALS = [("subtotal", r"sub\s*-?\s*total.*|(total\s*)?taxable\s*(amount|value)"), ("tax", r"(sales\s*tax|tax|gst|vat)(?!able).*"),
          ("total", r"((grand|net)\s*)?(total|amount)(\s*(payable|due|amount))?\s*(\(?(pkr|rs\.?)\)?)?")]
TAX_PART = r"(output\s*)?(c|s|i|ut)gst\s*[@(]?\s*([\d.]+\s*%?)?\s*\)?"  # in India, tax is printed in parts that add up
TITLE = r"(sales\s*|tax\s*)?invoice|quotation|purchase\s*order"


def _is(pattern, text):
    return re.fullmatch(pattern, text.strip().rstrip(":").strip(), re.IGNORECASE)


def _centre(line):
    return (line.bbox[1] + line.bbox[3]) / 2


def _right_of(label, lines):
    """Text on the same row, to the right, nearest first."""
    height = label.bbox[3] - label.bbox[1]
    same_row = [x for x in lines if x is not label and (x.bbox[0] + x.bbox[2]) / 2 > label.bbox[2]  # boxes can overlap a little
                and abs(_centre(x) - _centre(label)) < 0.6 * height]
    return sorted(same_row, key=lambda x: x.bbox[0])


def _under(label, lines):
    """The text printed directly below a label, lined up with its left edge, right edge or middle."""
    a, height = label.bbox, label.bbox[3] - label.bbox[1]
    near = [x for x in lines if 0.4 * height < _centre(x) - _centre(label) < 2.2 * height
            and min(abs(x.bbox[0] - a[0]), abs(x.bbox[2] - a[2]), abs(x.bbox[0] + x.bbox[2] - a[0] - a[2]) / 2) < height]
    return sorted(near, key=_centre)[:1]


def tag_with_rules(page, document_type: str | None) -> list[Tag]:
    lines = page.upright_lines()
    columns, header_y = _find_table(lines)
    above = [x for x in lines if _centre(x) < header_y - 5]
    below = [x for x in lines if _centre(x) > header_y + 5]
    tags = _header_fields(above, document_type)
    if document_type != "purchase_order" and not any(t.label == "supplier_name" for t in tags):
        # The issuer's name is the largest text above the header fields that is not the document title.
        bottom = min([(t.bbox[1] + t.bbox[3]) / 2 for t in tags], default=page.height / 4) - 5
        names = [x for x in above if _centre(x) < bottom and not _is(TITLE, x.text)]
        if names:
            name = max(names, key=lambda x: x.bbox[3] - x.bbox[1])
            tags.append(Tag("supplier_name", name.text, name.bbox))
    totals, totals_y = _totals(below)
    return tags + totals + _table(columns, [x for x in below if _centre(x) < totals_y - 5])


def _header_fields(lines, document_type):
    tags = []
    for line in lines:
        label, _, rest = line.text.partition(":")
        for name, pattern, parse in HEADER_LABELS:
            if not _is(pattern, label):
                continue
            if name == "po_ref" and document_type == "purchase_order":
                name = "document_no"
            candidates = [(rest, line.bbox)] if rest.strip() else [(x.text, x.bbox) for x in _right_of(line, lines)]
            candidates += [(x.text, x.bbox) for x in _under(line, lines)]
            candidates = [(t, b) for t, b in candidates if not t.rstrip().endswith(":")]  # that is another label
            found = next(((t, b) for t, b in candidates if parse is None or parse(t) is not None), None)
            if found:
                tags.append(Tag(name, *found))
            break
    if not any(t.label == "document_no" for t in tags):  # often printed alone under the title, as #1234
        alone = next((x for x in lines if re.fullmatch(r"#\s*[\w/-]*\d[\w/-]*", x.text.strip())), None)
        if alone:
            tags.append(Tag("document_no", alone.text, alone.bbox))
    return tags


def _find_table(lines):
    """Return ({column: heading}, height of the heading row)."""
    for line in lines:
        if _is(COLUMNS[0][1], line.text):
            headings, row = {"item": line}, _right_of(line, lines)
            for other in row:
                name = next((n for n, p in COLUMNS[1:] if n not in headings and _is(p, other.text)), None)
                if name:
                    headings[name] = other
            if len(headings) >= 3:
                left = [x for x in lines if x is not line and x.bbox[2] <= line.bbox[0] and abs(_centre(x) - _centre(line)) < 5]
                for other in [x for x in left + row if x not in headings.values()]:
                    headings[f"other {other.text} {other.bbox[0]:.0f}"] = other  # so its values do not go to a neighbour
                return headings, _centre(line)
    return {}, float("inf")


def _totals(lines):
    tags, parts, top = [], [], float("inf")
    for line in lines:
        name = next((n for n, p in TOTALS if _is(p, line.text)), None)
        numbers = [x for x in _right_of(line, lines) if parse_number(x.text) is not None] if name else []
        if not name and _is(TAX_PART, line.text):
            beside = [x for x in _right_of(line, lines) if parse_number(x.text) is not None]
            if len(beside) != 1:  # several numbers mean a table of taxes, not a line to add
                beside = [None]
            parts.append((re.match(TAX_PART, line.text.strip(), re.IGNORECASE)[2].lower(), beside[0]))
        if numbers:
            tags.append(Tag(name, numbers[-1].text, numbers[-1].bbox))
            top = min(top, _centre(line))
    kinds = [kind for kind, _ in parts]
    if None not in [x for _, x in parts] and kinds.count("c") == kinds.count("s") + kinds.count("ut"):
        tags += [Tag("tax_part", x.text, x.bbox) for _, x in parts]  # half of a pair would look like the whole tax
    return tags, top


def _table(columns, lines):
    def distance(line, heading):
        a, b = line.bbox, heading.bbox
        return min(abs(a[0] - b[0]), abs(a[2] - b[2]), abs(a[0] + a[2] - b[0] - b[2]) / 2)

    tags = [Tag(min(columns, key=lambda c: distance(line, columns[c])), line.text, line.bbox) for line in lines] if columns else []
    return [t for t in tags if not t.label.startswith("other")]
