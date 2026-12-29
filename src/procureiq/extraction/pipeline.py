"""Read fields with the model and cross-check them with the rules."""
from ..vision.doctype import type_from_text
from .document import LABELS, LINE_LABELS, ExtractedDocument, build_document, disagreements, read_lines, tax_parts
from .rules import tag_with_rules

# Nothing else on the page confirms these, unlike amounts (arithmetic) and order numbers (supplier and items).
UNCONFIRMED_FIELDS = ("document_no", "document_date")
MIN_CONFIDENCE = 0.95


def extract_pages(pages, tagger=None) -> list[tuple[ExtractedDocument, list[str]]]:
    """Return (document, reasons for a person to look) for each page. Without a tagger, only the rules are used."""
    kinds = [type_from_text(p.lines) for p in pages]
    rule_tags = [tag_with_rules(p, k) for p, k in zip(pages, kinds)]
    by_rules = [build_document(k, tags) for k, tags in zip(kinds, rule_tags)]
    if tagger is None:
        return [(d, d.problems()) for d in by_rules]
    results = []
    for kind, r, tags, model_tags in zip(kinds, by_rules, rule_tags, tagger.tag(pages)):
        m = build_document(kind, model_tags)
        doubts = disagreements(m, r) + unconfirmed(m, r) + settle(m, model_tags, tags) + fill_gaps(m, r)
        results.append((m, m.problems() + doubts))
    return results


def settle(by_model: ExtractedDocument, model_tags, rule_tags) -> list[str]:
    """Where the two methods read different numbers, use those that add up or multiply correctly, and say so.

    Every number still comes from the page: a supplier's own mistake is never put right.
    """
    reasons, parts = [], tax_parts(rule_tags)
    if len(parts) > 1 and (by_model.tax is None or by_model.tax in parts):
        by_model.tax = round(sum(parts), 2)
        reasons.append(f"tax was added up from {len(parts)} separate taxes")
    mine, other = read_lines(model_tags), read_lines(rule_tags)
    if len(mine) == len(other):
        for n, (line, (_, sure), (better, confirmed)) in enumerate(zip(by_model.lines, mine, other), 1):
            pair = better.quantity, better.unit_price
            if confirmed and not sure and (line.quantity, line.unit_price) != pair and line.amount in (None, better.amount):
                line.quantity, line.unit_price = pair
                reasons.append(f"line {n}: quantity and price were chosen because they multiply correctly")
    return reasons


def fill_gaps(by_model: ExtractedDocument, by_rules: ExtractedDocument) -> list[str]:
    """Use what only the rules found, and say so, because nothing confirms it."""
    pairs = [("", by_model, by_rules, [n for n in LABELS if n not in LINE_LABELS])]
    if len(by_model.lines) == len(by_rules.lines):
        pairs += [(f"line {n} ", a, b, LINE_LABELS) for n, (a, b) in enumerate(zip(by_model.lines, by_rules.lines), 1)]
    reasons = []
    for where, mine, other, names in pairs:
        for name in names:
            if getattr(mine, name) is None and getattr(other, name) is not None:
                setattr(mine, name, getattr(other, name))
                reasons.append(f"{where}{name} was found by only one method")
    return reasons


def unconfirmed(by_model: ExtractedDocument, by_rules: ExtractedDocument) -> list[str]:
    """The number and date need a clear reading that both methods found. A wrong number could hide a duplicate."""
    reasons = []
    for name in UNCONFIRMED_FIELDS:
        if getattr(by_model, name) is None:
            continue  # reported by fill_gaps, or as not found
        if by_model.confidence.get(name, 1.0) < MIN_CONFIDENCE:
            reasons.append(f"{name} is not clearly readable")
        elif getattr(by_rules, name) is None:
            reasons.append(f"{name} was found by only one method")
    return reasons
