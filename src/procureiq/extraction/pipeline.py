"""Read fields with the model and cross-check them with the rules."""
from ..vision.doctype import type_from_text
from .document import ExtractedDocument, build_document, disagreements
from .rules import tag_with_rules

# Nothing else on the page confirms these, unlike amounts (arithmetic) and order numbers (supplier and items).
UNCONFIRMED_FIELDS = ("document_no", "document_date")
MIN_CONFIDENCE = 0.95


def extract_pages(pages, tagger=None) -> list[tuple[ExtractedDocument, list[str]]]:
    """Return (document, reasons for a person to look) for each page. Without a tagger, only the rules are used."""
    kinds = [type_from_text(p.lines) for p in pages]
    by_rules = [build_document(k, tag_with_rules(p, k)) for p, k in zip(pages, kinds)]
    if tagger is None:
        return [(d, d.problems()) for d in by_rules]
    by_model = [build_document(k, tags) for k, tags in zip(kinds, tagger.tag(pages))]
    return [(m, m.problems() + disagreements(m, r) + unconfirmed(m, r)) for m, r in zip(by_model, by_rules)]


def unconfirmed(by_model: ExtractedDocument, by_rules: ExtractedDocument) -> list[str]:
    """The number and date need a clear reading that both methods found. A wrong number could hide a duplicate."""
    reasons = []
    for name in UNCONFIRMED_FIELDS:
        if getattr(by_model, name) is None:
            continue  # already reported as not found
        if by_model.confidence.get(name, 1.0) < MIN_CONFIDENCE:
            reasons.append(f"{name} is not clearly readable")
        elif getattr(by_rules, name) is None:
            reasons.append(f"{name} was found by only one method")
    return reasons
