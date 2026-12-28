"""Read fields with the model and cross-check them with the rules."""
from ..vision.doctype import type_from_text
from .document import ExtractedDocument, build_document, disagreements
from .rules import tag_with_rules


def extract_pages(pages, tagger=None) -> list[tuple[ExtractedDocument, list[str]]]:
    """Return (document, reasons for a person to look) for each page. Without a tagger, only the rules are used."""
    kinds = [type_from_text(p.lines) for p in pages]
    by_rules = [build_document(k, tag_with_rules(p, k)) for p, k in zip(pages, kinds)]
    if tagger is None:
        return [(d, d.problems()) for d in by_rules]
    by_model = [build_document(k, tags) for k, tags in zip(kinds, tagger.tag(pages))]
    return [(m, m.problems() + disagreements(m, r)) for m, r in zip(by_model, by_rules)]
