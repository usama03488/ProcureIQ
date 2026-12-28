import pytest

pytest.importorskip("rapidocr")
pytest.importorskip("transformers")

from procureiq.extraction.document import ExtractedDocument, LineItem, Tag, build_document, disagreements
from procureiq.extraction.evaluate import score
from procureiq.extraction.model import page_words, word_labels
from procureiq.extraction.parse import parse_date, parse_document_no, parse_number
from procureiq.extraction.pipeline import unconfirmed
from procureiq.extraction.rules import tag_with_rules
from procureiq.vision.dataset import load_documents
from procureiq.vision.doctype import type_from_text
from procureiq.vision.ocr import OcrReader, Page, TextLine


@pytest.mark.parametrize("text, value", [
    ("212,910.00", 212910), ("92.163.00", 92163), ("1,234.50", 1234.5), ("1O", 10), ("PKR 5,000", 5000),
    ("1,234", 1234), ("Box file", None), ("", None)])
def test_numbers(text, value):
    assert parse_number(text) == value


@pytest.mark.parametrize("text, value", [
    ("07.02.2025", "2025-02-07"), ("7/2/2025", "2025-02-07"), ("0ctober11,2025", "2025-10-11"), ("November 09. 2025", "2025-11-09"), ("30 Oct 2025", "2025-10-30"),
    ("2025-03-05", "2025-03-05"), ("31.02.2025", None), ("soon", None)])
def test_dates(text, value):
    assert parse_date(text) == value


@pytest.mark.parametrize("text, value", [
    ("QU0-02848", "QUO-02848"), ("P0-0O246", "PO-00246"), ("Sl/5398", "SI/5398"), ("2025-8344", "2025-8344"),
    ("8999", "8999"), ("INV-12A", "INV-12A"), ("BILL-9-R", "BILL-9-R"), ("Date", None)])
def test_document_numbers(text, value):
    assert parse_document_no(text) == value


@pytest.fixture(scope="module")
def read_documents(data_dir):
    reader = OcrReader(threads=4)
    documents = list(load_documents(data_dir))
    chosen = [next(d for d in documents if d.document_type == t and d.scanned == s)
              for t in ("quotation", "purchase_order", "invoice") for s in (False, True)
              if any(d.document_type == t and d.scanned == s for d in documents)]
    return [(d, reader.read_page(d.image_path)) for d in chosen]


def test_rules_extract_whole_documents(read_documents):
    rows = []
    for document, page in read_documents:
        kind = type_from_text(page.lines)
        rows += score(document, build_document(kind, tag_with_rules(page, kind)))
    assert [r for r in rows if not r["correct"]] == []


def test_words_get_the_label_of_the_field_they_are_in(read_documents):
    for document, page in read_documents:
        words = page_words(page)
        labels = word_labels(words, document.fields)
        total = "".join(w.text for w, label in zip(words, labels) if label == "total")
        assert parse_number(total) == document.fields["total"].value
        assert {"supplier_name", "document_no", "item", "quantity"} <= set(labels)


def tag(label, text, x, y):
    return Tag(label, text, (x, y, x + 50, y + 20))


def test_line_items_are_grouped_by_row():
    tags = [tag("item", "Box", 0, 100), tag("item", "file", 60, 102), tag("quantity", "2", 200, 101),
            tag("unit_price", "10.00", 300, 99), tag("amount", "20.00", 400, 100), tag("item", "Stapler", 0, 136)]
    lines = build_document("invoice", tags).lines
    assert (lines[0].item, lines[0].quantity, lines[0].amount) == ("Box file", 2, 20)
    assert (lines[1].item, lines[1].quantity) == ("Stapler", None)


def test_problems_are_reported_but_never_corrected():
    tags = [tag("item", "Box", 0, 100), tag("quantity", "2", 200, 100), tag("unit_price", "10", 300, 100),
            tag("amount", "20", 400, 100), tag("subtotal", "20", 400, 150), tag("tax", "4", 400, 180), tag("total", "30", 400, 210)]
    document = build_document("invoice", tags)
    assert document.total == 30
    assert "subtotal plus tax is not the total" in document.problems()
    assert "po_ref not found" in document.problems()


def test_empty_page_is_reported_not_guessed():
    document = build_document(None, tag_with_rules(Page(900, 1200, 0.0, ()), None))
    assert document.supplier_name is None and document.lines == []
    assert "document type not recognised" in document.problems()


def test_label_and_value_read_as_one_line():
    page = Page(900, 1200, 0.0, (TextLine("Invoice No: INV-7", 1, (50, 200, 250, 220)),))
    assert build_document("invoice", tag_with_rules(page, "invoice")).document_no == "INV-7"


def test_disagreements_ignore_values_only_one_method_found():
    a = ExtractedDocument("invoice", total=100, tax=18, lines=[LineItem("Box", 2, 5, 10)])
    b = ExtractedDocument("invoice", total=190, tax=None, lines=[LineItem("Box", 3, 5, 10)])
    assert disagreements(a, b) == ["methods disagree on total: 100 or 190", "methods disagree on line 1 quantity: 2 or 3"]


def test_number_and_date_need_a_clear_reading_by_both_methods():
    clear = {"document_no": 0.99, "document_date": 0.99}
    model = ExtractedDocument("invoice", document_no="INV-7", document_date="2025-01-02", confidence=clear)
    rules = ExtractedDocument("invoice", document_no="INV-7", document_date="2025-01-02")
    assert unconfirmed(model, rules) == []
    model.confidence = clear | {"document_no": 0.6}
    assert unconfirmed(model, rules) == ["document_no is not clearly readable"]
    model.confidence, rules.document_date = clear, None
    assert unconfirmed(model, rules) == ["document_date was found by only one method"]
