import pytest

pytest.importorskip("rapidocr")
pytest.importorskip("transformers")

from procureiq.extraction.document import ExtractedDocument, LineItem, Tag, build_document, disagreements
from procureiq.extraction.evaluate import score
from procureiq.extraction.model import page_words, word_labels
from procureiq.extraction.parse import parse_currency, parse_date, parse_document_no, parse_number
from procureiq.extraction.pipeline import fill_gaps, settle, unconfirmed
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
    ("2025-03-05", "2025-03-05"), ("16/10/19", "2019-10-16"), ("01-Apr-22", "2022-04-01"), ("11/21/2019", "2019-11-21"),
    ("31.02.2025", None), ("soon", None)])
def test_dates(text, value):
    assert parse_date(text) == value


@pytest.mark.parametrize("text, value", [
    ("QU0-02848", "QUO-02848"), ("P0-0O246", "PO-00246"), ("Sl/5398", "SI/5398"), ("2025-8344", "2025-8344"),
    ("8999", "8999"), ("INV-12A", "INV-12A"), ("BILL-9-R", "BILL-9-R"), ("Date", None),
    ("12-345-678-90", "12-345-678-90"), ("No.INV-0001", "INV-0001"), ("INV-0001", "INV-0001")])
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


@pytest.mark.parametrize("text, value, currency", [
    ("$1,979.50", 1979.5, "USD"), ("US$ 800.00", 800, "USD"), ("-$5.00", -5, "USD"), ("€1.234,50", 1234.5, "EUR"),
    ("£20", 20, "GBP"), ("1,500 AED", 1500, "AED"), ("Rs. 1,200/-", 1200, "PKR"), ("PKR 90", 90, "PKR"), ("1,200.00", 1200, None)])
def test_amounts_with_a_currency(text, value, currency):
    assert (parse_number(text), parse_currency(text)) == (value, currency)


def test_foreign_amounts_are_read_and_pointed_out():
    tags = [Tag("total", "$118.00", (0, 0, 50, 10))]
    document = build_document("invoice", tags)
    assert (document.total, document.currency) == (118, "USD")
    assert "amounts are in USD, but orders are in PKR" in document.problems()
    assert not build_document("invoice", [Tag("total", "Rs. 118", (0, 0, 50, 10))]).foreign


def test_a_phone_number_is_not_a_document_number():
    assert parse_document_no("123-123-123") is None
    assert parse_document_no("2025-1034") == "2025-1034"


def test_number_printed_alone_under_the_title_is_found():
    lines = (TextLine("INVOICE", 1, (484, 48, 561, 68)), TextLine("Comfort & Living", 1, (98, 60, 336, 96)),
             TextLine("#CL987TR", 1, (501, 70, 561, 87)))
    assert build_document("invoice", tag_with_rules(Page(615, 639, 0.0, lines), "invoice")).document_no == "CL987TR"


def test_values_printed_below_their_labels_are_found():
    lines = tuple(TextLine(t, 1, b) for t, b in (
        ("INVOICE", (25, 40, 126, 65)), ("ISSUE DATE", (217, 43, 255, 53)), ("12 May 2025", (218, 54, 262, 64)),
        ("DUE DATE", (281, 43, 315, 53)), ("30 May 2025", (277, 54, 314, 64)), ("INVOICE #", (334, 43, 368, 53)),
        ("0000001", (334, 54, 368, 64)), ("BILL FROM:", (26, 93, 65, 104)), ("Demo Traders", (25, 104, 101, 114)),
        ("BILL TO:", (337, 93, 367, 104)), ("A Customer", (308, 104, 368, 114))))
    document = build_document("invoice", tag_with_rules(Page(393, 508, 0.0, lines), "invoice"))
    assert (document.document_no, document.document_date, document.supplier_name) == ("0000001", "2025-05-12", "Demo Traders")


def test_gaps_are_filled_from_the_rules_and_reported():
    model = ExtractedDocument("invoice", total=5, lines=[LineItem(None, 1, 5, 5)])
    rules = ExtractedDocument("invoice", document_no="INV-7", total=6, lines=[LineItem("Office chair", 1, 5, 5)])
    assert fill_gaps(model, rules) == ["document_no was found by only one method", "line 1 item was found by only one method"]
    assert (model.document_no, model.lines[0].item, model.total) == ("INV-7", "Office chair", 5)


def test_a_column_labelled_twice_is_settled_by_the_arithmetic():
    tags = [Tag(label, text, (x, 0, x + 30, 10), 1.0) for label, text, x in (
        ("quantity", "4", 0), ("item", "Biscuits", 50), ("quantity", "2.0", 150), ("unit_price", "27.00", 200), ("unit_price", "USO", 240), ("amount", "54.00", 300))]
    line, = build_document("invoice", tags).lines
    assert (line.quantity, line.unit_price, line.amount) == (2, 27, 54)


def test_a_wrong_amount_stays_wrong():
    tags = [Tag(label, text, (x, 0, x + 30, 10), 1.0) for label, text, x in (
        ("item", "Biscuits", 50), ("quantity", "2", 150), ("unit_price", "27.00", 200), ("amount", "64.00", 300))]
    line, = build_document("invoice", tags).lines
    assert (line.quantity, line.unit_price, line.amount) == (2, 27, 64)


def indian_invoice(*totals, first_tax="CGST 9.0%"):
    """Text and place of an invoice with the old price under the price, a wrapped name and separate taxes."""
    table = [("#", 50, 100), ("Item", 100, 100), ("Rate / Item", 500, 100), ("Qty", 700, 100), ("Taxable Value", 800, 100), ("Tax Amount", 950, 100), ("Amount", 1100, 100),
             ("90.00", 540, 135), ("1", 50, 147), ("Face Wash", 100, 135), ("2BTL", 700, 147), ("180.00", 850, 147), ("32.40 (18%)", 950, 147), ("212.40", 1100, 147),
             ("100.00 (-10%)", 470, 159), ("Gel", 100, 159)]
    rows = totals or (("Taxable Amount", "180.00"), (first_tax, "16.20"), ("SGST 9.0%", "F16.20"), ("Total", "212.40"))
    for n, (label, number) in enumerate(rows):
        table += [(label, 800, 200 + 30 * n), (number, 1100, 200 + 30 * n)]
    return Page(1200, 1700, 0.0, tuple(TextLine(t, 1.0, (x, y, x + 10 * len(t), y + 22)) for t, x, y in table))


def test_separate_taxes_are_added_up_and_the_taxable_amount_is_not_a_tax():
    document = build_document("invoice", tag_with_rules(indian_invoice(), "invoice"))
    assert (document.subtotal, document.tax, document.total) == (180, 32.4, 212.4)


def test_half_of_a_tax_pair_is_not_reported_as_the_tax():
    page = indian_invoice(("Taxable Amount", "180.00"), ("CGST 9.0%", "16.20"), ("SGST 9.0%", "?"), ("Total", "212.40"))
    assert build_document("invoice", tag_with_rules(page, "invoice")).tax is None


def test_the_price_that_multiplies_is_used_and_wrapped_names_keep_their_order():
    line, = build_document("invoice", tag_with_rules(indian_invoice(), "invoice")).lines
    assert line == LineItem("Face Wash Gel", 2, 90, 212.4)


def test_the_model_gives_way_to_numbers_that_multiply():
    rules = tag_with_rules(indian_invoice(), "invoice")
    model = [Tag("item", "Face Wash Gel", (100, 135, 200, 157)), Tag("unit_price", "100.00", (470, 140, 530, 162)), Tag("amount", "212.40", (1100, 147, 1160, 169)),
             Tag("tax", "16.20", (1100, 230, 1160, 252))]
    document = build_document("invoice", model)
    reasons = settle(document, model, rules)
    assert (document.lines[0].quantity, document.lines[0].unit_price, document.tax) == (2, 90, 32.4)
    assert len(reasons) == 2  # a person is told about both
