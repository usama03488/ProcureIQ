import random
from pathlib import Path

import pytest

pytest.importorskip("rapidocr")
pytest.importorskip("transformers")

from procureiq.extraction.document import ExtractedDocument, LineItem, Tag, build_document
from procureiq.extraction.layouts import make_invoice
from procureiq.extraction.model import CLASSES, Word
from procureiq.extraction.real import RealInvoice, folds, label_words, score_real, share_right


def invoice(name="a.png", group="a", **fields):
    lines = [dict(item="Desk Lamp", quantity=2, unit_price=50, amount=100), dict(item="Chair", quantity=1, unit_price=80, amount=80)]
    return RealInvoice(Path(name), group, fields, lines)


def test_an_extra_line_does_not_spoil_the_others():
    document = ExtractedDocument("invoice", lines=[LineItem("Description", None, None, None), LineItem("Desk Lamp", 2, 50, 100), LineItem("Chair", 1, 80, 80)])
    rows = score_real(invoice(), document)
    assert share_right(rows) == 1
    assert [r["found"] for r in rows if r["field"] == "extra line"] == ["Description"]


def test_a_value_that_is_not_shown_must_stay_empty():
    rows = score_real(invoice(po_ref=[]), ExtractedDocument("invoice", po_ref="PO-1"))
    assert [r["correct"] for r in rows if r["field"] == "po_ref"] == [False]


def test_pictures_of_the_same_invoice_stay_together():
    invoices = [invoice(f"{n}.png", group=str(n // 2)) for n in range(20)]
    parts = folds(invoices, 5)
    assert sorted(i.path.name for part in parts for i in part) == sorted(i.path.name for i in invoices)
    assert not any({i.group for i in a} & {i.group for i in b} for a in parts for b in parts if a is not b)


def test_made_up_invoices_have_labels_that_read_back():
    totals = 0
    for seed in range(40):
        words, size, labels = make_invoice(random.Random(seed))
        assert len(words) == len(labels) and set(labels) <= set(CLASSES)
        document = build_document("invoice", [Tag(l, w.text, w.bbox, w.confidence) for w, l in zip(words, labels) if l != "other"])
        totals += document.total is not None
    assert totals > 30


def test_answers_are_found_on_the_page():
    texts = [("Acme", 0, 0), ("Traders", 50, 0), ("Invoice", 300, 0), ("INV-7", 360, 0), ("1", 0, 100), ("Desk", 20, 100), ("Lamp", 60, 100), ("2", 200, 100),
             ("$50.00", 250, 100), ("$100.00", 350, 100), ("Chair", 20, 130), ("1", 200, 130), ("$80.00", 250, 130), ("$80.00", 350, 130), ("Total", 200, 180), ("$180.00", 350, 180)]
    words = [Word(t, (x, y, x + 8 * len(t), y + 16), (0, 0, 0, 0)) for t, x, y in texts]
    labels = label_words(invoice(supplier_name=["Acme Traders"], document_no=["INV-7"], total=[180]), words)
    assert labels == ["supplier_name"] * 2 + ["other", "document_no", "other", "item", "item", "quantity", "unit_price", "amount",
                                              "item", "quantity", "unit_price", "amount", "other", "total"]
