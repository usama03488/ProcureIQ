import copy

import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

pytest.importorskip("rapidocr")
torch = pytest.importorskip("torch")

from procureiq.extraction.document import ExtractedDocument, LineItem
from procureiq.models import Invoice, Supplier
from procureiq.verification import INVOICE_RULES, score_verification, verify_invoices


def no_meaning(names):
    return torch.ones(len(names), 1)


@pytest.fixture(scope="module")
def stored(engine):
    """Every invoice in the records, as if it had been read perfectly. Returns (extracted, purchase of each)."""
    with Session(engine) as session:
        names = {s.supplier_id: s.name for s in session.scalars(select(Supplier))}
        invoices = session.scalars(select(Invoice)).all()
        extracted = {i.invoice_id: (ExtractedDocument(
            "invoice", names[i.supplier_id], i.invoice_no, i.invoice_date.isoformat(), i.po_id,
            [LineItem(x.item, x.quantity, x.unit_price, x.amount) for x in i.lines], i.subtotal, i.tax, i.total), [])
            for i in invoices}
        return extracted, {i.invoice_id: i.purchase_id for i in invoices}


@pytest.fixture(scope="module")
def planted(data_dir):
    labels = pd.read_csv(data_dir / "records" / "labels.csv", keep_default_na=False)
    return dict(zip(labels.purchase_id, labels.exception_type))


@pytest.fixture
def good(stored, planted):
    """One correct invoice that is the only one for its order."""
    extracted, purchase_of = stored
    purchases = list(purchase_of.values())
    key = next(k for k, p in purchase_of.items() if planted[p] == "none" and purchases.count(p) == 1)
    return key, copy.deepcopy(extracted[key][0])


def check(engine, key, document, problems=()):
    return verify_invoices(engine, {key: (document, list(problems))}, no_meaning)[0]


def test_perfect_readings_give_the_planted_exceptions(engine, stored, planted):
    extracted, purchase_of = stored
    rows = score_verification(verify_invoices(engine, extracted, no_meaning), purchase_of, planted)
    visible = {rule.__name__ for rule in INVOICE_RULES}
    assert set(rows[rows.planted.isin(visible)].outcome) == {"caught"}
    assert set(rows[rows.planted == "none"].outcome) == {"cleared"}


def test_correct_invoice_is_clear(engine, good):
    assert check(engine, *good).clear


def test_misread_order_number_is_not_checked_against_the_wrong_order(engine, stored, good):
    key, document = good
    document.po_ref = next(d.po_ref for d, _ in stored[0].values() if d.supplier_name != document.supplier_name)
    result = check(engine, key, document)
    assert not result.clear and result.findings == [] and "supplier reads" in result.review[0]


def test_unknown_order_and_unknown_item_need_a_person(engine, good):
    key, document = good
    unknown_item = copy.deepcopy(document)
    unknown_item.lines[0].item = "zzzz"
    assert "not recognised" in check(engine, key, unknown_item).review[0]
    document.po_ref = "PO-99999"
    assert "does not exist" in check(engine, key, document).review[0]


def test_missing_value_is_never_clear(engine, good):
    key, document = good
    document.lines[0].quantity = None
    assert not check(engine, key, document, document.problems()).clear


def test_wrong_kind_of_document(engine, good):
    key, document = good
    document.document_type = "quotation"
    assert "not an invoice" in check(engine, key, document).review[0]
