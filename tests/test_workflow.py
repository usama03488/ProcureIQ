from datetime import date

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

pytest.importorskip("rapidocr")
torch = pytest.importorskip("torch")

from procureiq import workflow as w
from procureiq.checks import run_checks
from procureiq.extraction.document import ExtractedDocument, LineItem
from procureiq.importer import import_records
from procureiq.models import Activity, Employee, Invoice, InvoiceReview, PurchaseOrder, RequestState, Supplier, make_engine

DAY = date(2026, 3, 2)
ITEMS = [("Office chair", 4), ("Bookshelf", 2)]


def no_meaning(names):
    return torch.ones(len(names), 1)


@pytest.fixture
def shop(data_dir, tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    import_records(engine, data_dir / "records")
    yield engine
    engine.dispose()


@pytest.fixture
def people(shop):
    with Session(shop) as session:
        return {e.role: e.employee_id for e in session.scalars(select(Employee).order_by(Employee.employee_id.desc()))}


@pytest.fixture
def suppliers(shop):
    with Session(shop) as session:
        return [(s.supplier_id, s.name) for s in session.scalars(select(Supplier).where(Supplier.category == "Furniture"))]


def quoted(engine, people, suppliers, prices=(20_000, 21_000)):
    """A submitted request with a quotation at each chair price. Shelves are always 10,000."""
    pid = w.save_request(engine, people["Officer"], "Furniture", "New starters", ITEMS, today=DAY)
    w.submit_request(engine, pid, people["Officer"])
    return pid, [w.add_quotation(engine, pid, people["Officer"], supplier, DAY, 7, "Net 30",
                                 {"Office chair": price, "Bookshelf": 10_000})
                 for (supplier, _), price in zip(suppliers, prices)]


@pytest.fixture
def ordered(shop, people, suppliers):
    pid, quotes = quoted(shop, people, suppliers)
    w.choose_quotation(shop, pid, people["Officer"], quotes[0])
    return w.decide_order(shop, pid, people["CFO"], True, today=DAY)


def invoice(po_id, supplier, number="INV-1", chairs=4, price=20_000):
    lines = [LineItem("Office chair", chairs, price, chairs * price), LineItem("Bookshelf", 2, 10_000, 20_000)]
    subtotal = sum(x.amount for x in lines)
    tax = subtotal * 18 // 100
    return ExtractedDocument("invoice", supplier, number, "2026-03-10", po_id, lines, subtotal, tax, subtotal + tax)


def upload(engine, people, document, reasons=(), poor=False):
    return w.upload_invoice(engine, people["Officer"], "scan.jpg", b"image", document, list(reasons), poor)


def test_a_request_goes_from_draft_to_accepted_invoice(shop, people, suppliers, ordered):
    before = {f for f in run_checks(shop)}
    w.receive_goods(shop, ordered, people["Officer"], dict(ITEMS), today=DAY)
    document = invoice(ordered, suppliers[0][1])
    assert w.check_invoice(shop, document, no_meaning).clear
    invoice_id = w.decide_invoice(shop, upload(shop, people, document), people["CFO"], document, True, encoder=no_meaning)
    with Session(shop) as session:
        stored = session.get(Invoice, invoice_id)
        assert (stored.po_id, stored.total, len(stored.lines)) == (ordered, 118_000, 2)
        assert len(session.scalars(select(Activity).where(Activity.purchase_id == stored.purchase_id)).all()) == 8
    assert set(run_checks(shop)) == before  # a purchase made here breaks none of the 12 control checks


def test_only_the_requester_can_change_or_submit_a_draft(shop, people):
    pid = w.save_request(shop, people["Officer"], "Furniture", "Desks", ITEMS)
    with pytest.raises(w.WorkflowError, match="Only the person"):
        w.submit_request(shop, pid, people["CFO"])
    w.save_request(shop, people["Officer"], "Furniture", "Desks", [("Office chair", 9)], purchase_id=pid)
    w.submit_request(shop, pid, people["Officer"])
    with pytest.raises(w.WorkflowError, match="moved on"):
        w.save_request(shop, people["Officer"], "Furniture", "Desks", ITEMS, purchase_id=pid)


@pytest.mark.parametrize("items, purpose", [([], "x"), (ITEMS, " "), ([("Office chair", 0)], "x"), ([("Office chair", 1.5)], "x"),
                                            ([("Office chair", 1), ("Office chair", 2)], "x")])
def test_incomplete_requests_are_refused(shop, people, items, purpose):
    with pytest.raises(w.WorkflowError):
        w.save_request(shop, people["Officer"], "Furniture", purpose, items)


def test_a_dearer_quotation_needs_a_reason(shop, people, suppliers):
    pid, quotes = quoted(shop, people, suppliers)
    with pytest.raises(w.WorkflowError, match="not the lowest"):
        w.choose_quotation(shop, pid, people["Officer"], quotes[1])
    w.choose_quotation(shop, pid, people["Officer"], quotes[1], "Faster delivery")


def test_quotations_must_price_every_item_once_per_supplier(shop, people, suppliers):
    pid, _ = quoted(shop, people, suppliers, prices=(20_000,))
    with pytest.raises(w.WorkflowError, match="every item"):
        w.add_quotation(shop, pid, people["Officer"], suppliers[1][0], DAY, 7, "Net 30", {"Office chair": 5})
    with pytest.raises(w.WorkflowError, match="already"):
        w.add_quotation(shop, pid, people["Officer"], suppliers[0][0], DAY, 7, "Net 30", {"Office chair": 5, "Bookshelf": 5})


def test_approval_needs_the_limit_and_another_person(shop, people, suppliers):
    pid, quotes = quoted(shop, people, suppliers)  # PKR 118,000, above a supervisor's 100,000
    w.choose_quotation(shop, pid, people["Officer"], quotes[0])
    with pytest.raises(w.WorkflowError, match="approval limit"):
        w.decide_order(shop, pid, people["Supervisor"], True)
    with Session(shop) as session, session.begin():
        session.get(Employee, people["Officer"]).approval_limit = 10**9
    with pytest.raises(w.WorkflowError, match="someone else"):
        w.decide_order(shop, pid, people["Officer"], True)
    with Session(shop) as session:
        assert not session.scalars(select(PurchaseOrder).where(PurchaseOrder.purchase_id == pid)).all()


def test_rejecting_needs_a_reason_and_makes_no_order(shop, people, suppliers):
    pid, quotes = quoted(shop, people, suppliers)
    w.choose_quotation(shop, pid, people["Officer"], quotes[0])
    with pytest.raises(w.WorkflowError, match="reason"):
        w.decide_order(shop, pid, people["CFO"], False)
    assert w.decide_order(shop, pid, people["CFO"], False, "No budget") is None
    with Session(shop) as session:
        assert session.get(RequestState, pid).status == "rejected"


def test_orders_split_to_stay_under_a_limit_are_pointed_out(shop, people, suppliers):
    prices = (15_500,)  # PKR 96,760 each: under the 100,000 limit alone, over it together
    for approver in ("CFO", None):
        pid, quotes = quoted(shop, people, suppliers, prices)
        w.choose_quotation(shop, pid, people["Officer"], quotes[0])
        warnings = w.split_order_warnings(shop, pid)
        assert bool(warnings) is (approver is None)
        if approver:
            w.decide_order(shop, pid, people[approver], True, today=DAY)


def test_goods_cannot_exceed_the_order(shop, people, ordered):
    w.receive_goods(shop, ordered, people["Officer"], {"Office chair": 3})
    assert w.still_to_receive(shop, ordered) == {"Office chair": 1, "Bookshelf": 2}
    with pytest.raises(w.WorkflowError, match="More than"):
        w.receive_goods(shop, ordered, people["Officer"], {"Office chair": 2})


@pytest.mark.parametrize("change, rule", [(dict(price=25_000), "price_mismatch"), (dict(chairs=5), "quantity_mismatch")])
def test_a_failed_check_needs_a_reason_to_accept(shop, people, suppliers, ordered, change, rule):
    w.receive_goods(shop, ordered, people["Officer"], dict(ITEMS))
    document = invoice(ordered, suppliers[0][1], **change)
    assert [f.rule for f in w.check_invoice(shop, document, no_meaning).findings] == [rule]
    review = upload(shop, people, document)
    with pytest.raises(w.WorkflowError, match="check failed"):
        w.decide_invoice(shop, review, people["CFO"], document, True, encoder=no_meaning)
    assert w.decide_invoice(shop, review, people["CFO"], document, True, "Agreed by phone", encoder=no_meaning)


def test_a_second_copy_is_a_duplicate_of_the_accepted_invoice(shop, people, suppliers, ordered):
    w.receive_goods(shop, ordered, people["Officer"], dict(ITEMS))
    document = invoice(ordered, suppliers[0][1])
    first, second = upload(shop, people, document), upload(shop, people, document)
    w.decide_invoice(shop, first, people["CFO"], document, True, encoder=no_meaning)
    assert "duplicate_invoice" in [f.rule for f in w.check_invoice(shop, document, no_meaning).findings]
    with pytest.raises(w.WorkflowError, match="check failed"):
        w.decide_invoice(shop, second, people["CFO"], document, True, encoder=no_meaning)
    with pytest.raises(w.WorkflowError, match="already accepted"):
        w.decide_invoice(shop, first, people["CFO"], document, False, "x", encoder=no_meaning)


@pytest.mark.parametrize("reasons, poor", [(["document_no is not clearly readable"], False), ([], True)])
def test_doubtful_readings_must_be_compared_and_corrections_are_kept(shop, people, suppliers, ordered, reasons, poor):
    w.receive_goods(shop, ordered, people["Officer"], dict(ITEMS))
    read, right = invoice(ordered, suppliers[0][1], "INV-7"), invoice(ordered, suppliers[0][1], "INV-1")
    review = upload(shop, people, read, reasons, poor)
    with pytest.raises(w.WorkflowError, match="Compare"):
        w.decide_invoice(shop, review, people["CFO"], right, True, encoder=no_meaning)
    w.decide_invoice(shop, review, people["CFO"], right, True, compared=True, encoder=no_meaning)
    with Session(shop) as session:
        row = session.get(InvoiceReview, review)
        assert (row.reading["document_no"], row.final["document_no"]) == ("INV-7", "INV-1")
        assert w.document_from_dict(row.final) == right


def test_an_unlinked_or_fractional_invoice_cannot_be_accepted(shop, people, suppliers, ordered):
    for document in (invoice("PO-99999", suppliers[0][1]), invoice(ordered, suppliers[0][1], price=20_000.5)):
        with pytest.raises(w.WorkflowError, match="cannot be linked"):
            w.decide_invoice(shop, upload(shop, people, document), people["CFO"], document, True, "x", True, no_meaning)


def test_reset_also_clears_what_the_application_added(shop, people, data_dir):
    w.save_request(shop, people["Officer"], "Furniture", "Desks", ITEMS)
    import_records(shop, data_dir / "records", reset=True)
    with Session(shop) as session:
        assert not session.scalars(select(RequestState)).all()


def test_an_invoice_in_dollars_is_never_compared_with_rupee_prices(shop, people, suppliers, ordered):
    w.receive_goods(shop, ordered, people["Officer"], dict(ITEMS))
    document = invoice(ordered, suppliers[0][1])
    document.currency = "USD"
    result = w.check_invoice(shop, document, no_meaning)
    assert result.linked is None and not result.findings and "USD" in " ".join(result.review)
    with pytest.raises(w.WorkflowError, match="USD"):
        w.decide_invoice(shop, upload(shop, people, document), people["CFO"], document, True, "x", True, no_meaning)
