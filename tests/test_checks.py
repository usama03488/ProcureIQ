from datetime import date
from types import SimpleNamespace as NS

from procureiq.checks import run_checks
from procureiq.checks.rules import duplicate_invoice, invoice_total_error, price_mismatch, quantity_mismatch
from procureiq.evaluate import evaluate


def line(quantity=10, unit_price=1000, amount=None):
    return NS(item="Box file", quantity=quantity, unit_price=unit_price, amount=amount or quantity * unit_price)


def invoice(id="DOC-1", no="INV-1", lines=None, total=None, day=1):
    lines = lines or [line()]
    subtotal = sum(x.amount for x in lines)
    return NS(invoice_id=id, invoice_no=no, po_id="PO-1", invoice_date=date(2025, 1, day), lines=lines,
              subtotal=subtotal, tax=0, total=subtotal if total is None else total)


def purchase(invoices, received=10):
    return NS(purchase_id="PUR-1", invoices=invoices, purchase_orders=[NS(po_id="PO-1", lines=[line()])],
              goods_receipts=[NS(grn_id="GRN-1", lines=[line(received)])])


def test_checks_match_labels(engine, data_dir):
    scores, alarms = evaluate(run_checks(engine), data_dir / "records" / "labels.csv")
    assert len(scores) == 12
    assert (scores.precision == 1).all() and (scores.recall == 1).all()
    assert alarms.wrongly_flagged.sum() == 0


def test_price_tolerance():
    assert not list(price_mismatch(purchase([invoice(lines=[line(unit_price=1020)])])))
    assert list(price_mismatch(purchase([invoice(lines=[line(unit_price=1021)])])))


def test_duplicate_found_when_only_the_number_matches():
    p = purchase([invoice(), invoice("DOC-2", "inv 1", total=9999, day=2)])
    assert [f.records for f in duplicate_invoice(p)] == [("DOC-2", "DOC-1")]


def test_duplicate_is_not_also_a_quantity_mismatch():
    assert not list(quantity_mismatch(purchase([invoice(), invoice("DOC-2", "INV-1A", day=2)])))


def test_partial_deliveries_add_up():
    parts = [invoice(lines=[line(6)]), invoice("DOC-2", "INV-2", [line(4)], day=9)]
    assert not list(quantity_mismatch(purchase(parts)))
    assert list(quantity_mismatch(purchase(parts, received=9)))


def test_wrong_line_amount_is_an_arithmetic_error():
    assert list(invoice_total_error(purchase([invoice(lines=[line(amount=12000)])])))
