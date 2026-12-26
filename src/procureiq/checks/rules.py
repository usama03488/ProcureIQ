"""Control checks for one purchase. Plain arithmetic and dates, no AI.

Each rule takes a purchase (a Requisition with its linked records) and yields Findings.
"""
import re
from collections import Counter
from dataclasses import dataclass

PRICE_TOLERANCE_PERCENT = 2  # of the PO unit price
ROUNDING_TOLERANCE = 1  # rupees


@dataclass(frozen=True)
class Finding:
    purchase_id: str
    rule: str
    message: str
    records: tuple[str, ...]  # ids of the documents that prove it


def normalise_invoice_no(number: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", number.upper())


def split_duplicates(invoices):
    """Return (unique invoices, [(duplicate, original), ...])."""
    unique, duplicates = [], []
    for invoice in sorted(invoices, key=lambda i: (i.invoice_date, i.invoice_id)):
        original = next((u for u in unique if u.po_id == invoice.po_id and (
            u.total == invoice.total
            or normalise_invoice_no(u.invoice_no) == normalise_invoice_no(invoice.invoice_no))), None)
        if original:
            duplicates.append((invoice, original))
        else:
            unique.append(invoice)
    return unique, duplicates


def duplicate_invoice(p):
    for copy, original in split_duplicates(p.invoices)[1]:
        yield Finding(p.purchase_id, "duplicate_invoice",
                      f"Invoice {copy.invoice_no} looks like a repeat of {original.invoice_no} "
                      f"(PKR {copy.total:,}, same purchase order).",
                      (copy.invoice_id, original.invoice_id))


def price_mismatch(p):
    prices = {(po.po_id, line.item): line.unit_price for po in p.purchase_orders for line in po.lines}
    for invoice in p.invoices:
        for line in invoice.lines:
            ordered = prices.get((invoice.po_id, line.item))
            if ordered and abs(line.unit_price - ordered) * 100 > PRICE_TOLERANCE_PERCENT * ordered:
                yield Finding(p.purchase_id, "price_mismatch",
                              f"{line.item}: invoiced at PKR {line.unit_price:,}, ordered at PKR {ordered:,} "
                              f"({line.unit_price / ordered - 1:+.1%}).",
                              (invoice.invoice_id, invoice.po_id))


def missing_goods_receipt(p):
    if p.invoices and not p.goods_receipts:
        yield Finding(p.purchase_id, "missing_goods_receipt", "Invoiced, but no goods receipt is recorded.",
                      tuple(i.invoice_id for i in p.invoices))


def quantity_mismatch(p):
    if not p.goods_receipts:
        return  # reported by missing_goods_receipt
    unique, _ = split_duplicates(p.invoices)
    invoiced, received = Counter(), Counter()
    for invoice in unique:
        for line in invoice.lines:
            invoiced[line.item] += line.quantity
    for receipt in p.goods_receipts:
        for line in receipt.lines:
            received[line.item] += line.quantity
    records = tuple(i.invoice_id for i in unique) + tuple(g.grn_id for g in p.goods_receipts)
    for item, quantity in invoiced.items():
        if quantity > received[item]:
            yield Finding(p.purchase_id, "quantity_mismatch",
                          f"{item}: invoiced {quantity:,}, received {received[item]:,}.", records)


def invoice_total_error(p):
    for invoice in p.invoices:
        problems = []
        if any(abs(line.quantity * line.unit_price - line.amount) > ROUNDING_TOLERANCE for line in invoice.lines):
            problems.append("a line amount is not quantity x price")
        if abs(sum(line.amount for line in invoice.lines) - invoice.subtotal) > ROUNDING_TOLERANCE:
            problems.append("lines do not add up to the subtotal")
        expected = invoice.subtotal + invoice.tax
        if abs(expected - invoice.total) > ROUNDING_TOLERANCE:
            problems.append(f"subtotal plus tax is PKR {expected:,}, invoice says PKR {invoice.total:,}")
        if problems:
            yield Finding(p.purchase_id, "invoice_total_error",
                          f"Invoice {invoice.invoice_no}: {'; '.join(problems)}.", (invoice.invoice_id,))


def po_after_invoice(p):
    orders = {po.po_id: po for po in p.purchase_orders}
    for invoice in p.invoices:
        po = orders.get(invoice.po_id)
        if po and po.po_date > invoice.invoice_date:
            yield Finding(p.purchase_id, "po_after_invoice",
                          f"Purchase order dated {po.po_date}, after the invoice of {invoice.invoice_date}.",
                          (po.po_id, invoice.invoice_id))


def approval_checks(p):
    """missing_approval, approval_over_limit, self_approval and late_approval."""
    for po in p.purchase_orders:
        approvals = [a for a in p.approvals if a.po_id == po.po_id]
        if not approvals:
            yield Finding(p.purchase_id, "missing_approval", f"{po.po_id} has no approval.", (po.po_id,))
        for a in approvals:
            records = (a.approval_id, po.po_id)
            if po.total > a.approver.approval_limit:
                yield Finding(p.purchase_id, "approval_over_limit",
                              f"PKR {po.total:,} approved by a {a.approver.role} "
                              f"with a limit of PKR {a.approver.approval_limit:,}.", records)
            if a.approver_id == p.requester_id:
                yield Finding(p.purchase_id, "self_approval", "The requester approved their own purchase.", records)
            if a.approval_date > po.po_date:
                yield Finding(p.purchase_id, "late_approval",
                              f"Approved on {a.approval_date}, after the order of {po.po_date}.", records)


def unjustified_supplier(p):
    if not p.quotations:
        return
    cheapest = min(p.quotations, key=lambda q: q.total)
    for q in p.quotations:
        if q.selected and q.total > cheapest.total and not (q.selection_reason or "").strip():
            yield Finding(p.purchase_id, "unjustified_supplier",
                          f"Chosen quote is PKR {q.total - cheapest.total:,} above the lowest, with no reason given.",
                          (q.quotation_id, cheapest.quotation_id))


PURCHASE_RULES = (duplicate_invoice, price_mismatch, missing_goods_receipt, quantity_mismatch, invoice_total_error,
                  po_after_invoice, approval_checks, unjustified_supplier)
