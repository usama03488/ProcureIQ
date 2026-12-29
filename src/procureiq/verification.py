"""Check invoices read from images against the purchase orders, receipts and approvals in the database.

An invoice is clear only if every value was read, it could be linked to its order, and no check failed. Anything
else goes to a person. Values are never corrected to make a check pass.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from types import SimpleNamespace

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from .checks.rules import (Finding, duplicate_invoice, invoice_total_error, missing_goods_receipt, po_after_invoice,
                           price_mismatch, quantity_mismatch)
from .extraction.document import LINE_LABELS, ExtractedDocument
from .matching.matcher import ItemMatcher, SupplierMatcher
from .models import GoodsReceipt, PurchaseOrder, Requisition, Supplier

INVOICE_RULES = (duplicate_invoice, price_mismatch, missing_goods_receipt, quantity_mismatch, invoice_total_error,
                 po_after_invoice)
NEEDED = ("supplier_name", "document_no", "document_date", "po_ref", "subtotal", "tax", "total")


@dataclass
class InvoiceResult:
    invoice_id: str
    purchase_id: str | None = None
    findings: list[Finding] = field(default_factory=list)  # failed control checks
    review: list[str] = field(default_factory=list)        # reasons the reading may be wrong or incomplete
    linked: SimpleNamespace | None = None                  # the invoice in the order's own item names, once linked

    @property
    def clear(self) -> bool:
        return not self.findings and not self.review


def verify_invoices(engine, extracted: dict[str, tuple[ExtractedDocument, list[str]]], encoder=None,
                    with_stored: bool = False) -> list[InvoiceResult]:
    """Check a batch of invoices. Duplicates and part deliveries are only seen if all the invoices are in the batch.

    with_stored=True also compares them with the invoices already in the database. Leave it off when the images are
    of those same invoices, or every one is a duplicate.
    """
    if encoder is None:
        from .matching.meaning import MeaningEncoder
        encoder = MeaningEncoder()
    results = {k: InvoiceResult(k, review=list(problems)) for k, (_, problems) in extracted.items()}
    with Session(engine) as session:
        numbers = {d.po_ref for d, _ in extracted.values() if d.po_ref}
        orders = {po.po_id: po for po in session.scalars(
            select(PurchaseOrder).where(PurchaseOrder.po_id.in_(numbers)).options(selectinload(PurchaseOrder.lines)))}
        suppliers = {s.supplier_id: s.name for s in session.scalars(select(Supplier))}
        by_purchase = defaultdict(list)
        for invoice_id, (document, _) in extracted.items():
            result = results[invoice_id]
            invoice = _link(invoice_id, document, orders, suppliers, encoder, result)
            if invoice:
                result.linked = invoice
                by_purchase[result.purchase_id].append(invoice)
        purchases = session.scalars(select(Requisition).where(Requisition.purchase_id.in_(by_purchase)).options(
            selectinload(Requisition.purchase_orders).selectinload(PurchaseOrder.lines),
            selectinload(Requisition.goods_receipts).selectinload(GoodsReceipt.lines)))
        for p in purchases:
            view = SimpleNamespace(purchase_id=p.purchase_id, purchase_orders=p.purchase_orders,
                                   goods_receipts=p.goods_receipts,
                                   invoices=by_purchase[p.purchase_id] + (list(p.invoices) if with_stored else []))
            for finding in (f for rule in INVOICE_RULES for f in rule(view)):
                for invoice in view.invoices:
                    if invoice.invoice_id in results and invoice.invoice_id in finding.records:
                        results[invoice.invoice_id].findings.append(finding)
    return list(results.values())


def _link(invoice_id, document, orders, suppliers, encoder, result):
    """Return the invoice in the form the checks use, or None (with the reason in result.review)."""
    if document.document_type not in ("invoice", None):
        result.review.append(f"this is a {document.document_type.replace('_', ' ')}, not an invoice")
        return None
    order = orders.get(document.po_ref)
    if order is None:
        if document.po_ref:
            result.review.append(f"purchase order {document.po_ref} does not exist")
        return None
    supplier = suppliers[order.supplier_id]
    if document.supplier_name:
        # Compared with every supplier, not just the expected one. A misread order number shows up here.
        found = SupplierMatcher(list(suppliers.values())).match([document.supplier_name])[0]
        if not found.accepted or found.best != supplier:
            result.review.append(f"supplier reads {document.supplier_name}, but {order.po_id} is with {supplier}")
            return None
    result.purchase_id = order.purchase_id
    if document.foreign:
        return None  # comparing with rupee prices would mean nothing. The extraction step lists the reason
    if any(getattr(document, name) is None for name in NEEDED) or not document.lines or any(
            getattr(line, name) is None for line in document.lines for name in LINE_LABELS):
        return None  # the missing values are already listed by the extraction step
    matches = ItemMatcher([line.item for line in order.lines], encoder=encoder).match([x.item for x in document.lines])
    unmatched = [m.name for m in matches if not m.accepted]
    if unmatched:
        result.review.append(f"not recognised on {order.po_id}: {', '.join(unmatched)}")
        return None
    lines = [SimpleNamespace(item=m.best, quantity=x.quantity, unit_price=x.unit_price, amount=x.amount)
             for m, x in zip(matches, document.lines)]
    return SimpleNamespace(invoice_id=invoice_id, po_id=order.po_id, invoice_no=document.document_no,
                           invoice_date=date.fromisoformat(document.document_date), lines=lines,
                           subtotal=document.subtotal, tax=document.tax, total=document.total)


def score_verification(results, purchase_of: dict[str, str], exception_of: dict[str, str]):
    """One row per purchase: what was planted, and whether it was caught, sent to a person or missed.

    purchase_of maps each invoice to its true purchase; exception_of maps each purchase to its planted exception.
    """
    import pandas as pd

    grouped = defaultdict(list)
    for r in results:
        grouped[purchase_of[r.invoice_id]].append(r)
    rows = []
    for purchase_id, invoices in grouped.items():
        planted = exception_of[purchase_id]
        rules, review = {f.rule for r in invoices for f in r.findings}, any(r.review for r in invoices)
        if planted == "none":
            outcome = "false exception" if rules else "sent to a person" if review else "cleared"
        else:
            outcome = "caught" if planted in rules else "sent to a person" if rules or review else "missed"
        rows.append(dict(purchase_id=purchase_id, planted=planted, outcome=outcome, found=" ".join(sorted(rules)),
                         review="; ".join(x for r in invoices for x in r.review)))
    return pd.DataFrame(rows)
