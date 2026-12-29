"""Take a purchase from draft request to accepted invoice.

Every step checks its own rules here, not on the screen, so no page can skip one. People make each decision, and
every step is added to the activity log.
"""
from dataclasses import asdict
from datetime import date, datetime
from types import SimpleNamespace

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from .checks.engine import split_orders
from .extraction.document import ExtractedDocument, LineItem
from .models import (Activity, Approval, ApprovalLimit, Employee, GoodsReceipt, GoodsReceiptLine, Invoice, InvoiceLine,
                     InvoiceReview, POLine, PurchaseOrder, Quotation, QuotationLine, RequestLine, RequestState,
                     Requisition, Supplier)
from .verification import InvoiceResult, verify_invoices

TAX_PERCENT = 18  # flat rate used throughout the synthetic data
NEW_INVOICE = "this invoice"  # stands for the id until the invoice is accepted


class WorkflowError(Exception):
    """A step that is not allowed. The message is written for the person using the application."""


def _next_id(session, column, prefix):
    last = session.scalar(select(column).where(column.like(f"{prefix}-%")).order_by(func.length(column).desc(), column.desc()).limit(1))
    return f"{prefix}-{int(last.split('-')[1]) + 1 if last else 1:05d}"


def _state(session, purchase_id, *expected) -> RequestState:
    state = session.get(RequestState, purchase_id)
    if state is None:
        raise WorkflowError(f"{purchase_id} was imported, so its steps cannot be changed here.")
    if state.status not in expected:
        raise WorkflowError(f"{purchase_id} has moved on: its status is now {state.status.replace('_', ' ')}.")
    return state


def _log(session, purchase_id, who, action, note=None):
    session.add(Activity(purchase_id=purchase_id, at=datetime.now(), employee_id=who, action=action, note=note or None))


def _whole(value, name, smallest=1) -> int:
    if value is None or value != value or int(value) != value or value < smallest:
        raise WorkflowError(f"{name} must be a whole number of at least {smallest}.")
    return int(value)


def save_request(engine, who: str, category: str, purpose: str, items: list[tuple[str, int]],
                 purchase_id: str | None = None, today: date | None = None) -> str:
    """Create a draft, or replace the contents of one."""
    names = [name for name, _ in items]
    if not items:
        raise WorkflowError("Add at least one item.")
    if None in names:
        raise WorkflowError("Choose an item for every row.")
    if len(set(names)) < len(names):
        raise WorkflowError("Each item can only be listed once.")
    if not purpose.strip():
        raise WorkflowError("Say what the purchase is for.")
    items = [(name, _whole(quantity, f"The quantity of {name}")) for name, quantity in items]
    with Session(engine) as session, session.begin():
        if purchase_id:
            state, request = _state(session, purchase_id, "draft"), session.get(Requisition, purchase_id)
            _own(request, who)
            request.category, state.purpose = category, purpose.strip()
            for line in session.scalars(select(RequestLine).where(RequestLine.purchase_id == purchase_id)):
                session.delete(line)
            session.flush()
        else:
            purchase_id = _next_id(session, Requisition.purchase_id, "PUR")
            session.add(Requisition(purchase_id=purchase_id, requisition_date=today or date.today(), category=category,
                                    department=session.get(Employee, who).department, requester_id=who))
            session.flush()
            session.add(RequestState(purchase_id=purchase_id, status="draft", purpose=purpose.strip()))
            _log(session, purchase_id, who, "Created the request")
        session.add_all(RequestLine(purchase_id=purchase_id, line_no=n, item=name, quantity=quantity)
                        for n, (name, quantity) in enumerate(items, 1))
    return purchase_id


def _own(request, who):
    if request.requester_id != who:
        raise WorkflowError("Only the person who made this request can do that.")


def submit_request(engine, purchase_id: str, who: str) -> None:
    with Session(engine) as session, session.begin():
        state = _state(session, purchase_id, "draft")
        _own(session.get(Requisition, purchase_id), who)
        state.status = "quoting"
        _log(session, purchase_id, who, "Submitted the request")


def quotation_totals(quantities: dict[str, int], prices: dict[str, int]) -> tuple[int, int, int]:
    subtotal = sum(quantities[item] * prices[item] for item in quantities)
    tax = (subtotal * TAX_PERCENT + 50) // 100
    return subtotal, tax, subtotal + tax


def add_quotation(engine, purchase_id: str, who: str, supplier_id: str, quotation_date: date, delivery_days: int,
                  payment_terms: str, prices: dict[str, int]) -> str:
    """Record one supplier's price for everything requested, so that quotations can be compared fairly."""
    with Session(engine) as session, session.begin():
        _state(session, purchase_id, "quoting")
        lines = session.scalars(select(RequestLine).where(RequestLine.purchase_id == purchase_id).order_by(RequestLine.line_no)).all()
        quantities = {line.item: line.quantity for line in lines}
        if set(prices) != set(quantities):
            raise WorkflowError("A quotation needs a price for every item requested.")
        prices = {item: _whole(price, f"The price of {item}") for item, price in prices.items()}
        if session.scalar(select(Quotation).where(Quotation.purchase_id == purchase_id, Quotation.supplier_id == supplier_id)):
            raise WorkflowError("This supplier already has a quotation here.")
        subtotal, tax, total = quotation_totals(quantities, prices)
        quotation = Quotation(quotation_id=_next_id(session, Quotation.quotation_id, "QUO"), purchase_id=purchase_id,
                              supplier_id=supplier_id, quotation_date=quotation_date,
                              delivery_days=_whole(delivery_days, "Delivery days", 0), payment_terms=payment_terms,
                              subtotal=subtotal, tax=tax, total=total, selected=False)
        quotation.lines = _priced(QuotationLine, [(i, q, prices[i]) for i, q in quantities.items()])
        session.add(quotation)
        _log(session, purchase_id, who, f"Added quotation {quotation.quotation_id}")
        return quotation.quotation_id


def _priced(kind, lines):
    return [kind(line_no=n, item=i, quantity=q, unit_price=p, amount=q * p) for n, (i, q, p) in enumerate(lines, 1)]


def choose_quotation(engine, purchase_id: str, who: str, quotation_id: str, reason: str = "") -> None:
    with Session(engine) as session, session.begin():
        state = _state(session, purchase_id, "quoting")
        quotations = session.scalars(select(Quotation).where(Quotation.purchase_id == purchase_id)).all()
        chosen = next((q for q in quotations if q.quotation_id == quotation_id), None)
        if chosen is None:
            raise WorkflowError("Choose one of this purchase's quotations.")
        if chosen.total > min(q.total for q in quotations) and not reason.strip():
            raise WorkflowError("This is not the lowest quotation. Give a reason for choosing it.")
        chosen.selected, chosen.selection_reason = True, reason.strip() or None
        state.status = "awaiting_approval"
        _log(session, purchase_id, who, f"Chose quotation {quotation_id}", reason.strip())


def approval_problems(engine, purchase_id: str, who: str) -> list[str]:
    """Why this person may not approve the purchase."""
    with Session(engine) as session:
        person, request = session.get(Employee, who), session.get(Requisition, purchase_id)
        total = _selected(session, purchase_id).total
        problems = ["You made this request, so someone else has to approve it."] if request.requester_id == who else []
        if person.approval_limit < total:
            problems.append(f"The order is PKR {total:,}. Your approval limit is PKR {person.approval_limit:,}.")
        return problems


def _selected(session, purchase_id) -> Quotation:
    return session.scalars(select(Quotation).where(Quotation.purchase_id == purchase_id, Quotation.selected)).one()


def split_order_warnings(engine, purchase_id: str) -> list[str]:
    """Would this order and a recent one together pass an approval limit?"""
    with Session(engine) as session:
        request, quotation = session.get(Requisition, purchase_id), _selected(session, purchase_id)
        others = session.scalars(select(Requisition).where(
            Requisition.requester_id == request.requester_id, Requisition.purchase_id != purchase_id).options(
            selectinload(Requisition.purchase_orders).selectinload(PurchaseOrder.lines))).all()
        limits = sorted(x for x in session.scalars(select(ApprovalLimit.approval_limit_pkr)) if x is not None)
        order = SimpleNamespace(po_id="this order", supplier_id=quotation.supplier_id, total=quotation.total, lines=quotation.lines)
        this = SimpleNamespace(purchase_id=purchase_id, requester_id=request.requester_id,
                               requisition_date=request.requisition_date, purchase_orders=[order])
        return [f.message for f in split_orders([this, *others], limits) if f.purchase_id == purchase_id]


def decide_order(engine, purchase_id: str, who: str, approve: bool, note: str = "", today: date | None = None) -> str | None:
    """Approve, which issues the purchase order, or reject. Returns the order number."""
    today = today or date.today()
    problems = approval_problems(engine, purchase_id, who)
    if problems:
        raise WorkflowError(" ".join(problems))
    if not approve and not note.strip():
        raise WorkflowError("Give a reason for rejecting.")
    with Session(engine) as session, session.begin():
        state = _state(session, purchase_id, "awaiting_approval")
        if not approve:
            state.status = "rejected"
            _log(session, purchase_id, who, "Rejected the order", note.strip())
            return None
        quotation = _selected(session, purchase_id)
        order = PurchaseOrder(po_id=_next_id(session, PurchaseOrder.po_id, "PO"), purchase_id=purchase_id,
                              supplier_id=quotation.supplier_id, quotation_id=quotation.quotation_id, po_date=today,
                              subtotal=quotation.subtotal, tax=quotation.tax, total=quotation.total)
        order.lines = _priced(POLine, [(x.item, x.quantity, x.unit_price) for x in quotation.lines])
        session.add(order)
        session.flush()
        session.add(Approval(approval_id=_next_id(session, Approval.approval_id, "APR"), purchase_id=purchase_id,
                             po_id=order.po_id, approver_id=who, approval_date=today, amount_approved=order.total))
        state.status = "ordered"
        _log(session, purchase_id, who, f"Approved and issued {order.po_id}", note.strip())
        return order.po_id


def still_to_receive(engine, po_id: str) -> dict[str, int]:
    with Session(engine) as session:
        return _outstanding(session, po_id)


def _outstanding(session, po_id):
    left = {}
    for line in session.scalars(select(POLine).where(POLine.po_id == po_id).order_by(POLine.line_no)):
        left[line.item] = left.get(line.item, 0) + line.quantity
    received = select(GoodsReceiptLine).join(GoodsReceipt).where(GoodsReceipt.po_id == po_id)
    for line in session.scalars(received):
        left[line.item] = left.get(line.item, 0) - line.quantity
    return left


def receive_goods(engine, po_id: str, who: str, quantities: dict[str, int], today: date | None = None) -> str:
    quantities = {item: _whole(q, f"The quantity of {item}", 0) for item, q in quantities.items()}
    quantities = {item: q for item, q in quantities.items() if q}
    if not quantities:
        raise WorkflowError("Enter what arrived.")
    with Session(engine) as session, session.begin():
        order = session.get(PurchaseOrder, po_id)
        _state(session, order.purchase_id, "ordered")
        left = _outstanding(session, po_id)
        too_many = [item for item, q in quantities.items() if q > left.get(item, 0)]
        if too_many:
            raise WorkflowError(f"More than was ordered: {', '.join(too_many)}.")
        receipt = GoodsReceipt(grn_id=_next_id(session, GoodsReceipt.grn_id, "GRN"), purchase_id=order.purchase_id,
                               po_id=po_id, receipt_date=today or date.today(), received_by=who)
        receipt.lines = [GoodsReceiptLine(item=item, quantity=q) for item, q in quantities.items()]
        session.add(receipt)
        _log(session, order.purchase_id, who, f"Received goods on {receipt.grn_id}")
        return receipt.grn_id


def document_from_dict(values: dict) -> ExtractedDocument:
    return ExtractedDocument(**{**values, "lines": [LineItem(**line) for line in values["lines"]]})


def upload_invoice(engine, who: str, file_name: str, image: bytes, document: ExtractedDocument, reasons: list[str],
                   poor_scan: bool) -> int:
    """Keep the image and what was read from it, waiting for a person."""
    with Session(engine) as session, session.begin():
        review = InvoiceReview(file_name=file_name[-200:], image=image, uploaded_at=datetime.now(), uploaded_by=who,
                               poor_scan=poor_scan, reading=asdict(document), reasons=list(reasons))
        session.add(review)
        session.flush()
        return review.id


def check_invoice(engine, document: ExtractedDocument, encoder=None) -> InvoiceResult:
    """Run the invoice checks against the order, the receipts and the invoices already accepted."""
    result = verify_invoices(engine, {NEW_INVOICE: (document, document.problems())}, encoder, with_stored=True)[0]
    amounts = [document.subtotal, document.tax, document.total]
    amounts += [v for line in document.lines for v in (line.quantity, line.unit_price, line.amount)]
    if any(v is not None and v != int(v) for v in amounts):
        result.review.append("amounts and quantities must be whole numbers")
        result.linked = None
    return result


def open_orders(engine, supplier_name: str | None) -> list[PurchaseOrder]:
    """Orders with this supplier that are not fully invoiced yet, newest first. The name can be written a little differently."""
    from .matching.matcher import SupplierMatcher
    if not supplier_name:
        return []
    with Session(engine) as session:
        suppliers = {s.name: s.supplier_id for s in session.scalars(select(Supplier))}
        match = SupplierMatcher(list(suppliers)).match([supplier_name])[0]
        if not match.accepted:
            return []
        invoiced = select(func.coalesce(func.sum(InvoiceLine.quantity), 0)).join(Invoice).where(
            Invoice.po_id == PurchaseOrder.po_id).correlate(PurchaseOrder).scalar_subquery()
        ordered = select(func.sum(POLine.quantity)).where(POLine.po_id == PurchaseOrder.po_id).correlate(PurchaseOrder).scalar_subquery()
        return list(session.scalars(select(PurchaseOrder).where(PurchaseOrder.supplier_id == suppliers[match.best], ordered > invoiced).options(
            selectinload(PurchaseOrder.lines)).order_by(PurchaseOrder.po_date.desc(), PurchaseOrder.po_id.desc())))


def decide_invoice(engine, review_id: int, who: str, document: ExtractedDocument, accept: bool, note: str = "",
                   compared: bool = False, encoder=None) -> str | None:
    """Accept or reject an uploaded invoice. The checks run again on exactly the values being accepted."""
    note = note.strip()
    result = check_invoice(engine, document, encoder)
    with Session(engine) as session, session.begin():
        review = session.get(InvoiceReview, review_id)
        if review.status != "waiting":
            raise WorkflowError(f"This invoice was already {review.status}.")
        invoice_id = None
        if accept:
            if result.linked is None:
                raise WorkflowError(f"This invoice cannot be linked to its order yet: {'; '.join(result.review)}.")
            if (review.poor_scan or review.reasons) and not compared:
                raise WorkflowError("Compare the values with the image first, and tick the box.")
            if not result.clear and not note:
                raise WorkflowError("A check failed. Give a reason for accepting this invoice anyway.")
            order = session.get(PurchaseOrder, result.linked.po_id)
            invoice_id = _next_id(session, Invoice.invoice_id, "DOC")
            invoice = Invoice(invoice_id=invoice_id, purchase_id=order.purchase_id, po_id=order.po_id,
                              supplier_id=order.supplier_id, invoice_no=result.linked.invoice_no,
                              invoice_date=result.linked.invoice_date, subtotal=int(document.subtotal),
                              tax=int(document.tax), total=int(document.total))
            invoice.lines = [InvoiceLine(line_no=n, item=x.item, quantity=int(x.quantity), unit_price=int(x.unit_price),
                                         amount=int(x.amount)) for n, x in enumerate(result.linked.lines, 1)]
            session.add(invoice)
            session.flush()
        elif not note:
            raise WorkflowError("Give a reason for rejecting.")
        review.status, review.invoice_id = "accepted" if accept else "rejected", invoice_id
        review.final, review.note = asdict(document), note or None
        review.findings = [f"{f.rule}: {f.message}" for f in result.findings] + result.review
        review.decided_at, review.decided_by = datetime.now(), who
        if result.purchase_id:
            _log(session, result.purchase_id, who, f"{review.status.capitalize()} invoice {document.document_no}", note)
        return invoice_id
