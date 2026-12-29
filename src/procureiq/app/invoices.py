from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import workflow
from ..extraction.document import ExtractedDocument, LineItem
from ..extraction.parse import CURRENCIES, HOME_CURRENCY
from ..models import Employee, Invoice, InvoiceReview, PurchaseOrder, RequestState, Supplier
from .common import attempt, engine, me, money, supplier_names
from .reading import as_picture, reader
from .samples import PROBLEMS, sample

COLUMNS = {"item": "Item", "quantity": "Quantity", "unit_price": "Price", "amount": "Amount"}


def page():
    st.title("Invoices")
    with Session(engine()) as session:
        waiting = {r.id: f"{r.file_name}, uploaded {r.uploaded_at:%d %b %H:%M}" for r in session.scalars(
            select(InvoiceReview).where(InvoiceReview.status == "waiting").order_by(InvoiceReview.id.desc()))}
    if "show_next" in st.session_state:
        st.session_state["view"] = st.session_state.pop("show_next")
    view = st.radio("View", ["Upload", "Review", "Decided"], horizontal=True, key="view", label_visibility="collapsed",
                    format_func=lambda v: f"Review ({len(waiting)})" if v == "Review" else v)
    if view == "Upload":
        _upload()
    elif view == "Decided":
        _decided()
    elif waiting:
        _review(st.selectbox("Invoice", list(waiting), format_func=waiting.get))
    else:
        st.info("No invoice is waiting for a decision.")


def _upload():
    how = st.radio("How", ["Upload a file", "Make a sample"], horizontal=True, label_visibility="collapsed")
    image, name = None, None
    if how == "Upload a file":
        file = st.file_uploader("Invoice image or PDF", ["pdf", "jpg", "jpeg", "png"])
        if file and st.button("Read it", type="primary"):
            image, name = file.getvalue(), file.name
    else:
        image, name = _make_sample()
    if image:
        try:
            with st.spinner("Reading"):
                image, notes = as_picture(image) if how == "Upload a file" else (image, [])
                reading = reader().read(image)
                reading.reasons[:0] = notes
                st.session_state["scan"] = name, image, reading
        except ValueError as problem:
            st.error(str(problem))
    if "scan" not in st.session_state:
        return
    name, image, reading = st.session_state["scan"]

    def keep():
        review = workflow.upload_invoice(engine(), me(), name, image, reading.document, reading.reasons, reading.poor)
        del st.session_state["scan"]
        st.session_state["show_next"] = "Review"
        return review
    if not reading.poor:
        attempt(keep, "The invoice was read. Check it below.")
    st.warning("**This scan is hard to read, so please scan it again** at a higher quality. You can use it as it is, "
               "but you will have to compare every value with the image.")
    st.image(image, width=450)
    if st.button("Use this scan anyway"):
        attempt(keep, "The invoice was kept. Check it below.")


def _make_sample():
    st.caption("Draws a made-up invoice for an order placed here, for trying out the application.")
    with Session(engine()) as session:
        names = supplier_names(session)
        orders = {o.po_id: f"{o.po_id}: {names[o.supplier_id]}" for o in session.scalars(select(PurchaseOrder).join(
            RequestState, RequestState.purchase_id == PurchaseOrder.purchase_id).order_by(PurchaseOrder.po_id.desc()))}
        if not orders:
            st.info("No order has been placed here yet.")
            return None, None
        po_id = st.selectbox("Order", list(orders), format_func=orders.get)
        problem = st.selectbox("What should be wrong with it?", PROBLEMS)
        poor = st.checkbox("Make it a very poor scan", key="poor-invoice")
        if not st.button("Make and read", type="primary"):
            return None, None
        order = session.get(PurchaseOrder, po_id)
        count = session.scalar(select(func.count()).select_from(InvoiceReview))
        lines = [(x.item, x.quantity, x.unit_price) for x in order.lines]
        number = f"INV-{int(po_id[3:]) * 10 + count}"
        return sample("invoice", session.get(Supplier, order.supplier_id), number, max(date.today(), order.po_date), lines,
                      po_id, problem, poor, seed=count), f"{number}.jpg"


def _review(review_id):
    with Session(engine()) as session:
        row = session.get(InvoiceReview, review_id)
        image, reasons, poor, read = row.image, row.reasons, row.poor_scan, workflow.document_from_dict(row.reading)
    if poor or reasons:
        notes = (["this is a poor scan"] if poor else []) + reasons
        st.warning("The reading may be wrong:\n" + "\n".join(f"- {n}" for n in notes))
    picture, values = st.columns(2)
    picture.image(image, width="stretch")
    with values:
        document = _edit(review_id, read)
    order = _order_lines(document.po_ref)
    if order:
        with st.expander(f"What {document.po_ref} ordered"):
            st.dataframe(order, hide_index=True, width="stretch")
    try:
        result = workflow.check_invoice(engine(), document, reader().encoder)
    except ValueError as problem:
        st.error(str(problem))
        return
    st.subheader("Checks")
    for finding in result.findings:
        st.error(f"**{finding.rule.replace('_', ' ').capitalize()}.** {finding.message}")
    for reason in result.review:
        st.warning(reason[0].upper() + reason[1:])
    if result.purchase_id is None and document.document_type in ("invoice", None):
        _find_order(review_id, document)
    if result.clear:
        st.success("Every check passed.")
    compared = st.checkbox("I compared every value with the image", key=f"compared-{review_id}") if poor or reasons else False
    note = st.text_input("Note (needed to reject, or to accept with a failed check)", key=f"note-{review_id}")
    yes, no = st.columns(2)
    step = dict(note=note, compared=compared, encoder=reader().encoder)
    if yes.button("Accept", type="primary", width="stretch", disabled=result.linked is None):
        attempt(workflow.decide_invoice, "Accepted and stored as {}.", engine(), review_id, me(), document, True, **step)
    if no.button("Reject", width="stretch"):
        attempt(workflow.decide_invoice, "Rejected.", engine(), review_id, me(), document, False, **step)


def _find_order(review_id, document):
    """Help to correct an order number. The person chooses, and nothing is chosen beforehand."""
    orders = {o.po_id: f"{o.po_id}, {o.po_date:%d %b %Y}, {money(o.total)}: " + ", ".join(f"{x.quantity:,} x {x.item}" for x in o.lines)
              for o in workflow.open_orders(engine(), document.supplier_name)}
    if not orders:
        st.info(f"No order with {document.supplier_name or 'this supplier'} is waiting for an invoice. Check the supplier name, and that the order was approved.")
        return
    chosen = st.selectbox(f"Orders with {document.supplier_name} that are waiting for an invoice", list(orders), None, format_func=orders.get,
                          placeholder="Choose the order this invoice is for", key=f"find-{review_id}")
    st.button("Use this order number", disabled=chosen is None, on_click=_use_order, args=(review_id, chosen))


def _use_order(review_id, po_id):
    st.session_state[f"Order number-{review_id}"] = po_id


def _edit(review_id, read) -> ExtractedDocument:
    """The values that were read, for a person to correct. Nothing is corrected automatically."""
    def text(label, value, place):
        return place.text_input(label, value or "", key=f"{label}-{review_id}").strip() or None

    def number(label, value, place):
        return _number(place.number_input(label, value=None if value is None else float(value), format="%0.10g",
                                          key=f"{label}-{review_id}"))

    left, right = st.columns(2)
    supplier, po_ref = text("Supplier", read.supplier_name, left), text("Order number", read.po_ref, right)
    invoice_no = text("Invoice number", read.document_no, left)
    day = right.date_input("Invoice date", date.fromisoformat(read.document_date) if read.document_date else None,
                           min_value=date(2000, 1, 1), key=f"date-{review_id}")
    table = pd.DataFrame([[getattr(x, k) for k in COLUMNS] for x in read.lines], columns=list(COLUMNS.values()))
    table = table.astype({"Item": "object", "Quantity": "float", "Price": "float", "Amount": "float"})
    table = st.data_editor(table, num_rows="dynamic", hide_index=True, width="stretch", key=f"lines-{review_id}")
    lines = [LineItem(None if pd.isna(r.Item) else str(r.Item).strip() or None, _number(r.Quantity), _number(r.Price), _number(r.Amount))
             for r in table.itertuples()]
    a, b, c, d = st.columns(4)
    shown = read.currency or HOME_CURRENCY
    currency = d.selectbox("Currency", CURRENCIES, CURRENCIES.index(shown), key=f"currency-{review_id}")
    subtotal, tax, total = (number(label, value, place) for label, value, place in (
        ("Subtotal", read.subtotal, a), ("Tax", read.tax, b), ("Total", read.total, c)))
    return ExtractedDocument(read.document_type, supplier, invoice_no, day.isoformat() if day else None, po_ref, lines,
                             subtotal, tax, total, read.confidence, read.currency if currency == shown else currency)


def _number(value):
    if value is None or pd.isna(value):
        return None
    return int(value) if float(value).is_integer() else float(value)


def _order_lines(po_id):
    with Session(engine()) as session:
        order = session.get(PurchaseOrder, po_id) if po_id else None
        return [{"Item": x.item, "Quantity": x.quantity, "Price": x.unit_price} for x in order.lines] if order else []


def _decided():
    with Session(engine()) as session:
        names = {e.employee_id: e.name for e in session.scalars(select(Employee))}
        rows = session.scalars(select(InvoiceReview).where(InvoiceReview.status != "waiting").order_by(InvoiceReview.decided_at.desc()).limit(200)).all()
        if not rows:
            st.info("No invoice has been decided yet.")
            return
        st.dataframe([{"Decided": r.decided_at, "Decision": r.status.capitalize(), "Invoice": r.final["document_no"],
                       "Order": r.final["po_ref"], "Total": r.final["total"], "By": names[r.decided_by],
                       "Corrected": r.final != r.reading, "Failed checks": "; ".join(r.findings), "Note": r.note or ""} for r in rows],
                     hide_index=True, width="stretch",
                     column_config={"Decided": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"),
                                    "Total": st.column_config.NumberColumn(format="localized")})
