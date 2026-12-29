import time
from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import workflow
from ..models import Quotation, RequestLine, Requisition, Supplier
from .common import attempt, engine, me, money, with_status
from .reading import as_picture, reader
from .samples import sample

TERMS = ["Net 15", "Net 30", "Net 45", "Advance 50%"]


def page():
    st.title("Quotations")
    waiting = with_status("quoting")
    if not waiting:
        st.info("No purchase is waiting for quotations. Submit a request first.")
        return
    purchase_id = st.selectbox("Purchase", list(waiting), format_func=waiting.get)
    with Session(engine()) as session:
        category = session.get(Requisition, purchase_id).category
        wanted = {x.item: x.quantity for x in session.scalars(
            select(RequestLine).where(RequestLine.purchase_id == purchase_id).order_by(RequestLine.line_no))}
        suppliers = {s.supplier_id: s for s in session.scalars(select(Supplier).where(Supplier.category == category).order_by(Supplier.name))}
        quotations = session.scalars(select(Quotation).where(Quotation.purchase_id == purchase_id).order_by(Quotation.total)).all()
        prices = {q.quotation_id: {x.item: x.unit_price for x in q.lines} for q in quotations}
    left = {k: s for k, s in suppliers.items() if k not in {q.supplier_id for q in quotations}}
    if quotations:
        _compare(purchase_id, wanted, quotations, prices, suppliers)
    st.subheader("Add a quotation")
    if left:
        _add(purchase_id, wanted, left)
    else:
        st.info("Every supplier in this category has quoted.")


def _compare(purchase_id, wanted, quotations, prices, suppliers):
    st.subheader("Compare")
    lowest = min(q.total for q in quotations)
    table = {}
    for q in quotations:
        extra = q.total - lowest
        table[suppliers[q.supplier_id].name] = {
            **{f"{item} x {n:,}": f"{prices[q.quotation_id][item]:,}" for item, n in wanted.items()},
            "Total with tax": money(q.total), "Against the lowest": "Lowest" if not extra else f"+{extra:,} ({extra / lowest:.1%})",
            "Delivery": f"{q.delivery_days} days", "Payment terms": q.payment_terms}
    st.dataframe(pd.DataFrame(table), width="stretch")
    if len(quotations) < 3:
        st.caption(f"{len(quotations)} so far. Past purchases compared 3.")
    labels = {q.quotation_id: f"{suppliers[q.supplier_id].name}, {money(q.total)}" for q in quotations}
    chosen = st.radio("Choose a quotation", list(labels), format_func=labels.get)
    dearer = next(q.total for q in quotations if q.quotation_id == chosen) > lowest
    reason = st.text_input("Why not the lowest?", key=f"reason-{chosen}") if dearer else ""
    if st.button("Send for approval", type="primary"):
        attempt(workflow.choose_quotation, "Sent for approval.", engine(), purchase_id, me(), chosen, reason)


def _add(purchase_id, wanted, suppliers):
    store = f"quotation-{purchase_id}"
    how = st.radio("How", ["Upload a file", "Type it in", "Make a sample"], horizontal=True, label_visibility="collapsed")
    image = None
    if how == "Upload a file":
        file = st.file_uploader("Quotation image or PDF", ["pdf", "jpg", "jpeg", "png"], key=f"file-{store}")
        image = file.getvalue() if file and st.button("Read it") else None
    elif how == "Make a sample":
        st.caption("Draws a made-up quotation image and reads it, for trying out the application.")
        supplier = st.selectbox("From", list(suppliers), format_func=lambda k: suppliers[k].name, key=f"sample-{store}")
        poor = st.checkbox("Make it a very poor scan")
        if st.button("Make and read"):
            seed = int(purchase_id[4:]) * 100 + int(supplier[4:])
            lines = [(item, n, _made_up_price(item, seed)) for item, n in wanted.items()]
            image = sample("quotation", suppliers[supplier], f"QT-{seed}", date.today(), lines, poor=poor, seed=seed)
    if image:
        try:
            with st.spinner("Reading"):
                image, notes = as_picture(image) if how == "Upload a file" else (image, [])
                reading = reader().read(image)
                reading.reasons[:0] = notes
                st.session_state[store] = image, reading, time.time_ns()
        except ValueError as problem:
            st.error(str(problem))
    found, held = (None, None), st.session_state.get(store) if how != "Type it in" else None
    form = st.container()
    if held:
        picture, form = st.columns(2)
        picture.image(held[0], width="stretch")
        found = _match(held[1], wanted, suppliers, form)
    elif how != "Type it in":
        return
    _form(form, purchase_id, wanted, suppliers, *found, store, held)


def _made_up_price(item, seed):
    """Near what was last paid, so that sample quotations differ in a believable way."""
    from ..models import QuotationLine
    with Session(engine()) as session:
        paid = session.scalar(select(QuotationLine.unit_price).where(QuotationLine.item == item).order_by(QuotationLine.id.desc()).limit(1))
    return max(1, round((paid or 1000) * (0.92 + seed * 7 % 25 / 100)))


def _match(reading, wanted, suppliers, place):
    """Link what was read to the request. Returns (supplier id, price of each item)."""
    from ..matching.matcher import ItemMatcher, SupplierMatcher
    document, notes = reading.document, list(reading.reasons)
    if reading.poor:
        notes.insert(0, "this is a poor scan, so please scan it again if you can")
    if document.document_type not in ("quotation", None):
        notes.append(f"this looks like a {document.document_type.replace('_', ' ')}, not a quotation")
    names = {s.name: k for k, s in suppliers.items()}
    match = SupplierMatcher(list(names)).match([document.supplier_name])[0] if document.supplier_name else None
    if not match or not match.accepted:
        notes.append(f"supplier {document.supplier_name or 'not found'} is not one that still has to quote")
    prices = {}
    lines = [x for x in document.lines if x.item]
    for line, m in zip(lines, ItemMatcher(list(wanted), encoder=reader().encoder).match([x.item for x in lines])):
        if not m.accepted:
            notes.append(f"{line.item} was not requested")
        elif line.unit_price is not None and not document.foreign:
            prices[m.best] = line.unit_price
            if line.quantity != wanted[m.best]:
                notes.append(f"{m.best}: quoted for {line.quantity}, but {wanted[m.best]} are wanted")
    if set(prices) == set(wanted) and document.total is not None:
        total = workflow.quotation_totals(wanted, prices)[2]
        if abs(total - document.total) > 1:
            notes.append(f"these prices come to {total:,}, but the quotation says {document.total:,}")
    if notes:
        place.warning("Check these against the image:\n" + "\n".join(f"- {n}" for n in notes))
    return names[match.best] if match and match.accepted else None, prices


def _form(place, purchase_id, wanted, suppliers, supplier, prices, store, held):
    prices = prices or {}
    key = f"{store}-{held[2] if held else 'typed'}"
    read_date = None
    if held and held[1].document.document_date:
        read_date = date.fromisoformat(held[1].document.document_date)
    with place.form(f"form-{key}"):
        options = list(suppliers)
        supplier = st.selectbox("Supplier", options, options.index(supplier) if supplier else None,
                                format_func=lambda k: suppliers[k].name, key=f"supplier-{key}")
        day = st.date_input("Quotation date", read_date if held else "today", key=f"date-{key}")
        typed = {item: st.number_input(f"Price of one {item} ({n:,} wanted)", min_value=1, step=1, key=f"price-{key}-{item}",
                                       value=max(1, int(prices[item])) if item in prices else None) for item, n in wanted.items()}
        if held:
            st.caption("The image does not show the next two, so ask the supplier.")
        days = st.number_input("Delivery days", min_value=0, step=1, value=None, key=f"days-{key}")
        terms = st.selectbox("Payment terms", TERMS, None, key=f"terms-{key}")
        if st.form_submit_button("Add quotation", type="primary"):
            if None in (supplier, day, days, terms) or None in typed.values():
                st.error("Fill in every box.")
                return

            def add():
                quotation = workflow.add_quotation(engine(), purchase_id, me(), supplier, day, days, terms, typed)
                st.session_state.pop(store, None)
                return quotation
            attempt(add, "Added quotation {}.")
