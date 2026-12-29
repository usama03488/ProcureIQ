import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import workflow
from ..models import PurchaseOrder, RequestState
from .common import attempt, engine, me, supplier_names


def page():
    st.title("Goods received")
    with Session(engine()) as session:
        names = supplier_names(session)
        orders = {o.po_id: f"{o.po_id}: {names[o.supplier_id]}" for o in session.scalars(select(PurchaseOrder).join(
            RequestState, RequestState.purchase_id == PurchaseOrder.purchase_id).order_by(PurchaseOrder.po_id.desc()))}
    left = {po: workflow.still_to_receive(engine(), po) for po in orders}
    orders = {po: label for po, label in orders.items() if any(left[po].values())}
    if not orders:
        st.info("No order made here is waiting for goods.")
        return
    po_id = st.selectbox("Order", list(orders), format_func=orders.get)
    with st.form(f"goods-{po_id}-{sum(left[po_id].values())}"):
        arrived = {item: st.number_input(f"{item} ({n:,} still to come)", 0, n, n, step=1)
                   for item, n in left[po_id].items() if n}
        if st.form_submit_button("Record what arrived", type="primary"):
            attempt(workflow.receive_goods, "Recorded goods receipt {}.", engine(), po_id, me(), arrived)
