import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import workflow
from ..models import Quotation
from .common import attempt, engine, history, me, money, supplier_names, with_status


def page():
    st.title("Approvals")
    waiting = with_status("awaiting_approval")
    if not waiting:
        st.info("Nothing is waiting for approval.")
        return
    purchase_id = st.selectbox("Purchase", list(waiting), format_func=waiting.get)
    with Session(engine()) as session:
        names = supplier_names(session)
        quotations = session.scalars(select(Quotation).where(Quotation.purchase_id == purchase_id).order_by(Quotation.total)).all()
        chosen = next(q for q in quotations if q.selected)
        left, right = st.columns(2)
        left.metric("Order value, with tax", money(chosen.total))
        right.metric("Supplier", names[chosen.supplier_id])
        st.dataframe([{"Item": x.item, "Quantity": x.quantity, "Price": money(x.unit_price), "Amount": money(x.amount)}
                      for x in chosen.lines], hide_index=True, width="stretch")
        if len(quotations) == 1:
            st.warning("Only one quotation was compared.")
        elif chosen.total > quotations[0].total:
            st.warning(f"{money(chosen.total - quotations[0].total)} above the lowest quotation. Reason given: {chosen.selection_reason}")
        with st.expander(f"Quotations compared ({len(quotations)})"):
            st.dataframe([{"Supplier": names[q.supplier_id], "Total": money(q.total), "Delivery": f"{q.delivery_days} days",
                           "Payment terms": q.payment_terms, "Chosen": q.selected} for q in quotations], hide_index=True, width="stretch")
        for warning in workflow.split_order_warnings(engine(), purchase_id):
            st.warning(f"Possible split order. {warning}")
        problems = workflow.approval_problems(engine(), purchase_id, me())
        if problems:
            st.error("You cannot decide this one. " + " ".join(problems) + " Pick another person in the sidebar.")
        else:
            note = st.text_input("Note (needed to reject)", key=f"note-{purchase_id}")
            yes, no = st.columns(2)
            if yes.button("Approve and issue the order", type="primary", width="stretch"):
                attempt(workflow.decide_order, "Approved. Order {} was issued.", engine(), purchase_id, me(), True, note)
            if no.button("Reject", width="stretch"):
                attempt(workflow.decide_order, "Rejected.", engine(), purchase_id, me(), False, note)
        history(session, purchase_id)
