import pandas as pd
import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import workflow
from ..models import QuotationLine, Quotation, RequestLine, RequestState, Requisition
from .common import attempt, engine, history, me, money, stage, supplier_names


@st.cache_data
def catalogue() -> dict[str, list[str]]:
    """Items bought before, by category."""
    with Session(engine()) as session:
        rows = session.execute(select(Requisition.category, QuotationLine.item).distinct().join(
            Quotation, Quotation.purchase_id == Requisition.purchase_id).join(
            QuotationLine, QuotationLine.quotation_id == Quotation.quotation_id)).all()
    return {c: sorted(i for k, i in rows if k == c) for c in sorted({k for k, _ in rows})}


def page():
    st.title("Requests")
    new, track = st.tabs(["Create or edit", "Follow a purchase"])
    with new:
        _edit()
    with track:
        _track()


def _drafts() -> dict[str, RequestState]:
    with Session(engine()) as session:
        return {s.purchase_id: s for s in session.scalars(select(RequestState).join(
            Requisition, Requisition.purchase_id == RequestState.purchase_id).where(
            RequestState.status == "draft", Requisition.requester_id == me()).order_by(RequestState.purchase_id.desc()))}


def _edit():
    drafts = _drafts()
    chosen = st.selectbox("Request", [None, *drafts], format_func=lambda p: f"{p}: {drafts[p].purpose}" if p else "New request")
    items, category, purpose = [], None, ""
    if chosen:
        with Session(engine()) as session:
            category, purpose = session.get(Requisition, chosen).category, drafts[chosen].purpose
            items = [(x.item, x.quantity) for x in session.scalars(
                select(RequestLine).where(RequestLine.purchase_id == chosen).order_by(RequestLine.line_no))]
    known = catalogue()
    key = f"{me()}-{chosen}-{st.session_state.get('saved', 0)}"
    category = st.selectbox("Category", list(known), index=list(known).index(category) if category else 0, key=f"category-{key}")
    purpose = st.text_input("What is it for?", purpose, max_chars=200, key=f"purpose-{key}")
    if any(name not in known[category] for name, _ in items):
        items = []
    st.caption("Items wanted. Click an empty row to add one.")
    table = st.data_editor(
        pd.DataFrame(items, columns=["Item", "Quantity"]).astype({"Item": "object", "Quantity": "Int64"}),
        num_rows="dynamic", hide_index=True, width="stretch", key=f"items-{key}-{category}",
        column_config={"Item": st.column_config.SelectboxColumn(options=known[category]),
                       "Quantity": st.column_config.NumberColumn(min_value=1, step=1)})
    wanted = rows_wanted(table)

    def save():
        purchase_id = workflow.save_request(engine(), me(), category, purpose, wanted, chosen)
        st.session_state["saved"] = st.session_state.get("saved", 0) + 1
        return purchase_id

    def submit():
        purchase_id = save()
        workflow.submit_request(engine(), purchase_id, me())
        return purchase_id

    left, right = st.columns(2)
    if left.button("Save draft", width="stretch"):
        attempt(save, "Saved {} as a draft.")
    if right.button("Submit", type="primary", width="stretch"):
        attempt(submit, "Submitted {}. Next, add quotations for it.")


def rows_wanted(table: pd.DataFrame) -> list[tuple[str | None, int | None]]:
    """Every row that has anything in it. Half-filled rows are kept, so that saving refuses them and none is lost."""
    return [(None if pd.isna(r.Item) else r.Item, None if pd.isna(r.Quantity) else int(r.Quantity))
            for r in table.itertuples() if not (pd.isna(r.Item) and pd.isna(r.Quantity))]


def _track():
    with Session(engine()) as session:
        states = {s.purchase_id: s for s in session.scalars(select(RequestState).order_by(RequestState.purchase_id.desc()))}
        rows = []
        for purchase_id, state in list(states.items())[:200]:
            purchase = session.get(Requisition, purchase_id)
            rows.append({"Purchase": purchase_id, "Purpose": state.purpose, "Requester": purchase.requester.name,
                         "Category": purchase.category, "Status": stage(purchase, state)})
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.info("No requests have been made here yet.")
        wanted = st.text_input("Show a purchase", placeholder="PUR-00001", help="Imported purchases work too.").strip().upper()
        if not wanted:
            return
        purchase = session.get(Requisition, wanted)
        if purchase is None:
            st.warning(f"There is no purchase {wanted}.")
            return
        names, state = supplier_names(session), states.get(wanted)
        st.subheader(f"{wanted}: {stage(purchase, state)}")
        st.write(f"{purchase.category} for {purchase.department}, requested by {purchase.requester.name} "
                 f"on {purchase.requisition_date:%d %b %Y}." + (f" {state.purpose}" if state else ""))
        records = [("Quotation" + (" (chosen)" if q.selected else ""), q.quotation_id, q.quotation_date, names[q.supplier_id], q.total)
                   for q in purchase.quotations]
        records += [("Purchase order", o.po_id, o.po_date, names[o.supplier_id], o.total) for o in purchase.purchase_orders]
        records += [("Approval", a.approval_id, a.approval_date, a.approver.name, a.amount_approved) for a in purchase.approvals]
        records += [("Goods receipt", g.grn_id, g.receipt_date, "", None) for g in purchase.goods_receipts]
        records += [("Invoice", f"{i.invoice_id} ({i.invoice_no})", i.invoice_date, names[i.supplier_id], i.total) for i in purchase.invoices]
        if records:
            st.dataframe([{"Record": a, "Number": b, "Date": c, "By": d, "Amount": "" if e is None else money(e)}
                          for a, b, c, d, e in records], hide_index=True, width="stretch")
        history(session, wanted)
