"""Things every page uses."""
import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Activity, Employee, Requisition, RequestState, Supplier
from ..workflow import WorkflowError
from .setup import ready_engine

STAGES = {"draft": "Draft", "quoting": "Collecting quotations", "awaiting_approval": "Awaiting approval",
          "rejected": "Rejected", "ordered": "Ordered"}


@st.cache_resource(show_spinner="Opening the database")
def engine():
    return ready_engine()


def me() -> str:
    return st.session_state["person"]


def money(amount) -> str:
    return f"PKR {amount:,}"


def attempt(action, success: str, *args, **kwargs) -> None:
    """Run a workflow step. Show its message if it is refused, or refresh the page if it worked."""
    try:
        result = action(*args, **kwargs)
    except WorkflowError as problem:
        st.error(str(problem))
    else:
        st.session_state["message"] = success.format(result)
        st.rerun()


def with_status(status: str) -> dict[str, str]:
    """Purchases made in the application that are at this step, newest first: id to label."""
    with Session(engine()) as session:
        rows = session.execute(select(RequestState, Employee.name).join(
            Requisition, Requisition.purchase_id == RequestState.purchase_id).join(
            Employee, Employee.employee_id == Requisition.requester_id).where(
            RequestState.status == status).order_by(RequestState.purchase_id.desc()))
        return {state.purchase_id: f"{state.purchase_id}: {state.purpose[:60]} ({name})" for state, name in rows}


def stage(purchase: Requisition, state: RequestState | None) -> str:
    if state and state.status != "ordered":
        return STAGES[state.status]
    if purchase.invoices:
        return "Invoiced"
    return "Goods received" if purchase.goods_receipts else "Ordered"


def supplier_names(session) -> dict[str, str]:
    return {s.supplier_id: s.name for s in session.scalars(select(Supplier))}


def history(session, purchase_id: str) -> None:
    names = {e.employee_id: e.name for e in session.scalars(select(Employee))}
    rows = [{"When": a.at, "Who": names[a.employee_id], "What": a.action, "Note": a.note or ""} for a in session.scalars(
        select(Activity).where(Activity.purchase_id == purchase_id).order_by(Activity.id))]
    if rows:
        st.subheader("History")
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config={"When": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm")})
