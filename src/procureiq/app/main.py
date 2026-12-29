import streamlit as st
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Employee
from . import approvals, ask, goods, invoices, quotations, reports, requests
from .common import engine
from .reading import reader
from .setup import ready_models, wanted_models

NAME = "ProcureIQ AI"


@st.cache_resource(show_spinner="Getting the trained models. This only happens when they change, and can take a few minutes.")
def _models(wanted):
    """Runs again when wanted changes, which is when an update of the application names a newer release."""
    if ready_models(wanted=wanted):
        reader.clear()  # it still has the old models in memory


def run():
    st.set_page_config(page_title=NAME, page_icon=":material/receipt_long:", layout="wide")
    pages = st.navigation([
        st.Page(requests.page, title="Requests", icon=":material/edit_note:", url_path="requests", default=True),
        st.Page(quotations.page, title="Quotations", icon=":material/compare_arrows:", url_path="quotations"),
        st.Page(approvals.page, title="Approvals", icon=":material/task_alt:", url_path="approvals"),
        st.Page(goods.page, title="Goods received", icon=":material/inventory_2:", url_path="goods"),
        st.Page(invoices.page, title="Invoices", icon=":material/receipt_long:", url_path="invoices"),
        st.Page(reports.page, title="Reports", icon=":material/bar_chart:", url_path="reports"),
        st.Page(ask.page, title="Ask", icon=":material/forum:", url_path="ask")])
    with Session(engine()) as session:
        people = {p.employee_id: p for p in session.scalars(select(Employee).order_by(Employee.name))}
    if not people:
        st.error("The database is empty. Load the records first: procureiq import")
        st.stop()
    with st.sidebar:
        st.header(NAME)
        person = people[st.selectbox("You are", list(people), key="person", format_func=lambda k: (
            f"{people[k].name}, {people[k].role} ({people[k].department})"))]
        limit = person.approval_limit
        st.caption(f"Can approve up to PKR {limit:,}." if limit else "Cannot approve orders.")
        st.caption("Demo with made-up data. Do not upload real documents: anyone here can act as any person.")
    # Always present, so that the page below keeps its state when a message goes away.
    place = st.container()
    if message := st.session_state.pop("message", None):
        place.success(message)
    if pages.title in ("Quotations", "Invoices", "Ask"):
        _models(wanted_models())
    pages.run()
