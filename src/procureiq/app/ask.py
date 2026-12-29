from datetime import date

import streamlit as st

from .. import ask, reports
from .common import engine
from .reading import encoder
from .reports import _bars, _months, _records, _table

EXAMPLES = ["How much did IT spend on furniture in March 2025?", "Top 5 suppliers in 2025", "How many invoices were sent twice?",
            "Which department has the most problems?", "How long does delivery take?", "Spending per month for Marketing"]
BARS = 15


@st.cache_resource(show_spinner="Loading the language model")
def _asker():
    return ask.Asker(encoder())


def page():
    st.title("Ask")
    st.write("Ask about orders, spending, problems and time taken. The figures come from the records, the same as on the Reports page.")
    orders, found = _records(reports.version(engine()))
    if orders.empty:
        st.info("No order has been placed yet.")
        return
    question = st.text_input("Your question", key="question", max_chars=300, placeholder=EXAMPLES[0])
    st.caption("For example:")
    with st.container(horizontal=True):
        for example in EXAMPLES:
            st.button(example, on_click=_use, args=(example,), type="tertiary")
    if not question.strip():
        return
    try:
        asked = _asker().understand(question, ask.Known.of(orders), date.today())
    except ask.NotUnderstood as problem:
        st.warning(str(problem))
        return
    result = ask.answer(asked, orders, found)
    st.subheader(result.text)
    st.caption("I understood: " + " · ".join(ask.explain(asked)) + ". If this is not what you meant, ask in other words.")
    rows = result.table
    if len(rows) < 2:
        return
    if (rows.value % 1 == 0).all():
        rows = rows.assign(value=rows.value.astype(int))
    title = {"PKR": "Value"}.get(result.unit, result.unit.capitalize())
    if asked.group == "month" and not asked.top:
        _months(rows.rename(columns={"name": "label"}), title, result.unit)
    else:
        if len(rows) > BARS:
            st.caption(f"The chart shows the first {BARS} of {len(rows)}.")
        _bars(rows.head(BARS), "value", title)
    _table(rows, {"name": (asked.group or "step").capitalize(), "value": title})


def _use(example):
    st.session_state["question"] = example
