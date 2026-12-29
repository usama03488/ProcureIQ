import altair as alt
import pandas as pd
import streamlit as st

from .. import reports
from .common import engine, money

TOP = 10
ALL = "All"


@st.cache_data(show_spinner="Working out the reports", max_entries=1)
def _records(version):
    """Kept until version changes, which is when somebody records something new."""
    return reports.orders(engine()), reports.problems(engine())


def page():
    st.title("Reports")
    everything, found = _records(reports.version(engine()))
    if everything.empty:
        st.info("No order has been placed yet.")
        return
    first, last = everything.ordered.min().date(), everything.ordered.max().date()
    a, b, c = st.columns(3)
    period = a.date_input("Orders placed between", (first, last), min_value=first, max_value=last, format="DD/MM/YYYY")
    department = b.selectbox("Department", [ALL, *sorted(everything.department.unique())])
    category = c.selectbox("Category", [ALL, *sorted(everything.category.unique())])
    if len(period) < 2:
        st.info("Choose the last day too.")
        return
    chosen = reports.choose(everything, *period, None if department == ALL else department, None if category == ALL else category)
    if chosen.empty:
        st.info("No order matches this choice.")
        return
    totals = reports.summary(chosen, found)
    a, b, c, d = st.columns(4)
    a.metric("Ordered (PKR)", _short(totals["value"]))
    b.metric("Orders", f"{totals['orders']:,}")
    c.metric("Purchases with a problem", f"{totals['with_problem']:,} ({totals['with_problem'] / totals['orders']:.0%})")
    d.metric("Above lowest quotes (PKR)", _short(totals["above_lowest"]),
             help="What was ordered, less what it would have cost from the lowest quotation each time. A dearer supplier can be the right choice.")
    st.caption("Values are in PKR and include tax.")
    spending, problems, quotations, time = st.tabs(["Spending", "Problems", "Quotations", "Time taken"])
    with spending:
        _spending(chosen)
    with problems:
        _problems(chosen, found, totals)
    with quotations:
        _quotations(chosen)
    with time:
        _time(chosen)


def _spending(chosen):
    st.subheader("Orders by month")
    months = reports.by_month(chosen)
    _months(months.assign(label=months.month.dt.strftime("%b %Y")), "Value", "PKR")
    _table(months.assign(month=months.month.dt.strftime("%b %Y")), {"month": "Month", "value": "Value", "orders": "Orders"})
    left, right = st.columns(2)
    for place, column in ((left, "category"), (right, "department")):
        with place:
            st.subheader(f"By {column}")
            groups = reports.by_group(chosen, column)
            _bars(groups, "value", "Value")
            _table(groups, {"name": column.capitalize(), "value": "Value", "orders": "Orders"})
    suppliers = reports.by_group(chosen, "supplier")
    st.subheader(f"Largest suppliers ({TOP} of {len(suppliers)})" if len(suppliers) > TOP else "Suppliers")
    _bars(suppliers.head(TOP), "value", "Value")
    _table(suppliers, {"name": "Supplier", "value": "Value", "orders": "Orders"})


def _problems(chosen, found, totals):
    st.caption("From the control checks. Each one is a reason to look, not proof that somebody did wrong.")
    counts = reports.by_problem(chosen, found)
    if counts.empty:
        st.success("No problem was found in these purchases.")
        return
    if totals["sent_twice"]:
        st.warning(f"Invoices that look like repeats add up to {money(totals['sent_twice'])}. Check them before paying.")
    st.subheader("Purchases with each problem")
    _bars(counts, "purchases", "Purchases")
    st.subheader("The purchases")
    kind = st.selectbox("Problem", [ALL, *counts.name])
    rows = found.merge(chosen[["purchase_id", "department", "supplier", "total"]], on="purchase_id")
    rows = rows if kind == ALL else rows[rows.problem == kind]
    rows = rows[["purchase_id", "problem", "details", "department", "supplier", "total", "records"]].rename(columns={
        "purchase_id": "Purchase", "problem": "Problem", "details": "Details", "department": "Department", "supplier": "Supplier",
        "total": "Order value", "records": "Records"})
    st.dataframe(rows, hide_index=True, width="stretch", column_config={"Order value": st.column_config.NumberColumn(format="localized")})
    st.download_button("Download this list", rows.to_csv(index=False).encode("utf-8-sig"), "problems.csv", "text/csv")


def _quotations(chosen):
    dearer = reports.not_lowest(chosen)
    if dearer.empty:
        st.success("Every order went to the lowest quotation.")
        return
    st.write(f"**{len(dearer):,} of {len(chosen):,} orders** did not go to the lowest quotation.")
    st.subheader("Extra cost by supplier chosen")
    groups = dearer.groupby("supplier").above_lowest.agg(value="sum", orders="count").sort_values("value", ascending=False).rename_axis("name").reset_index()
    _bars(groups.head(TOP), "value", "Extra cost")
    _table(groups, {"name": "Supplier", "value": "Extra cost", "orders": "Orders"})
    st.subheader("The orders")
    st.dataframe(dearer[["po_id", "purchase_id", "supplier", "department", "chosen", "lowest", "above_lowest"]].rename(columns={
        "po_id": "Order", "purchase_id": "Purchase", "supplier": "Supplier", "department": "Department", "chosen": "Ordered at",
        "lowest": "Lowest quotation", "above_lowest": "Difference"}), hide_index=True, width="stretch",
        column_config={k: st.column_config.NumberColumn(format="localized") for k in ("Ordered at", "Lowest quotation", "Difference")})


def _time(chosen):
    st.write("The usual number of days for each step. Half of the purchases were quicker, and half were slower.")
    st.dataframe(reports.waiting_days(chosen).rename_axis("Department"), width="stretch",
                 column_config={step: st.column_config.NumberColumn(format="%.0f days") for step in reports.STEPS})
    st.caption("A step that has not happened yet is left out.")


def _short(value) -> str:
    """1,234 or 1.23 million, so that it fits in a tile."""
    for size, name in ((10**9, "billion"), (10**6, "million")):
        if abs(value) >= size:
            return f"{value / size:,.2f} {name}"
    return f"{value:,}"


def _colours():
    dark = st.context.theme.type == "dark"
    return ("#338ced", "#9c9c9c") if dark else ("#257de0", "#666666")  # bars, text


def _bars(rows, column, title):
    """Lying bars, largest first, with the value at the end of each."""
    bar, text = _colours()
    rows = rows.assign(shown=[_short(v) if column == "value" else f"{v:,}" for v in rows[column]])
    base = alt.Chart(rows).encode(
        y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
        x=alt.X(f"{column}:Q", axis=None, scale=alt.Scale(domain=[0, float(rows[column].max()) * 1.25 or 1])),
        tooltip=[alt.Tooltip("name:N", title="Name"), alt.Tooltip(f"{column}:Q", title=title, format=","),
                 *([alt.Tooltip("orders:Q", title="Orders", format=",")] if "orders" in rows else [])])
    st.altair_chart(base.mark_bar(size=18, cornerRadiusEnd=4, color=bar) + base.mark_text(align="left", dx=6, color=text).encode(text="shown:N"),
                    height=30 * len(rows) + 20)


def _months(rows, title, unit):
    """Standing bars, in order of time."""
    bar, _ = _colours()
    chart = alt.Chart(rows).mark_bar(size=24, cornerRadiusEnd=4, color=bar).encode(
        x=alt.X("label:O", sort=None, title=None, axis=alt.Axis(labelAngle=0, ticks=False, labelOverlap=True)),
        y=alt.Y("value:Q", title=unit, axis=alt.Axis(format="~s", tickCount=5)),
        tooltip=[alt.Tooltip("label:N", title="Month"), alt.Tooltip("value:Q", title=title, format=","),
                 *([alt.Tooltip("orders:Q", title="Orders", format=",")] if "orders" in rows else [])])
    st.altair_chart(chart, height=280)


def _table(rows, names):
    with st.expander("Show as a table"):
        st.dataframe(rows[list(names)].rename(columns=names), hide_index=True, width="stretch",
                     column_config={name: st.column_config.NumberColumn(format="localized") for name in names.values() if pd.api.types.is_numeric_dtype(rows[next(k for k in names if names[k] == name)])})
