"""Purchasing reports: what was ordered, what went wrong, and how long it took. Sums and counts only, no AI."""
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .checks import run_checks
from .models import Activity, Approval, GoodsReceipt, Invoice, PurchaseOrder, Quotation, Requisition, Supplier

PROBLEMS = {
    "split_order": "Order split to stay under a limit", "quantity_mismatch": "Invoiced more than received",
    "approval_over_limit": "Approved above the person's limit", "duplicate_invoice": "Invoice sent twice",
    "po_after_invoice": "Order dated after the invoice", "missing_goods_receipt": "Invoiced, but no goods recorded",
    "price_mismatch": "Invoiced at a different price", "missing_approval": "No approval", "late_approval": "Approved after ordering",
    "invoice_total_error": "Invoice does not add up", "self_approval": "Requester approved it",
    "unjustified_supplier": "Dearer supplier, no reason given"}
STEPS = {"Request to order": ("requested", "ordered"), "Order to goods received": ("ordered", "received"),
         "Goods received to invoice": ("received", "invoiced")}


def version(engine) -> tuple:
    """Changes whenever the records do, so that a saved report is not shown after new work."""
    with Session(engine) as session:
        return tuple(session.scalar(select(x)) for x in (
            func.max(Activity.id), *(func.count(t.__table__.primary_key.columns[0]) for t in (Requisition, PurchaseOrder, Approval, GoodsReceipt, Invoice))))


def orders(engine) -> pd.DataFrame:
    """One row for each purchase order. Values include tax."""
    first = lambda column, table: select(func.min(column)).where(table.po_id == PurchaseOrder.po_id).scalar_subquery()
    quoted = select(Quotation.purchase_id, func.min(Quotation.total).label("lowest"), func.count().label("quotations")).group_by(
        Quotation.purchase_id).subquery()
    query = select(
        PurchaseOrder.po_id, PurchaseOrder.purchase_id, PurchaseOrder.po_date.label("ordered"), PurchaseOrder.total,
        Requisition.requisition_date.label("requested"), Requisition.department, Requisition.category, Supplier.name.label("supplier"),
        Quotation.total.label("chosen"), quoted.c.lowest, quoted.c.quotations,
        first(GoodsReceipt.receipt_date, GoodsReceipt).label("received"), first(Invoice.invoice_date, Invoice).label("invoiced"),
    ).join(Requisition, Requisition.purchase_id == PurchaseOrder.purchase_id).join(
        Supplier, Supplier.supplier_id == PurchaseOrder.supplier_id).join(
        Quotation, Quotation.quotation_id == PurchaseOrder.quotation_id).join(
        quoted, quoted.c.purchase_id == PurchaseOrder.purchase_id).order_by(PurchaseOrder.po_id)
    with engine.connect() as connection:
        frame = pd.DataFrame(connection.execute(query).mappings().all(), columns=[c.key for c in query.selected_columns])
    for name in ("requested", "ordered", "received", "invoiced"):
        frame[name] = pd.to_datetime(frame[name])
    frame["above_lowest"] = frame.chosen - frame.lowest
    return frame


def problems(engine) -> pd.DataFrame:
    """One row for each finding of the control checks. extra is the value of an invoice that was sent twice."""
    found = run_checks(engine)
    with engine.connect() as connection:
        totals = dict(connection.execute(select(Invoice.invoice_id, Invoice.total)).all())
    return pd.DataFrame([dict(purchase_id=f.purchase_id, problem=PROBLEMS[f.rule], details=f.message, records=", ".join(f.records),
                              extra=totals[f.records[0]] if f.rule == "duplicate_invoice" else 0) for f in found],
                        columns=["purchase_id", "problem", "details", "records", "extra"])


def choose(frame: pd.DataFrame, start=None, end=None, department=None, category=None) -> pd.DataFrame:
    """Only the orders placed from start to end, both included."""
    keep = pd.Series(True, frame.index)
    if start is not None:
        keep &= frame.ordered >= pd.Timestamp(start)
    if end is not None:
        keep &= frame.ordered <= pd.Timestamp(end)
    if department is not None:
        keep &= frame.department == department
    if category is not None:
        keep &= frame.category == category
    return frame[keep]


def summary(chosen: pd.DataFrame, found: pd.DataFrame) -> dict:
    found = found[found.purchase_id.isin(chosen.purchase_id)]
    return dict(value=int(chosen.total.sum()), orders=len(chosen), with_problem=found.purchase_id.nunique(),
                above_lowest=int(chosen.above_lowest.sum()), sent_twice=int(found.extra.sum()))


def by_month(chosen: pd.DataFrame) -> pd.DataFrame:
    """Value of the orders in each month. A month without orders is shown as zero."""
    months = chosen.groupby(chosen.ordered.dt.to_period("M")).total.agg(["sum", "count"])
    if len(months):
        months = months.reindex(pd.period_range(months.index.min(), months.index.max(), freq="M"), fill_value=0)
    return pd.DataFrame({"month": months.index.to_timestamp() if len(months) else [], "value": months["sum"].to_numpy(), "orders": months["count"].to_numpy()})


def by_group(chosen: pd.DataFrame, column: str) -> pd.DataFrame:
    """Value of the orders for each department, category or supplier, largest first."""
    groups = chosen.groupby(column).total.agg(value="sum", orders="count").sort_values("value", ascending=False)
    return groups.rename_axis("name").reset_index()


def by_problem(chosen: pd.DataFrame, found: pd.DataFrame) -> pd.DataFrame:
    """Purchases with each kind of problem. One purchase can have several kinds."""
    found = found[found.purchase_id.isin(chosen.purchase_id)]
    return found.groupby("problem").purchase_id.nunique().sort_values(ascending=False).rename("purchases").rename_axis("name").reset_index()


def not_lowest(chosen: pd.DataFrame) -> pd.DataFrame:
    """Orders that did not go to the lowest quotation, largest difference first."""
    return chosen[chosen.above_lowest > 0].sort_values("above_lowest", ascending=False)


def waiting_days(chosen: pd.DataFrame) -> pd.DataFrame:
    """The usual (median) number of days for each step, for each department."""
    days = pd.DataFrame({step: (chosen[end] - chosen[start]).dt.days for step, (start, end) in STEPS.items()})
    table = days.groupby(chosen.department).median()
    table.loc["All departments"] = days.median()
    return table
