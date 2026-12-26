"""Run every check over the database."""
from collections import defaultdict
from itertools import combinations

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..models import (Approval, ApprovalLimit, GoodsReceipt, Invoice, PurchaseOrder, Requisition)
from .rules import PURCHASE_RULES, Finding

SPLIT_WINDOW_DAYS = 7


def split_orders(purchases, limits):
    """Pairs of similar orders, days apart, that each fit under an approval limit but together exceed it."""
    groups = defaultdict(list)
    for p in purchases:
        for po in p.purchase_orders:
            groups[po.supplier_id, p.requester_id].append((p, po, {line.item for line in po.lines}))
    for orders in groups.values():
        for (p1, po1, items1), (p2, po2, items2) in combinations(orders, 2):
            if abs((p1.requisition_date - p2.requisition_date).days) > SPLIT_WINDOW_DAYS or not items1 & items2:
                continue
            limit = next((x for x in limits if max(po1.total, po2.total) <= x < po1.total + po2.total), None)
            if limit is None:
                continue
            for p, po, other in ((p1, po1, po2), (p2, po2, po1)):
                yield Finding(p.purchase_id, "split_order",
                              f"With {other.po_id}, the same requester and supplier total PKR "
                              f"{po1.total + po2.total:,}, above the PKR {limit:,} approval limit.",
                              (po.po_id, other.po_id))


def run_checks(engine) -> list[Finding]:
    R = Requisition
    query = select(R).order_by(R.purchase_id).options(
        selectinload(R.quotations),
        selectinload(R.approvals).selectinload(Approval.approver),
        selectinload(R.purchase_orders).selectinload(PurchaseOrder.lines),
        selectinload(R.goods_receipts).selectinload(GoodsReceipt.lines),
        selectinload(R.invoices).selectinload(Invoice.lines))
    with Session(engine) as session:
        purchases = session.scalars(query).all()
        limits = sorted(x for x in session.scalars(select(ApprovalLimit.approval_limit_pkr)) if x is not None)
        findings = [f for p in purchases for rule in PURCHASE_RULES for f in rule(p)]
        findings.extend(split_orders(purchases, limits))
    return findings
