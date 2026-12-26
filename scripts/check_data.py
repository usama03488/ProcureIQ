"""Re-derives every exception from the records alone and compares with labels.csv.
Also serves as the rule-based baseline your model has to beat."""
import sys
from pathlib import Path
import pandas as pd
D = Path(sys.argv[1] if len(sys.argv) > 1 else "data") / "records"
R = lambda n, *d: pd.read_csv(D/f"{n}.csv", parse_dates=list(d))
req, quo = R("requisitions","requisition_date"), R("quotations","quotation_date"); po = R("purchase_orders","po_date"); pol = R("po_lines")
inv, il = R("invoices","invoice_date"), R("invoice_lines"); grn, gl = R("goods_receipts","receipt_date"), R("goods_receipt_lines")
ap, emp, lab = R("approvals","approval_date"), R("employees"), R("labels")
found = {p: set() for p in lab.purchase_id}
def hit(ids, name):
    for p in ids: found[p].add(name)
dup = inv[inv.duplicated(["po_id","total"], keep=False)]; hit(dup.purchase_id, "duplicate_invoice")
uniq = inv.drop_duplicates(["po_id","total"])
x = il.merge(inv[["invoice_id","purchase_id","po_id"]]).merge(pol[["po_id","item","unit_price"]], on=["po_id","item"], suffixes=("","_po"))
hit(x[(x.unit_price/x.unit_price_po-1).abs() > .02].purchase_id, "price_mismatch")
a = il.merge(uniq[["invoice_id","purchase_id"]]).groupby(["purchase_id","item"]).quantity.sum(); b = gl.merge(grn[["grn_id","purchase_id"]]).groupby(["purchase_id","item"]).quantity.sum()
none = set(inv.purchase_id) - set(grn.purchase_id); hit(none, "missing_goods_receipt")
c = pd.concat([a.rename("i"), b.rename("g")], axis=1).fillna(0).reset_index(); hit(c[(c.i > c.g) & ~c.purchase_id.isin(none)].purchase_id, "quantity_mismatch")
hit(inv[(inv.subtotal + inv.tax - inv.total).abs() > 1].purchase_id, "invoice_total_error")
m = inv.merge(po[["po_id","po_date"]]); hit(m[m.po_date > m.invoice_date].purchase_id, "po_after_invoice")
hit(set(po.purchase_id) - set(ap.purchase_id), "missing_approval")
z = ap.merge(po[["po_id","po_date","total"]]).merge(emp, left_on="approver_id", right_on="employee_id").merge(req[["purchase_id","requester_id"]])
hit(z[z.total > z.approval_limit].purchase_id, "approval_over_limit"); hit(z[z.approver_id == z.requester_id].purchase_id, "self_approval"); hit(z[z.approval_date > z.po_date].purchase_id, "late_approval")
lo = quo.groupby("purchase_id").total.min(); w = quo[quo.selected]; hit(w[(w.total > w.purchase_id.map(lo)) & w.selection_reason.isna()].purchase_id, "unjustified_supplier")
s = po.merge(req).merge(pol[["po_id","item"]]); j = s.merge(s, on=["supplier_id","requester_id","item"]); j = j[(j.po_id_x != j.po_id_y) & ((j.requisition_date_x-j.requisition_date_y).dt.days.abs() <= 7)]
for L in (1e5, 5e5, 2e6, 1e7): hit(j[(j.total_x <= L) & (j.total_y <= L) & (j.total_x + j.total_y > L)].purchase_id_x, "split_order")
lab["found"] = lab.purchase_id.map(lambda p: ",".join(sorted(found[p])) or "none")
bad = lab[lab.found != lab.exception_type]
print(lab.exception_type.value_counts().to_string()); print("\nlegit variations:\n", lab.legit_variation.value_counts().to_string()); print("\n", pd.crosstab(lab.exception_type, lab.split).to_string())
print(f"\n{len(lab)} purchases, {len(bad)} where the rules and labels disagree"); print(bad.head(15).to_string())
for t, l, k in ((po,pol,"po_id"),(quo,R("quotation_lines"),"quotation_id"),(inv,il,"invoice_id")):
    assert (l.groupby(k).amount.sum().reindex(t[k]).values == t.subtotal.values).all(); assert (l.quantity*l.unit_price == l.amount).all()
sys.exit(bool(len(bad)))
