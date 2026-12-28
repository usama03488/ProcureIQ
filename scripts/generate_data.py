"""ProcureIQ synthetic data generator.

Creates linked purchases (requisition, 3 quotations, approval, purchase order,
goods receipt, invoice) with planted control failures, plus labelled document images.
Everything is invented: companies, people, prices and approval limits.

Usage: python generate_data.py --purchases 5000 --image-purchases 300 --seed 42 --out data
Needs: pip install pandas numpy pillow
"""
import argparse, json, math, random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TAX = 0.18            # simplified flat sales tax
ROLES = [("Supervisor", 100_000), ("Department Manager", 500_000),
         ("Head of Department", 2_000_000), ("CFO", 10_000_000), ("CEO", 10**12)]
DEPTS = ["Operations", "IT", "Administration", "Maintenance", "Marketing"]
CATALOGUE = {
 "IT equipment": [("Laptop 14 inch", 185000), ("LED monitor 24 inch", 42000), ("Wireless keyboard", 4500), ("Network switch 24 port", 68000), ("UPS 1500VA", 39000), ("External drive 2TB", 21000)],
 "Office supplies": [("A4 paper ream", 1450), ("Printer toner", 13500), ("Box file", 420), ("Whiteboard marker pack", 650), ("Stapler heavy duty", 2100), ("Ring binder", 580)],
 "Furniture": [("Office chair", 27500), ("Work desk 5 ft", 46000), ("Filing cabinet", 38500), ("Visitor chair", 14500), ("Meeting table", 98000), ("Bookshelf", 24000)],
 "Electrical": [("LED panel light", 3200), ("Copper cable 90m coil", 29500), ("Circuit breaker 32A", 2600), ("Distribution board", 34000), ("Ceiling fan", 11800), ("Extension reel", 6400)],
 "Safety gear": [("Safety helmet", 1650), ("Safety shoes pair", 7800), ("Reflective vest", 950), ("Fire extinguisher 6kg", 14200), ("First aid kit", 5600), ("Safety gloves pair", 720)],
 "Machinery parts": [("Ball bearing 6205", 1850), ("V belt B52", 1400), ("Hydraulic pump", 145000), ("Electric motor 5HP", 92000), ("Oil seal", 480), ("Gear box small", 118000)],
 "Packaging": [("Corrugated carton", 165), ("Stretch film roll", 1950), ("Packing tape roll", 310), ("Wooden pallet", 3400), ("Bubble wrap roll", 5200), ("Label roll", 890)],
 "Printing": [("Brochure A4", 95), ("Business card box", 1800), ("Roll-up banner", 9800), ("Annual planner", 1250), ("Letterhead ream", 4200), ("Poster A2", 380)]}
A = ["Zarvin","Noorex","Kelmora","Tashvo","Rimzan","Ordaq","Falkisar","Miravon","Shendoor","Qalbez","Varnika","Jazmek","Lorqan","Barzeen","Hamroz","Dilvora"]
B = ["Traders","Supplies","Enterprises","Industries","Solutions","Associates"]
CITIES = ["Lahore","Karachi","Islamabad","Faisalabad","Multan","Sialkot"]
FIRST = ["Ayesha","Bilal","Hina","Usman","Sana","Hamza","Zara","Omar","Nida","Faisal","Maryam","Asad","Rabia","Kashif","Iqra","Tariq"]
LAST = ["Ahmed","Khan","Malik","Raza","Butt","Siddiqui","Qureshi","Sheikh","Mirza","Javed"]
REASONS = ["Shorter delivery time needed for site work","Lowest bidder could not meet the specification","Longer warranty offered","Lowest bidder had late deliveries last year"]
ERRORS = ["duplicate_invoice","price_mismatch","quantity_mismatch","missing_goods_receipt","invoice_total_error",
          "po_after_invoice","missing_approval","approval_over_limit","self_approval","late_approval","unjustified_supplier"]

def totals(lines):
    sub = sum(q * p for _, q, p in lines)
    tax = round(sub * TAX)
    return sub, tax, sub + tax

class Gen:
    def __init__(s, seed):
        s.r = random.Random(seed); s.t = defaultdict(list); s.n = defaultdict(int); s.recent = defaultdict(list)
        s.masters()
    def id(s, k):
        s.n[k] += 1; return f"{k}-{s.n[k]:05d}"
    def masters(s):
        r = s.r; names = [f"{a} {b}" for a in A for b in B]; r.shuffle(names); s.sup = defaultdict(list)
        for c in CATALOGUE:
            for _ in range(6):
                sid = s.id("SUP"); d = dict(supplier_id=sid, name=names.pop(), category=c, city=r.choice(CITIES),
                    tax_no=f"DEMO-{r.randint(10000,99999)}", layout=r.randint(0, 5), inv_seq=r.randint(100, 9000), prefix=r.choice(["INV-","SI/","","BILL-","2025-"]))
                s.sup[c].append(d)
        full = [f"{a} {b}" for a in FIRST for b in LAST]; r.shuffle(full); s.emp = []
        def add(role, dept, lim): s.emp.append(dict(employee_id=s.id("EMP"), name=full.pop(), department=dept, role=role, approval_limit=lim))
        for d in DEPTS:
            for _ in range(8): add("Officer", d, 0)
            for _ in range(2): add(*("Supervisor", d, ROLES[0][1]))
            for _ in range(2): add("Department Manager", d, ROLES[1][1])
            add("Head of Department", d, ROLES[2][1])
        add("CFO", "Finance", ROLES[3][1]); add("CEO", "Executive", ROLES[4][1])
    def approver(s, dept, total, avoid, level=0):
        need = next(i for i, (_, l) in enumerate(ROLES) if l >= total) + level
        role = ROLES[max(0, min(need, 4))][0]
        c = [e for e in s.emp if e["role"] == role and e["department"] in (dept, "Finance", "Executive") and e["employee_id"] != avoid]
        return s.r.choice(c) if c else s.approver(dept, total, avoid, level + 1)
    def lines(s, cat, target):
        r = s.r; k = r.randint(1, 4); out = []
        for name, p in r.sample(CATALOGUE[cat], k):
            out.append((name, max(1, round(target / k / p * r.uniform(.6, 1.4)))))
        return out
    def splitlike(s, sup, req, d, total, items):
        """Would this look like a split order next to an earlier one?"""
        for d2, t2, i2 in s.recent[(sup, req)]:
            if abs((d - d2).days) <= 7 and i2 & items:
                for _, lim in ROLES[:-1]:
                    if max(t2, total) <= lim < t2 + total: return True
        return False
    def purchase(s, err=None, forced=None):
        r = s.r; f = forced or {}
        cat = f.get("cat") or r.choice(list(CATALOGUE)); dept = f.get("dept") or r.choice(DEPTS)
        for attempt in range(200):
            total_target = f.get("target") or math.exp(r.uniform(math.log(15_000), math.log(6_000_000)))
            if err == "approval_over_limit": total_target = max(total_target, 200_000)
            want = f.get("lines") or s.lines(cat, total_target / (1 + TAX))
            partial = err is None and not f and r.random() < .12 and all(q >= 5 for _, q in want)
            base = dict(CATALOGUE[cat]); sups = r.sample(s.sup[cat], 3)
            if f.get("sup"):
                sups = [f["sup"]] + [x for x in r.sample(s.sup[cat], 3) if x is not f["sup"]][:2]
            quotes = []
            for i, x in enumerate(sups):
                m = r.uniform(.93, 1.18) if not f.get("sup") else (r.uniform(.93, .98) if i == 0 else r.uniform(1.0, 1.18))
                ln = [(n, q, max(1, round(base[n] * m * r.uniform(.98, 1.02)))) for n, q in want]
                quotes.append((x, ln, totals(ln)))
            order = sorted(quotes, key=lambda z: z[2][2])
            if order[1][2][2] < order[0][2][2] * 1.01: continue
            reason = ""
            if err == "unjustified_supplier": win = order[r.randint(1, 2)]
            elif err is None and not f and r.random() < .1: win = order[1]; reason = r.choice(REASONS)
            else: win = order[0]
            sup, pl, (sub, tax, tot) = win
            if err == "approval_over_limit" and tot <= ROLES[0][1]: continue
            staff = [e for e in s.emp if e["department"] == dept]
            if err == "self_approval":
                c = [e for e in s.emp if e["approval_limit"] >= tot and e["role"] not in ("CEO",)]
                if not c: continue
                req = r.choice(c); dept = req["department"]
            elif f.get("req"): req = f["req"]
            else:
                req = r.choice([e for e in staff if e["role"] == "Officer"] if r.random() < .8 else staff)
            d0 = f.get("date") or date(2025, 1, 2) + timedelta(days=r.randint(0, 330))
            items = {n for n, _, _ in pl}
            if f.get("split") or not s.splitlike(sup["supplier_id"], req["employee_id"], d0, tot, items): break
        else: raise RuntimeError("could not place purchase")
        s.recent[(sup["supplier_id"], req["employee_id"])].append((d0, tot, items))
        pid = s.id("PUR"); day = lambda d, a, b: d + timedelta(days=r.randint(a, b))
        s.t["requisitions"].append(dict(purchase_id=pid, requisition_date=d0, department=dept, category=cat, requester_id=req["employee_id"]))
        r.shuffle(quotes); qids = {}
        for x, ln, (a, b, c) in quotes:
            q = s.id("QUO"); qids[x["supplier_id"]] = q
            s.t["quotations"].append(dict(quotation_id=q, purchase_id=pid, supplier_id=x["supplier_id"], quotation_date=day(d0, 1, 4), delivery_days=r.randint(3, 30),
                payment_terms=r.choice(["Net 15","Net 30","Net 45","Advance 50%"]), subtotal=a, tax=b, total=c, selected=x is sup, selection_reason=reason if x is sup else ""))
            s.put("quotation_lines", "quotation_id", q, ln)
        ap = day(d0, 5, 8); po_d = day(ap, 0, 3)
        if err == "late_approval": po_d = day(d0, 5, 8); ap = day(po_d, 1, 10)
        if err == "self_approval": who = req
        else:
            lvl = -1 if err == "approval_over_limit" else (1 if r.random() < .1 else 0)
            who = s.approver(dept, tot, req["employee_id"], lvl)
            if err == "approval_over_limit" and who["approval_limit"] >= tot: raise RuntimeError("bad approver")
        po = s.id("PO")
        if err != "missing_approval":
            s.t["approvals"].append(dict(approval_id=s.id("APR"), purchase_id=pid, po_id=po, approver_id=who["employee_id"], approval_date=ap, amount_approved=tot))
        gr_d = day(po_d, 3, 20); inv_d = day(gr_d, 0, 7)
        if err == "po_after_invoice":
            inv_d = day(gr_d, 0, 3); po_d = day(inv_d, 1, 12); ap = po_d - timedelta(days=r.randint(0, 2))
            s.t["approvals"][-1]["approval_date"] = ap
        s.t["purchase_orders"].append(dict(po_id=po, purchase_id=pid, supplier_id=sup["supplier_id"], quotation_id=qids[sup["supplier_id"]], po_date=po_d, subtotal=sub, tax=tax, total=tot))
        s.put("po_lines", "po_id", po, pl)
        if partial:
            a = [(n, math.ceil(q * .6), p) for n, q, p in pl]; b = [(n, q - z[1], p) for (n, q, p), z in zip(pl, a)]
            d2 = day(gr_d, 4, 12); drops = [(a, gr_d, day(gr_d, 0, 3)), (b, d2, day(d2, 0, 5))]
        else: drops = [(pl, gr_d, inv_d)]
        for ln, g, i in drops:
            got = ln
            if err == "quantity_mismatch":
                k = r.randrange(len(ln)); n, q, p = ln[k]; ln = list(ln)
                short = max(1, round(q * r.uniform(.05, .4)))
                if q > short: got = ln[:k] + [(n, q - short, p)] + ln[k+1:]
                else: ln = ln[:k] + [(n, q + short, p)] + ln[k+1:]
            if err != "missing_goods_receipt":
                gid = s.id("GRN"); s.t["goods_receipts"].append(dict(grn_id=gid, purchase_id=pid, po_id=po, receipt_date=g, received_by=r.choice([e for e in s.emp if e["role"] == "Officer"])["employee_id"]))
                for n, q, _ in got: s.t["goods_receipt_lines"].append(dict(grn_id=gid, item=n, quantity=q))
            if err == "price_mismatch":
                k = r.randrange(len(ln)); n, q, p = ln[k]; ln = ln[:k] + [(n, q, max(p + 2, math.ceil(p * r.uniform(1.05, 1.25))))] + ln[k+1:]
            elif err is None and r.random() < .1:   # harmless rounding, inside a 1% tolerance
                ln = [(n, q, p + r.choice([-1, 1]) * r.randint(1, max(1, int(p * .008))) if p >= 200 else p) for n, q, p in ln]
            sb, tx, tt = totals(ln)
            if err == "invoice_total_error": tt += r.choice([1, 1, -1]) * max(100, round(tt * r.uniform(.01, .09)))
            sup["inv_seq"] += r.randint(1, 9); no = f"{sup['prefix']}{sup['inv_seq']}"
            s.invoice(pid, po, sup, no, i, ln, sb, tx, tt)
            if err == "duplicate_invoice":
                no2 = r.choice([no, no + "A", no + "-R", no.replace("-", "").replace("/", "") if ("-" in no or "/" in no) else no + "/1"])
                s.invoice(pid, po, sup, no2, day(i, 2, 40), ln, sb, tx, tt)
        s.t["labels"].append(dict(purchase_id=pid, has_exception=bool(err or f.get("split")), exception_type="split_order" if f.get("split") else (err or "none"), group_id=f.get("group", pid),
            legit_variation="partial_delivery" if partial else ("justified_higher_quote" if reason else ("repeat_order" if f and not f.get("split") else "none"))))
        return pid
    def put(s, t, key, k, ln):
        for i, (n, q, p) in enumerate(ln, 1): s.t[t].append({key: k, "line_no": i, "item": n, "quantity": q, "unit_price": p, "amount": q * p})
    def invoice(s, pid, po, sup, no, d, ln, a, b, c):
        k = s.id("DOC"); s.t["invoices"].append(dict(invoice_id=k, purchase_id=pid, po_id=po, supplier_id=sup["supplier_id"], invoice_no=no, invoice_date=d, subtotal=a, tax=b, total=c))
        s.put("invoice_lines", "invoice_id", k, ln)
    def cluster(s, split):
        """2-3 orders for the same goods, days apart. split=True: together they pass an approval limit."""
        r = s.r; k = r.choice([2, 2, 3]); lim = r.choice([100_000, 500_000, 2_000_000])
        cat = r.choice([c for c, v in CATALOGUE.items() if min(p for _, p in v) < lim * .04]); dept = r.choice(DEPTS); g = s.id("GRP"); sup = r.choice(s.sup[cat])
        req = r.choice([e for e in s.emp if e["department"] == dept and e["role"] == "Officer"])
        share = r.uniform(.72, .9) if split else r.uniform(.29, .31)
        opts = [(n, p) for n, p in CATALOGUE[cat] if p < lim * .04]; n, p = r.choice(opts); d = date(2025, 1, 5) + timedelta(days=r.randint(0, 320))
        for i in range(k):
            q = max(1, round(lim * share * r.uniform(.93, 1.03) / (p * .955 * (1 + TAX))))
            s.purchase(None, dict(cat=cat, dept=dept, sup=sup, req=req, date=d + timedelta(days=i * r.randint(1, 2)), lines=[(n, q)], group=g, split=split))
        return k

def build(n, seed):
    s = Gen(seed); r = s.r; plan = []
    for e in ERRORS: plan += [e] * round(n * .025)
    plan += ["SPLIT"] * round(n * .01) + ["REPEAT"] * round(n * .01)
    est = sum(2.33 if p in ("SPLIT", "REPEAT") else 1 for p in plan); plan += [None] * max(0, round(n - est)); r.shuffle(plan)
    for p in plan:
        if p in ("SPLIT", "REPEAT"): s.cluster(p == "SPLIT")
        else: s.purchase(p)
    lab = pd.DataFrame(s.t["labels"]); groups = sorted(lab.group_id.unique()); r.shuffle(groups); m = len(groups)
    sp = {g: "train" if i < .7 * m else "validation" if i < .85 * m else "test" for i, g in enumerate(groups)}
    lab["split"] = lab.group_id.map(sp); s.t["labels"] = lab
    s.t["suppliers"] = [{k: x[k] for k in ("supplier_id", "name", "category", "city", "tax_no")} for c in s.sup.values() for x in c]
    s.t["employees"] = s.emp; s.t["doa_matrix"] = [dict(role=a, approval_limit_pkr=b if b < 10**12 else "") for a, b in ROLES]
    return s

# ---------------------------------------------------------------- document images
FONT_SETS = None
def fonts():
    global FONT_SETS
    if FONT_SETS is None:
        import subprocess
        pairs = [("LiberationSans-Regular", "LiberationSans-Bold"), ("LiberationSerif-Regular", "LiberationSerif-Bold"), ("DejaVuSans", "DejaVuSans-Bold"), ("LiberationMono-Regular", "LiberationMono-Bold")]
        found = {p.stem: str(p) for root in ("/usr/share/fonts", "C:/Windows/Fonts", "/System/Library/Fonts", "/Library/Fonts") if Path(root).exists() for p in Path(root).rglob("*.ttf")}
        FONT_SETS = [(found[a], found[b]) for a, b in pairs if a in found and b in found] or \
                    [(found[a], found[b]) for a, b in [("arial", "arialbd"), ("times", "timesbd"), ("Arial", "Arial Bold")] if a in found and b in found]
        if not FONT_SETS: raise SystemExit("No fonts found. On Colab run: apt-get install fonts-liberation fonts-dejavu")
    return FONT_SETS
STYLES = [dict(c=(30,30,30), fill=None, hdr="left", dt="%d/%m/%Y", no="Invoice No", tot="Grand Total", grid=1), dict(c=(24,84,120), fill=(24,84,120), hdr="right", dt="%d %b %Y", no="Invoice #", tot="Total Payable", grid=0),
          dict(c=(110,40,40), fill=(236,224,220), hdr="center", dt="%d-%m-%Y", no="Bill No", tot="Net Amount", grid=1), dict(c=(35,95,60), fill=(35,95,60), hdr="left", dt="%B %d, %Y", no="Inv. Number", tot="Total Amount", grid=0),
          dict(c=(60,60,60), fill=(228,228,228), hdr="right", dt="%Y-%m-%d", no="Document No", tot="Amount Due", grid=1), dict(c=(85,60,120), fill=None, hdr="center", dt="%d.%m.%Y", no="Ref No", tot="TOTAL (PKR)", grid=0)]
W, H = 900, 1200
def render(kind, party, number, d, ln, sums, rel, layout, r):
    st = STYLES[layout]; fs = fonts(); reg, bold = fs[layout % len(fs)]; F = lambda z, b=False: ImageFont.truetype(bold if b else reg, z)
    im = Image.new("RGB", (W, H), "white"); g = ImageDraw.Draw(im); box = {}
    def txt(x, y, t, f, key=None, fill=(25, 25, 25), anchor="la", val=None):
        g.text((x, y), t, font=f, fill=fill, anchor=anchor)
        if key: box[key] = dict(text=t, value=val if val is not None else t, bbox=list(map(float, g.textbbox((x, y), t, font=f, anchor=anchor))))
    jx, jy = r.randint(-8, 8), r.randint(-8, 12); L, R = 60 + jx, W - 60 + jx; y = 60 + jy
    title = {"invoice": "SALES INVOICE", "quotation": "QUOTATION", "purchase_order": "PURCHASE ORDER"}[kind]
    ax, an = {"left": (L, "la"), "right": (R, "ra"), "center": ((L+R)//2, "ma")}[st["hdr"]]
    issuer = party if kind != "purchase_order" else dict(name="Sample Buyer Company", city="Lahore", tax_no="DEMO-00001")
    txt(ax, y, issuer["name"], F(30, True), "supplier_name" if kind != "purchase_order" else "buyer_name", st["c"], an)
    txt(ax, y+42, f"{issuer['city']}, Pakistan   Tax No: {issuer['tax_no']}", F(15), None, (80,80,80), an)
    tx, ta = (R, "ra") if st["hdr"] == "left" else (L, "la"); ty = y if st["hdr"] != "center" else y+80
    txt(tx, ty, title, F(22, True), None, st["c"], ta)
    y += 125; g.line((L, y, R, y), fill=st["c"], width=2); y += 20
    nl = st["no"] if kind == "invoice" else ("Quotation No" if kind == "quotation" else "PO No")
    rows = [(nl, number, "document_no", number), ("Date", d.strftime(st["dt"]), "document_date", d.isoformat())]
    if rel: rows.append(("PO Ref" if kind == "invoice" else "Supplier", rel, "po_ref" if kind == "invoice" else "supplier_name", rel))
    r.random() < .3 and rows.reverse()
    mx = L if layout % 2 == 0 else L + 430
    for a, b, k, v in rows: txt(mx, y, a + ":", F(16, True)); txt(mx+150, y, b, F(16), k, val=v); y += 28
    ox = L + 430 if layout % 2 == 0 else L
    txt(ox, y-28*len(rows), "Bill to:" if kind != "purchase_order" else "Deliver to:", F(16, True)); txt(ox, y-28*len(rows)+28, "Sample Buyer Company, Lahore", F(16))
    y += 30; cols = [L+8, L+455, L+610, R-8]; hc = "white" if st["fill"] and sum(st["fill"]) < 400 else (25,25,25)
    if st["fill"]: g.rectangle((L, y, R, y+34), fill=st["fill"])
    for x, t, a in zip(cols, ["Description", "Qty", "Rate", "Amount"], ["la","ra","ra","ra"]): txt(x, y+8, t, F(16, True), None, hc, a)
    top = y; y += 34; items = []
    for i, (n, q, p) in enumerate(ln):
        for x, t, a, k, v in zip(cols, [n, f"{q:,}", f"{p:,.2f}", f"{q*p:,.2f}"], ["la","ra","ra","ra"], ["item","quantity","unit_price","amount"], [n, q, p, q*p]): txt(x, y+9, t, F(16), f"line{i+1}_{k}", val=v, anchor=a)
        y += 36
        if st["grid"]: g.line((L, y, R, y), fill=(190,190,190))
    g.rectangle((L, top, R, y), outline=(130,130,130)); y += 20
    for a, v, k in [("Subtotal", sums[0], "subtotal"), ("Sales Tax 18%", sums[1], "tax"), (st["tot"], sums[2], "total")]:
        b = k == "total"; txt(L+455, y, a, F(18 if b else 16, b)); txt(R-8, y, f"{v:,.2f}", F(18 if b else 16, b), k, val=v, anchor="ra"); y += 32
    txt(L, H-70, "Synthetic training sample. Not a real document.", F(13), None, (130,130,130))
    scanned = r.random() < .45
    if scanned:
        a = r.uniform(-1.8, 1.8); im = im.rotate(a, resample=Image.BICUBIC, fillcolor="white"); t = math.radians(a); cx, cy = W/2, H/2
        for b in box.values():
            x0, y0, x1, y1 = b["bbox"]; pts = [((x-cx)*math.cos(t)+(yy-cy)*math.sin(t)+cx, -(x-cx)*math.sin(t)+(yy-cy)*math.cos(t)+cy) for x, yy in ((x0,y0),(x1,y0),(x0,y1),(x1,y1))]
            b["bbox"] = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)]
        im = im.convert("L").filter(ImageFilter.GaussianBlur(r.uniform(.2, .8))); z = np.asarray(im, dtype=float) * r.uniform(.88, 1.0)
        z += np.random.default_rng(r.randint(0, 10**9)).normal(0, r.uniform(2, 7), z.shape); im = Image.fromarray(z.clip(0, 255).astype("uint8"))
    for b in box.values(): b["bbox"] = [round(v, 1) for v in b["bbox"]]
    return im, box, scanned

INVOICE_ERRORS = ["duplicate_invoice","price_mismatch","quantity_mismatch","missing_goods_receipt","invoice_total_error","po_after_invoice"]
def pick_for_verification(s, n, seed):
    """n purchases for each exception an invoice can reveal, and 4n correct ones."""
    r = random.Random(seed + 2); lab = s.t["labels"]; out = set()
    for e in INVOICE_ERRORS + ["none"]:
        ids = list(lab[lab.exception_type == e].purchase_id); want = n if e != "none" else 4 * n
        if len(ids) < want: raise SystemExit(f"Only {len(ids)} purchases with {e}; increase --purchases")
        out.update(r.sample(ids, want))
    return out
def poor_scan(im, r):
    """Low resolution, blur, noise and heavy compression, as from a cheap scanner or a forwarded photo."""
    import io
    k = r.uniform(.5, .62); im = im.convert("L").resize((int(W*k), int(H*k)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r.uniform(.3, .7)))
    z = np.asarray(im, dtype=float) * r.uniform(.7, .95); z += np.random.default_rng(r.randint(0, 10**9)).normal(0, r.uniform(6, 14), z.shape)
    b = io.BytesIO(); Image.fromarray(z.clip(0, 255).astype("uint8")).save(b, "JPEG", quality=r.randint(25, 45))
    return Image.open(b).resize((W, H), Image.BICUBIC)

def images(s, k, out, seed, pick=None, kinds=("quotation", "purchase_order", "invoice"), poor=False):
    r = random.Random(seed + 1); lab = s.t["labels"]; T = {n: pd.DataFrame(v) for n, v in s.t.items()}
    groups = list(lab.group_id.unique()); r.shuffle(groups); given = pick is not None; pick = pick or set(); by = lab.groupby("group_id").purchase_id.apply(list)
    for g in groups:
        if given or len(pick) >= k: break
        pick.update(by[g])
    sup = {x["supplier_id"]: x for c in s.sup.values() for x in c}; split = dict(zip(lab.purchase_id, lab.split)); (out/"images").mkdir(parents=True, exist_ok=True)
    LN = {n: {k: [(a.item, int(a.quantity), int(a.unit_price)) for a in v.itertuples()] for k, v in T[n].groupby(key)} for n, key in [("quotation_lines","quotation_id"),("po_lines","po_id"),("invoice_lines","invoice_id")]}
    pr = random.Random(seed + 3)
    with open(out/"annotations.jsonl", "w") as fh:
        for kind, tab, key, lt, dt in [("quotation","quotations","quotation_id","quotation_lines","quotation_date"),("purchase_order","purchase_orders","po_id","po_lines","po_date"),("invoice","invoices","invoice_id","invoice_lines","invoice_date")]:
            if kind not in kinds: continue
            for x in T[tab][T[tab].purchase_id.isin(pick)].to_dict("records"):
                p = sup[x["supplier_id"]]; lay = p["layout"] if kind != "purchase_order" else 4
                rel = x["po_id"] if kind == "invoice" else p["name"] if kind == "purchase_order" else None
                im, box, sc = render(kind, p, x["invoice_no"] if kind == "invoice" else x[key], x[dt], LN[lt][x[key]], (x["subtotal"], x["tax"], x["total"]), rel, lay, r)
                fn = f"images/{x[key]}.jpg"; im = poor_scan(im, pr) if poor else im; im.save(out/fn, quality=72)
                fh.write(json.dumps(dict(file=fn, document_type=kind, document_id=x[key], purchase_id=x["purchase_id"], split=split[x["purchase_id"]], layout=lay, scanned=sc or poor, width=W, height=H, fields=box)) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--purchases", type=int, default=5000); ap.add_argument("--image-purchases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", default="data")
    ap.add_argument("--verification-set", type=int, metavar="N", help="instead of --image-purchases: invoice images only, N purchases per exception and 4N correct")
    ap.add_argument("--poor-scans", action="store_true", help="degrade the images"); a = ap.parse_args()
    out = Path(a.out); (out/"records").mkdir(parents=True, exist_ok=True); s = build(a.purchases, a.seed)
    for n, v in s.t.items(): pd.DataFrame(v).to_csv(out/"records"/f"{n}.csv", index=False)
    if a.verification_set: images(s, 0, out, a.seed, pick_for_verification(s, a.verification_set, a.seed), ("invoice",), a.poor_scans)
    elif a.image_purchases: images(s, a.image_purchases, out, a.seed, poor=a.poor_scans)
    print({n: len(v) for n, v in s.t.items()})
