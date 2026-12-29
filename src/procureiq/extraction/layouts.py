"""Make up invoices in thousands of different designs, to train the field model on more than a few layouts.

Nothing is drawn. The field model only sees words and their positions, so pages are written directly as the text lines
the OCR would return, with its usual mistakes, and the right label for every word.
"""
import random
from datetime import date, timedelta

from ..vision.ocr import Page, TextLine
from .model import page_words

W, H = 1000, 1350
FIRST = "Ayesha Bilal Carlos Dana Elena Farid Grace Hamid Ingrid James Kiran Lucia Marco Nadia Omar Priya Ravi Sofia Tariq Yuki Peter Laura Ahmed Chen".split()
LAST = "Khan Smith Garcia Patel Jansen Weber Rossi Ali Brown Nguyen Kowalski Silva Ahmed Clark Lopez Sharma Iqbal Meyer Dubois Tanaka Reid Malik".split()
BRAND = "Alpine Harbor Cedar Nova Orbit Granite Lotus Falcon Pioneer Summit Willow Zenith Crescent Indus Maple Delta Aurora Beacon Copper Prairie Metro Urban Royal Green Blue Silver Golden Fresh Prime Smart Global".split()
TRADE = "Traders Supplies Studio Foods Logistics Electronics Services Consulting Interiors Stationers Motors Pharma Textiles Market Mart Store Hardware Design Repairs Cleaners Media Systems Garden Bakery Farms Print Works Clinic Events".split()
SUFFIX = ["", "", "", "", "Ltd", "Pvt. Ltd.", "LLC", "Inc.", "& Co.", "GmbH", "B.V.", "Limited", "(Pvt) Ltd", "Enterprises", "Group"]
STREET = "Market Station Park High Mill Church Garden Lake River Hill Main Queen Canal Mall Industrial Ring".split()
CITY = "Lahore Karachi London Leeds Portland Austin Mumbai Delhi Dubai Berlin Utrecht Ghent Toronto Chicago Denver Madrid Milan Lyon Sydney Dhaka".split()
ADJ = "Wireless Steel Cotton Organic Heavy Compact Premium Standard Portable LED Wooden Plastic Digital Industrial Ceramic Leather Monthly Annual Custom Double Basic Fresh Frozen Whole".split()
NOUN = ("Chair Desk Lamp Keyboard Monitor Cable Shirt Jeans Rice Milk Bread Coffee Sofa Table Cabinet Printer Toner Paper Notebook Pen Helmet Gloves Drill "
        "Consultation Design Installation Training Hosting Support Cleaning Delivery Photography Inspection Maintenance License Subscription Repair Transport "
        "Shelf Mirror Curtain Blanket Kettle Router Battery Charger Bag Bottle Box Tape Paint Valve Pump Motor Bearing Apples Oranges Eggs Soap Shampoo Tea Oil Flour").split()
EXTRA = "Set|Kit|Pack|Pro|Plus|Small|Large|Blue|Black|5kg|500gm|2TB|1.5L|12mm|24W|XL|(Pack of 10)|(2 units)|(4 hrs)|- white|, 1 year|per hour|A4".split("|")
TASK = "project planning|design services|quality assurance|visual concept and document preparation|event production deposit|data migration|site survey|domain registration, 1 year|additional approved work|debris removal and site cleanup fee|commercial door replacement|shirt - wash & iron|curtain panel - dry clean|web page layout|staff training session|monthly retainer|legal review of documents|emergency call-out|structural and cosmetic repairs|social media management".split("|")
LOREM = "payment is due within thirty days please include the number with your check goods once sold are not returnable late payments may incur charges thank you for your business terms and conditions apply all prices subject to contact us any questions this is a computer generated document".split()

WORDS = {  # what the same thing is called on different invoices
    "document_no": ["Invoice No", "Invoice No.", "Invoice Number", "Invoice #", "Invoice#", "INVOICE NO.", "Inv. No", "Bill No", "Number", "No.", "NO.",
                    "Document No", "Ref No", "Receipt #", "Receipt No.", "Invoice", "Invoice ID", "Factuurnummer", "Rechnungsnummer", "Facture N°", "Factura No"],
    "document_date": ["Date", "DATE", "Invoice Date", "Issue Date", "ISSUE DATE", "Dated", "Date of issue", "Bill Date", "Issued", "Date Issued", "Billing Date",
                      "Factuurdatum", "Rechnungsdatum", "Date de facture", "Fecha"],
    "po_ref": ["PO Ref", "PO No", "P.O. No.", "P.O. #", "PO", "PO Number", "Purchase Order", "Your PO", "Buyer's Order No.", "Order Ref", "Customer PO No.",
               "Uw bestelbon ref.", "Bestellnummer"],
    "item": ["Description", "DESCRIPTION", "Item", "Items", "Item Description", "Item & Description", "Product", "PRODUCT", "Products", "Service", "Particulars",
             "Description of Goods", "Details", "Omschrijving", "Beschreibung", "Désignation", "Item(s) Purchased"],
    "quantity": ["Qty", "QTY", "Quantity", "Units", "Hours", "Qty / Hours", "Unit", "Time", "Aantal", "Menge", "Qté"],
    "unit_price": ["Rate", "RATE", "Price", "PRICE", "Unit Price", "Price per Unit", "Unit Cost", "Fee", "Prijs", "Preis", "Rate (Rs.)", "Prix unitaire"],
    "amount": ["Amount", "AMOUNT", "Total", "TOTAL", "Line Total", "Value", "Subtotal", "Charges", "Totaal", "Betrag", "Montant", "Value (Rs.)", "Amount USD"],
    "subtotal": ["Subtotal", "SUBTOTAL", "Sub Total", "Sub-total", "SUB TOTAL", "Net Amount", "Taxable Amount", "Net amount", "Belast. basis", "Zwischensumme", "Sous-total"],
    "tax": ["Tax", "TAX", "Sales Tax", "VAT", "GST", "IGST", "Tax (7%)", "VAT (20%)", "Sales Tax 18%", "VAT 5%", "Taxes", "Output VAT@5%", "Totaal btw", "MwSt. 19%", "TVA 20%", "Tax 0.10%"],
    "total": ["Total", "TOTAL", "Grand Total", "GRAND TOTAL", "Total Due", "Total Amount", "Total Payable", "Amount Payable", "Invoice Total", "Net Payable",
              "Total Amount Paid", "TOTAL PAID", "Total charges", "Totaal te betalen", "Gesamtbetrag", "Total TTC", "TOTAL (PKR)", "Total Amount Due"]}
DATES = ["%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y", "%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d.%m.%Y", "%d-%b-%y", "%m/%d/%Y", "%d/%m/%y", "%d %B, %Y"]
SLIPS = {"$": "5S8", "0": "Oo", "O": "0", "1": "lI", "l": "1I", "I": "l1", "5": "S", "S": "5", "8": "B", "m": "rn", "₹": "7?", ".": ",", ",": ".", "e": "c", "i": "l", "D": "O"}


class _Sheet:
    """Collects text. Every piece has a position, and each of its words a label."""

    def __init__(self, r):
        self.r, self.pieces = r, []

    def put(self, x, y, parts, size=16, anchor="l"):
        """parts is text, or a list of (text, label). Returns the right edge."""
        parts = [(parts, "other")] if isinstance(parts, str) else [p for p in parts if p[0]]
        words = [(w, label) for text, label in parts for w in str(text).split()]
        if not words:
            return x
        width = len(" ".join(w for w, _ in words)) * size * self.wide
        x0 = x if anchor == "l" else x - width if anchor == "r" else x - width / 2
        self.pieces.append((x0, y, x0 + width, y + size * 1.3, words))
        return x0 + width

    def page(self):
        """Apply OCR mistakes and return (words, page size, label of each word)."""
        r, lines, labels = self.r, [], []
        noise = r.choice([0, 0, 0.004, 0.01, 0.03])
        for x0, y0, x1, y1, words in self.pieces:
            if r.random() < noise:
                continue  # the OCR missed it
            words = [("".join(r.choice(SLIPS[c]) if c in SLIPS and r.random() < noise else c for c in w), label) for w, label in words]
            j = lambda: r.uniform(-1.5, 1.5)
            labels.append([label for _, label in words])
            lines.append(TextLine(" ".join(w for w, _ in words), float(len(lines)), (x0 + j(), y0 + j(), x1 + j(), y1 + j())))
        width, height = W, max(H, max(line.bbox[3] for line in lines) + 20)
        used, result, seen = page_words(Page(width, height, 0.0, tuple(lines))), [], {}
        for word in used:  # the line's number travels in the confidence, which training does not use
            n = int(word.confidence)
            result.append(labels[n][seen.get(n, 0)])
            seen[n] = seen.get(n, 0) + 1
        return used, (width, height), result


def _company(r):
    return " ".join(x for x in (r.choice(BRAND), r.choice([r.choice(TRADE), r.choice(TRADE), r.choice(BRAND) + " " + r.choice(TRADE), r.choice(LAST)]), r.choice(SUFFIX)) if x)


def _person(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def _phone(r):
    d = lambda n: "".join(r.choice("0123456789") for _ in range(n))
    return r.choice([f"+{d(2)} {d(5)} {d(5)}", f"({d(3)}) {d(3)}-{d(4)}", f"+1 {d(3)} {d(3)} {d(4)}", f"{d(3)}-{d(3)}-{d(4)}", f"{d(3)}-{d(3)}-{d(3)}", f"0{d(10)}"])


def _contact(r, name):
    """Address lines that belong to a company or person: things a model must learn to leave alone."""
    slug = name.split()[0].lower()
    lines = [f"{r.randint(1, 999)} {r.choice(STREET)} {r.choice(['Street', 'Road', 'Avenue', 'Lane'])}" + r.choice(["", f", Suite {r.randint(1, 900)}"]),
             f"{r.choice(CITY)}{r.choice([',', ''])} {r.choice(['', 'CA ', 'NY ', 'LS1 '])}{r.randint(1000, 99999)}", r.choice(["USA", "Pakistan", "India", "U.K.", "België"]),
             r.choice(["", "Phone: ", "Tel: ", "Mobile: "]) + _phone(r), r.choice(["", "Email: "]) + f"{r.choice(['info', 'billing', 'hello'])}@{slug}.{r.choice(['com', 'example', 'co.uk', 'in'])}",
             f"www.{slug}.com", f"{r.choice(['Tax ID', 'GSTIN', 'VAT No', 'NTN', 'btw'])}: {r.randint(10, 99)}{r.choice(['AABCU', '-', 'BE'])}{r.randint(10000, 9999999)}"]
    keep = sorted(r.sample(range(len(lines)), r.randint(1, len(lines))))
    return [lines[k] for k in keep]


def _number(r, prefixes):
    n = r.choice([r.randint(1, 999), r.randint(1000, 99999), r.randint(100000, 99999999)])
    p = r.choice(prefixes)
    return r.choice([f"{p}{n}", f"{p}{n:06d}", f"{p}{r.randint(2015, 2030)}-{n:03d}", f"{p}{n}/{r.randint(20, 30)}", f"{r.randint(10, 99)}-{r.randint(100, 999)}-{n}",
                     f"{p}{r.randint(20, 29)}-{r.randint(20, 29)}/{n:04d}", f"{r.choice('ABCDEFGH')}{r.choice('KLMNPR')}{n}{r.choice(['', 'TR', 'X'])}"])


def _item(r):
    parts = [r.choice(ADJ)] * (r.random() < .7) + [r.choice(NOUN)] + [r.choice(NOUN)] * (r.random() < .25)
    parts += [r.choice(["and", "&", "-", "with"]), r.choice(NOUN)] * (r.random() < .15) + [r.choice(EXTRA)] * (r.random() < .3)
    text = " ".join(parts)
    if r.random() < .25:
        text = r.choice([str.capitalize, str.capitalize, str.title])(r.choice(TASK))
    elif r.random() < .1:
        text = f"{r.choice(['Item', 'Product', 'Service', 'Your item'])} {r.randint(1, 20)}"
    return text.upper() if r.random() < .1 else text


def make_invoice(r: random.Random):
    """One made-up invoice as (words, page size, label of each word), the form the field model trains on."""
    s = _Sheet(r)
    s.wide = r.uniform(.42, .58)
    size, gap = r.randint(12, 19), r.uniform(1.35, 2.2)
    left, right = r.randint(25, 110), W - r.randint(25, 110)
    money = _money_style(r)
    supplier, day = _company(r) if r.random() < .88 else _person(r), date(2015, 1, 1) + timedelta(days=r.randint(0, 5500))
    style = r.choice(DATES)
    y = r.randint(20, 90)
    # Letterhead and title
    title = r.choice(["INVOICE", "Invoice", "TAX INVOICE", "Tax Invoice", "SALES INVOICE", "Billing Invoice", "RETAIL INVOICE", "Receipt", "Official Receipt", "Factuur", "Delivery Invoice", "invoice"])
    number = _number(r, ["INV-", "INV", "", "", "SI-", "BILL-", "A", "R-", "PS-INV", "MED-", "S"])
    big, side = r.randint(22, 54), r.choice(["l", "r", "c"])
    at = dict(l=left, r=right, c=(left + right) / 2)
    other = r.choice([a for a in "lrc" if a != side])
    ty = y + r.choice([0, 0, r.randint(60, 150)]) + (big * 1.6 if side == "c" or other == "c" else 0)
    in_title = r.random() < .08
    s.put(at[other], ty, [(title, "other"), (number, "document_no")] if in_title else title, r.randint(20, 50), other)
    named = supplier.split()
    if r.random() < .9:
        name_size = r.choice([big, big, size + 2, size])
        if len(named) > 1 and r.random() < .15:  # stacked, as in a logo
            for part in (named[0], " ".join(named[1:])):
                s.put(at[side], y, [(part, "supplier_name")], name_size, side)
                y += name_size * 1.4
        else:
            s.put(at[side], y, [(supplier.upper() if r.random() < .12 else supplier, "supplier_name")], name_size, side)
            y += name_size * 1.5
        if r.random() < .2:
            s.put(at[side], y, r.choice(["Quality you can trust", "Graphic designer - photographer", "Your logo", "Since 1987", "Creative studio"]), size - 1, side)
            y += size * gap
    for line in _contact(r, supplier):
        s.put(at[side], y, line, size - r.choice([0, 1, 2]), side)
        y += size * 1.45
    y = max(y, ty + 60) + r.randint(5, 50)
    # Customer blocks and the details of the invoice, side by side or one above the other
    top, customer_side = y, r.choice(["l", "l", "r"])
    y1 = _customers(s, r, left if customer_side == "l" else (left + right) / 2, top, size)
    meta = _details(r, None if in_title else number, day.strftime(style), day, style)
    if r.random() < .75:
        y2 = _meta(s, r, meta, (left + right) / 2 + r.randint(20, 120) if customer_side == "l" else left, right if customer_side == "l" else (left + right) / 2 - 20, top, size)
        y = max(y1, y2)
    else:
        y = _meta(s, r, meta, left, right, y1 + 10, size)
    y = _table(s, r, money, left, right, y + r.randint(10, 50), size)
    for _ in range(r.randint(0, 5)):  # small print, bank details, signatures
        if r.random() < .4:
            for a, b in (("Bank", r.choice(BRAND) + " Bank"), ("Account Name", supplier), ("Account No", str(r.randint(10**7, 10**11))), ("Sort code", "60-83-71"), ("IFSC Code", f"SBIN{r.randint(10**5, 10**7)}")):
                if r.random() < .6:
                    x = s.put(left, y, a + r.choice([":", "", " :"]), size - 2)
                    s.put(max(x + 8, left + 150), y, b, size - 2)
                    y += size * 1.5
        else:
            k = r.randrange(len(LOREM) - 8)
            s.put(r.choice([left, left, (left + right) / 2]), y, " ".join(LOREM[k:k + r.randint(3, 14)]).capitalize(), size - 2)
            y += size * 1.6
    if r.random() < .15:
        s.put(right, y + 30, r.choice([f"For {supplier}", _person(r), "Authorised signatory", "Page 1 of 1"]), size, "r")
    if r.random() < .15:  # a summary of the taxes, which looks like a second table
        columns = ["Tax category", "Taxable", "CGST", "SGST", "Total amount"]
        step = (right - left) / len(columns)
        for n in range(r.randint(2, 6)):
            y += size * 1.7
            base = r.randint(10, 9000)
            for k, column in enumerate(columns):
                text = column if not n else r.choice([f"{n} - CGST@9%", "TOTAL", f"GST {n}%"]) if not k else money(base * (1, .09, .09, 1.18)[k - 1], True)
                s.put(left + k * step, y, text, size - 2)
    words, page, labels = s.page()
    if r.random() < .15 and len(words) > 80:  # long pages are read in pieces, so practise on pieces
        start = r.randrange(0, len(words) // 2)
        words, labels = words[start:], labels[start:]
    return words, page, labels


def _money_style(r):
    symbol = r.choice(["", "", "$", "$", "$", "€", "£", "₹", "₹ ", "Rs. ", "Rs.", "PKR ", "$ ", "Rs "])
    after = r.choice([" USD", " EUR", " AED", "€", " PKR"]) if not symbol and r.random() < .5 else ""
    places, european = r.choice([2, 2, 2, 0]), r.random() < .12

    def show(v, bare=False):
        text = f"{abs(v):,.{places}f}"
        if european:
            text = text.translate(str.maketrans(",.", ".,"))
        return ("-" if v < 0 else "") + ("" if bare else symbol) + text + ("" if bare else after)
    return show


def _customers(s, r, x, y, size):
    heads = r.choice([["Bill To"], ["BILL TO:", "SHIP TO:"], ["Bill To", "Ship To"], ["Invoice to"], ["Buyer"], ["Customer:"], ["Billed To"], ["PREPARED FOR"], []])
    lowest = y
    for k, head in enumerate(heads):
        name = r.choice([_person(r), _company(r)])
        yy, xx = y, x + k * r.randint(190, 260)
        for n, line in enumerate([head, name, *_contact(r, name)[:r.randint(0, 5)]]):
            s.put(xx, yy, line[:34], size - (n > 1))
            yy += size * 1.5
        lowest = max(lowest, yy)
    return lowest


def _details(r, number, shown, day, style):
    """(field, printed label, value) in the order they appear, with look-alikes such as the due date."""
    rows = []
    if number:
        rows.append(("document_no", r.choice(WORDS["document_no"]), r.choice(["", "", "", "#", "# "]) + number))
    if r.random() < .95:
        rows.append(("document_date", r.choice(WORDS["document_date"]), shown))
    if r.random() < .4:
        rows.append(("po_ref", r.choice(WORDS["po_ref"]), _number(r, ["PO-", "PO-", "PO", "", "CC-", "SBB"])))
    later = (day + timedelta(days=r.randint(5, 60))).strftime(style)
    for label, value in (("Due Date", later), ("Terms", r.choice(["Net 30", "Due on Receipt", "30 days net"])), ("Customer ID", str(r.randint(100, 99999))), ("Delivery Date", later),
                         ("Order Date", later), ("Salesperson", _person(r)), ("Payment Mode", "Cash"), ("Customer Name", _person(r)), ("Total Items", str(r.randint(1, 30))), ("Mobile Number", _phone(r)), ("Reference", _number(r, ["ACH ref ", "TAG-", "FP-"])), ("Prepared by", _company(r)), ("Place of Supply", r.choice(CITY)), ("Page", "1 of 1"), ("Customer number", str(r.randint(1000, 999999)))):
        if r.random() < (.45 if label == "Due Date" else .12):
            rows.append(("other", label, value))
    if r.random() < .5:
        r.shuffle(rows)
    return rows


def _meta(s, r, rows, x0, x1, y, size):
    how = r.choice(["beside", "beside", "ends", "joined", "joined", "below", "across", "bare", "strip"])
    upper = r.random() < .15
    colon = r.choice(["", ":", " :"])
    if how == "strip":  # everything on one line, separated by dots
        parts = [p for field, label, value in rows[:4] for p in ((label + ":", "other"), (value, field), ("·", "other"))]
        s.put(x0 if x0 < W / 3 else 60, y, parts[:-1], size - 1)
        return y + size * 2
    if how == "across":  # a heading row with the values underneath
        step = (x1 - x0) / max(1, len(rows))
        for k, (field, label, value) in enumerate(rows):
            s.put(x0 + k * step, y, label, size - 2)
            s.put(x0 + k * step, y + size * 1.7, [(value, field)], size - 2)
        return y + size * 4
    right = how == "ends" or r.random() < .3
    for field, label, value in rows:
        label = label.upper() if upper else label
        if how == "bare" and field != "other":
            lead = {"document_no": r.choice(["#", "No. ", "Invoice #", "Invoice "]), "document_date": r.choice(["", "", "Issued ", "Dated "]), "po_ref": r.choice(["PO: ", "PO "])}[field]
            value = value.lstrip("# ")
            s.put(x1 if right else x0, y, [(lead + value, field)] if lead.endswith("#") else [(lead, "other"), (value, field)], size, "r" if right else "l")
        elif how == "below":
            s.put(x1 if right else x0, y, label, size - 2, "r" if right else "l")
            y += size * 1.45
            s.put(x1 if right else x0, y, [(value, field)], size, "r" if right else "l")
        elif how == "beside":
            edge = s.put(x0, y, label + colon, size)
            s.put(max(edge + 12, x0 + 150), y, [(value, field)], size)
        elif how == "ends":
            s.put(x0, y, label + colon, size)
            s.put(x1, y, [(value, field)], size, "r")
        else:
            s.put(x1 if right else x0, y, [(label + (colon or ":"), "other"), (value, field)], size, "r" if right else "l")
        y += size * r.choice([1.5, 1.7])
    return y


def _table(s, r, money, left, right, y, size):
    shown = {"item", "amount"} | ({"quantity", "unit_price"} if r.random() < .82 else {"quantity"} if r.random() < .4 else set())
    order = ["item", *r.sample(["quantity", "unit_price"], 2), "amount"]
    if r.random() < .08:
        order = ["quantity", "item", "unit_price", "amount"]
    order = [c for c in order if c in shown]
    for name, chance, place in (("index", .35, 0), ("code", .12, 1), ("hsn", .1, 2), ("unit", .1, 3), ("tax_rate", .15, -1), ("tax_value", .1, -1), ("net", .06, -1), ("category", .06, 0), ("discount", .06, -1), ("row_date", .05, 1)):
        if r.random() < chance:
            order.insert(place if place >= 0 else len(order) - 1, name)
    weights = [dict(item=4.2, index=.5, category=.6).get(c, 1.35) for c in order]
    edges = [left]
    for w in weights:
        edges.append(edges[-1] + w / sum(weights) * (right - left))
    centred = r.random() < .3

    def cell(k, y, parts, size=size):
        if order[k] in ("item", "index", "code", "row_date"):
            s.put(edges[k] + 6, y, parts, size)
        elif centred and k < len(order) - 1:
            s.put((edges[k] + edges[k + 1]) / 2, y, parts, size, "c")
        else:
            s.put(edges[k + 1] - 6, y, parts, size, "r")

    heads = dict(index=["#", "No.", "S No", "Sr."], code=["Item #", "SKU", "Code"], hsn=["HSN", "HSN/SAC"], unit=["Unit", "per", "UoM"], tax_rate=["Tax", "Tax %", "GST", "Btw %"],
                 tax_value=["CGST", "Tax", "VAT amount", "SGST"], net=["Taxable", "Net", "Taxable Value"], category=["Tax category", "Cat.", "Type"], discount=["Disc.%", "Discount", "Korting"], row_date=["Date"])
    if r.random() < .94:
        for k, c in enumerate(order):
            cell(k, y, r.choice(heads.get(c) or WORDS[c]))
        y += size * r.uniform(1.7, 2.8)
    pitch, notes, unit = size * r.choice([1.6, 1.9, 2.4, 3.2]), r.random() < .2, r.choice(["", "", "", "", " KG", " Pc", " hrs", " NOS"])
    whole, bare = r.choice(["{:,}", "{:,}", "{:,}", "{:02d}", "{:,.2f}", "{:,.1f}"]), r.random() < .15
    subtotal = 0
    for n in range(1, r.choice([1, 2, 3, 3, 4, 4, 5, 6, 8, 12]) + 1):
        quantity, price = r.choice([1, 1, 1, 2, 2, 3, 4, 5, 8, 10, 12, 24, 40, 200]), round(r.choice([1, 10, 100, 1000]) * r.uniform(1, 30), r.choice([0, 0, 2]))
        amount = quantity * price
        subtotal += amount
        values = dict(item=[(_item(r), "item")], quantity=[(whole.format(quantity), "quantity"), (unit, "other")], unit_price=[(money(price, bare), "unit_price")],
                      amount=[(money(amount, bare), "amount")], index=f"{n}{r.choice(['', '.'])}", code=f"{r.randint(1000, 99999)}-S", hsn=str(r.randint(1000, 999999)),
                      unit=r.choice(["Piece", "kg", "NOS", "Box"]), tax_rate=r.choice(["5%", "18%", "Tax: 8%", "21,00"]), discount=r.choice(["0", "10%", "€0,00"]), row_date=f"{r.randint(1, 28):02d}-{r.randint(1, 12):02d}-29")
        values |= dict(tax_value=r.choice([money(amount * .09, bare), money(amount * .05, bare) + " (5%)"]), net=money(amount * .9, bare), category=str(r.randint(1, 5)))
        for k, c in enumerate(order):
            cell(k, y, values[c])
        if notes:
            s.put(edges[order.index("item")] + 6, y + size * 1.35, " ".join(r.sample(LOREM, r.randint(2, 5))).capitalize(), size - 2)
            y += size * 1.2
        y += pitch
    for _ in range(r.choice([0, 0, 0, 0, 2, 5])):  # unused rows
        cell(len(order) - 1, y, r.choice(["-", money(0)]))
        y += pitch
    return _totals(s, r, money, subtotal, left, right, edges, y + r.randint(0, 25), size)


def _totals(s, r, money, subtotal, left, right, edges, y, size):
    rate = r.choice([0, 5, 7, 8, 10, 18, 20, 21])
    tax, less = subtotal * rate / 100, subtotal * r.choice([0, 0, 0, .1])
    total = subtotal + tax - less
    rows = []
    if r.random() < .88:
        rows.append(("subtotal", r.choice(WORDS["subtotal"]), money(subtotal)))
    if less:
        rows.append(("other", r.choice(["Discount", "DISCOUNT 10%"]), money(-less)))
    if r.random() < .15:
        rows.append(("other", r.choice(["Shipping", "S & H", "Round off", "Delivery Charges"]), money(0)))
    if r.random() < .15:
        rows.append(("other", "Tax Rate", f"{rate}%"))
    if r.random() < .12:
        rows += [("other", f"{name} @{rate / 2}%", money(tax / 2)) for name in ("CGST", "SGST")]
    elif r.random() < .8:
        rows.append(("tax", r.choice(WORDS["tax"]), money(tax)))
    if r.random() < .95:
        rows.append(("total", r.choice(WORDS["total"]), money(total)))
        if r.random() < .25:
            rows += [("other", r.choice(["Paid", "Amount Paid", "Received Amount"]), money(total / 2)), ("other", r.choice(["Balance Due", "BALANCE DUE", "Due Balance", "Amount due"]), money(total / 2))]
    start = r.choice([edges[-3] if len(edges) > 3 else left, (left + right) / 2, left, right - 330])
    joined, colon, stack = r.random() < .08, r.choice(["", ":", " :"]), r.random() < .05
    for field, label, value in rows:
        big = size + (r.choice([0, 0, 2, 8]) if field == "total" else 0)
        if joined:
            s.put(right, y, [(label + ":", "other"), (value, field)], big, "r")
        elif stack and field == "total":
            s.put(right - 6, y, label, size - 2, "r")
            y += size * 1.6
            s.put(right - 6, y, [(value, field)], big, "r")
        else:
            s.put(min(start, right - 260), y, label + colon, big)
            s.put(right - 6, y, [(value, field)], big, "r")
        y += big * r.choice([1.6, 1.8, 2.2])
    return y + r.randint(5, 40)
