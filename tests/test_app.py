"""Click through the real screens. Only the image reader is replaced, so no trained models are needed."""
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

pytest.importorskip("rapidocr")
torch = pytest.importorskip("torch")
testing = pytest.importorskip("streamlit.testing.v1")

from procureiq import workflow as w
from procureiq.app import invoices, quotations, samples, setup
from procureiq.extraction.document import ExtractedDocument, LineItem
from procureiq.importer import import_records
from procureiq.models import Employee, Invoice, Quotation, RequestState, Supplier, make_engine

ITEMS = [("Office chair", 4), ("Bookshelf", 2)]


class FakeReader:
    """Returns the values that were drawn on the sample, as a perfect reading."""
    poor = False

    def encoder(self, names):
        return torch.ones(len(names), 1)

    def read(self, image):
        return SimpleNamespace(document=image, reasons=[], poor=self.poor)


def fake_sample(kind, supplier, number, day, lines, po_id=None, problem="Correct", poor=False, seed=0):
    rows = [LineItem(i, q, p, q * p) for i, q, p in lines]
    subtotal, tax, total = w.quotation_totals({i: q for i, q, _ in lines}, {i: p for i, _, p in lines})
    return ExtractedDocument(kind, supplier.name, number, day.isoformat(), po_id, rows, subtotal, tax, total)


@pytest.fixture
def app(data_dir, tmp_path, monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    engine = make_engine(f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    import_records(engine, data_dir / "records")
    fake = FakeReader()
    monkeypatch.setattr("procureiq.app.common.ready_engine", lambda: engine)
    monkeypatch.setattr("procureiq.app.main.ready_models", lambda wanted: False)
    for module in (invoices, quotations):
        monkeypatch.setattr(module, "reader", lambda: fake)
        monkeypatch.setattr(module, "sample", fake_sample)
    monkeypatch.setattr(st, "image", lambda *a, **k: None)
    monkeypatch.setattr("streamlit.delta_generator.DeltaGenerator.image", lambda *a, **k: None)
    monkeypatch.setattr(w, "upload_invoice", lambda e, who, name, image, *rest, real=w.upload_invoice: real(e, who, name, b"x", *rest))
    with Session(engine) as session:
        people = {e.role: e.employee_id for e in session.scalars(select(Employee).order_by(Employee.employee_id.desc()))}
    yield SimpleNamespace(engine=engine, people=people, fake=fake)
    engine.dispose()
    st.cache_resource.clear()


def open_page(app, name, role):
    at = testing.AppTest.from_function(_script, default_timeout=30, args=(name,))
    at.session_state["person"] = app.people[role]
    at.run()
    assert not at.exception, at.exception
    return at


def _script(name):
    """One page, with the sign-in and message handling of the full application."""
    import importlib

    import streamlit as st
    if message := st.session_state.pop("message", None):
        st.success(message)
    importlib.import_module(f"procureiq.app.{name}").page()


def press(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception, at.exception
    return at


def make_sample(at):
    next(r for r in at.radio if r.label == "How").set_value("Make a sample").run()
    return press(at, "Make and read")


def ordered(app):
    officer = app.people["Officer"]
    pid = w.save_request(app.engine, officer, "Furniture", "New starters", ITEMS)
    w.submit_request(app.engine, pid, officer)
    with Session(app.engine) as session:
        supplier = session.scalars(select(Supplier.supplier_id).where(Supplier.category == "Furniture")).first()
    quote = w.add_quotation(app.engine, pid, officer, supplier, date.today(), 5, "Net 30", dict(ITEMS) | {"Office chair": 20_000, "Bookshelf": 9_000})
    w.choose_quotation(app.engine, pid, officer, quote)
    return pid, w.decide_order(app.engine, pid, app.people["CFO"], True)


def test_the_whole_application_opens(app):
    at = testing.AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception and at.title[0].value == "Requests"


def test_quotation_is_read_added_and_sent_for_approval(app):
    pid = w.save_request(app.engine, app.people["Officer"], "Furniture", "New starters", ITEMS)
    w.submit_request(app.engine, pid, app.people["Officer"])
    at = open_page(app, "quotations", "Officer")
    make_sample(at)
    assert all(n.value for n in at.number_input if n.label.startswith("Price of"))  # filled in from the reading
    press(at, "Add quotation")
    assert "every box" in at.error[0].value  # delivery and terms are not on the image
    next(n for n in at.number_input if n.label == "Delivery days").set_value(7)
    next(s for s in at.selectbox if s.label == "Payment terms").set_value("Net 30")
    press(at, "Add quotation")
    press(at, "Send for approval")
    with Session(app.engine) as session:
        assert session.get(RequestState, pid).status == "awaiting_approval"
        assert session.scalars(select(Quotation).where(Quotation.purchase_id == pid)).one().selected

    at = open_page(app, "approvals", "Officer")
    assert "cannot decide" in at.error[0].value and not [b for b in at.button if b.label.startswith("Approve")]
    press(open_page(app, "approvals", "CFO"), "Approve and issue the order")
    with Session(app.engine) as session:
        assert session.get(RequestState, pid).status == "ordered"


def test_goods_and_invoice_are_recorded(app):
    pid, po = ordered(app)
    press(open_page(app, "goods", "Officer"), "Record what arrived")
    assert not any(w.still_to_receive(app.engine, po).values())
    at = open_page(app, "invoices", "Officer")
    make_sample(at)
    assert "Every check passed" in " ".join(s.value for s in at.success)
    press(at, "Accept")
    with Session(app.engine) as session:
        assert session.scalars(select(Invoice).where(Invoice.purchase_id == pid)).one().total == 115_640
    at = open_page(app, "requests", "Officer")
    at.text_input[-1].set_value(pid).run()
    assert not at.exception and "Invoiced" in at.subheader[0].value


def test_a_poor_scan_asks_for_a_new_one_first(app):
    _, po = ordered(app)
    w.receive_goods(app.engine, po, app.people["Officer"], dict(ITEMS))
    app.fake.poor = True
    at = open_page(app, "invoices", "Officer")
    make_sample(at)
    assert "scan it again" in at.warning[0].value
    press(at, "Use this scan anyway")
    press(at, "Accept")
    assert "Compare the values" in " ".join(e.value for e in at.error)
    next(c for c in at.checkbox if c.label.startswith("I compared")).check()
    press(at, "Accept")
    with Session(app.engine) as session:
        assert session.scalars(select(Invoice).where(Invoice.po_id == po)).one()


def test_a_wrong_order_number_can_be_replaced_with_an_open_order(app):
    _, po = ordered(app)
    w.receive_goods(app.engine, po, app.people["Officer"], dict(ITEMS))
    read = app.fake.read
    app.fake.read = lambda image: SimpleNamespace(document=replace(read(image).document, po_ref="PO-99999"), reasons=[], poor=False)
    at = open_page(app, "invoices", "Officer")
    make_sample(at)
    assert "PO-99999 does not exist" in at.warning[0].value
    button = lambda label: next(b for b in at.button if b.label == label)
    find = next(s for s in at.selectbox if s.label.startswith("Orders with"))
    assert find.value is None and button("Use this order number").disabled and button("Accept").disabled  # a person has to choose
    assert po in find.options[0] and "4 x Office chair" in find.options[0]
    find.set_value(po).run()
    press(at, "Use this order number")
    assert "Every check passed" in " ".join(s.value for s in at.success)
    press(at, "Accept")
    with Session(app.engine) as session:
        invoice = session.scalars(select(Invoice).where(Invoice.po_id == po)).one()
        supplier = session.get(Supplier, invoice.supplier_id).name
    assert po not in [o.po_id for o in w.open_orders(app.engine, supplier)]  # it has its invoice now
    assert w.open_orders(app.engine, "Nobody & Sons") == w.open_orders(app.engine, None) == []


def test_half_filled_request_rows_are_refused_not_lost(app):
    import pandas as pd

    from procureiq.app.requests import rows_wanted
    table = pd.DataFrame({"Item": ["Office chair", None, None], "Quantity": pd.array([None, 3, None], dtype="Int64")})
    rows = rows_wanted(table)
    assert rows == [("Office chair", None), (None, 3)]
    for row in rows:
        with pytest.raises(w.WorkflowError):
            w.save_request(app.engine, app.people["Officer"], "Furniture", "x", [("Bookshelf", 1), row])


@pytest.mark.parametrize("problem", samples.PROBLEMS)
def test_samples_are_drawn(problem):
    supplier = SimpleNamespace(supplier_id="SUP-00003", name="Demo Traders", city="Lahore", tax_no="DEMO-1")
    image = samples.sample("invoice", supplier, "INV-1", date(2026, 3, 2), [("Office chair", 4, 20_000)], "PO-00001", problem, poor=True)
    assert image[:2] == b"\xff\xd8"


def test_first_run_loads_the_demo_records_once(tmp_path, data_dir):
    import zipfile
    packed = tmp_path / "records.zip"
    with zipfile.ZipFile(packed, "w") as archive:
        for file in (data_dir / "records").glob("*.csv"):
            archive.write(file, file.name)
    url = f"sqlite:///{(tmp_path / 'new.db').as_posix()}"
    for _ in range(2):
        engine = setup.ready_engine(url, packed)
        with Session(engine) as session:
            assert len(session.scalars(select(Employee)).all()) == 67
        engine.dispose()


def test_models_are_downloaded_checked_and_unpacked(tmp_path, monkeypatch):
    import hashlib
    import zipfile
    monkeypatch.chdir(tmp_path)
    packed, folder = tmp_path / "models.zip", tmp_path.as_uri()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("fields/config.json", "{}")
        archive.writestr("ocr/reader.pth", "x")
    target = Path("models/fields")
    with pytest.raises(RuntimeError, match="not the expected"):
        setup.ready_models(folder, target, "0" * 64 + "  models.zip")
    assert not target.exists()
    wanted = hashlib.sha256(packed.read_bytes()).hexdigest() + "  models.zip"
    assert setup.ready_models(folder, target, wanted)
    assert (target / "config.json").exists() and Path("models/ocr/reader.pth").exists()
    assert sorted(p.name for p in Path("models").iterdir()) == ["downloaded.sha256", "fields", "ocr"]
    assert not setup.ready_models(folder, target, wanted)  # nothing new

    with zipfile.ZipFile(tmp_path / "newer.zip", "w") as archive:
        archive.writestr("fields/new.json", "{}")
    assert not setup.ready_models(folder, target, "0" * 64 + "  newer.zip")  # a broken download keeps the old ones
    assert (target / "config.json").exists()
    newer = hashlib.sha256((tmp_path / "newer.zip").read_bytes()).hexdigest() + "  newer.zip"
    assert setup.ready_models(folder, target, newer)
    assert [p.name for p in target.iterdir()] == ["new.json"]


def test_models_trained_on_this_computer_are_never_replaced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("models/fields").mkdir(parents=True)
    assert not setup.ready_models("file:///nowhere", Path("models/fields"), "0" * 64 + "  models.zip")


def pdf(pages=1):
    import io

    from PIL import Image
    blank, out = Image.new("RGB", (595, 842), "white"), io.BytesIO()
    blank.save(out, "PDF", save_all=True, append_images=[blank] * (pages - 1))
    return out.getvalue()


def test_a_pdf_becomes_a_picture_and_extra_pages_are_mentioned():
    from procureiq.app.reading import as_picture, decode
    picture, notes = as_picture(pdf())
    assert decode(picture).shape[0] == 1700 and not notes
    assert "3 pages" in as_picture(pdf(3))[1][0]
    assert as_picture(b"not a pdf") == (b"not a pdf", [])
    with pytest.raises(ValueError, match="cannot be opened"):
        as_picture(b"%PDF-1.7 broken")


def test_an_uploaded_pdf_waits_for_review(app):
    app.fake.read = lambda image: SimpleNamespace(document=ExtractedDocument("invoice", "Someone"), reasons=[], poor=False)
    at = open_page(app, "invoices", "Officer")
    at.file_uploader[0].upload("bill.pdf", pdf(2), "application/pdf").run()
    press(at, "Read it")
    assert "only the first was read" in at.warning[0].value


def test_ask_answers_refuses_and_follows_new_orders(app, monkeypatch):
    monkeypatch.setattr("procureiq.app.ask.encoder", lambda: app.fake.encoder)
    at = open_page(app, "ask", "Officer")
    ask = lambda text: at.text_input[0].set_value(text).run()
    ask("How many furniture orders?")
    before = int(at.subheader[0].value.split()[0])
    ordered(app)
    at.run()
    assert not at.exception and int(at.subheader[0].value.split()[0]) == before + 1 and "Furniture" in at.caption[-1].value
    ask("How much did we spend on laptops?")
    assert "laptops" in at.warning[0].value and not at.subheader
    for question in ("Spending per month", "Which supplier did we spend the least with?", "How long does it take from request to invoice?", "How much did we spend in 2031?"):
        ask(question)
        assert not at.exception and at.subheader, question
    press(at, "How many invoices were sent twice?")
    assert "Invoice sent twice" in at.caption[-1].value


def test_reports_follow_the_choices_and_new_orders(app):
    at = open_page(app, "reports", "Officer")
    orders = lambda at: int(next(m for m in at.metric if m.label == "Orders").value.replace(",", ""))
    before = orders(at)
    ordered(app)
    at.run()
    assert not at.exception and orders(at) == before + 1
    next(s for s in at.selectbox if s.label == "Category").set_value("Furniture").run()
    assert not at.exception and 0 < orders(at) < before
