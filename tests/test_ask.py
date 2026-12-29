"""Questions are read with a stand-in for the language model, so only the words and the records decide."""
from datetime import date

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rapidfuzz")

from procureiq import ask, reports
from procureiq.importer import import_records
from procureiq.models import make_engine

KNOWN = ask.Known(["Finance", "IT", "Marketing"], ["Furniture", "IT equipment", "Office supplies"], ["Kelmora Enterprises", "Kelmora Traders", "Zarvin Solutions"],
                  date(2026, 1, 5))
TODAY = date(2026, 5, 20)


@pytest.fixture(scope="module")
def asker():
    return ask.Asker(lambda texts: torch.ones(len(texts), 1))


@pytest.fixture(scope="module")
def records(data_dir, tmp_path_factory):
    engine = make_engine(f"sqlite:///{(tmp_path_factory.mktemp('ask') / 'a.db').as_posix()}")
    import_records(engine, data_dir / "records")
    yield reports.orders(engine), reports.problems(engine)
    engine.dispose()


@pytest.fixture(scope="module")
def csv(data_dir):
    read = lambda name: pd.read_csv(data_dir / "records" / f"{name}.csv")
    return read("purchase_orders").merge(read("requisitions"), on="purchase_id").merge(read("suppliers")[["supplier_id", "name"]], on="supplier_id")


@pytest.mark.parametrize("question, start, end", [
    ("in March", date(2025, 3, 1), date(2025, 3, 31)),  # the newest March that has orders
    ("in January", date(2026, 1, 1), date(2026, 1, 31)),
    ("in Q2 2025", date(2025, 4, 1), date(2025, 6, 30)),
    ("in the last quarter of 2025", date(2025, 10, 1), date(2025, 12, 31)),
    ("last quarter", date(2026, 1, 1), date(2026, 3, 31)),
    ("last month", date(2026, 4, 1), date(2026, 4, 30)),
    ("in the last 7 days", date(2026, 5, 14), TODAY),
    ("between 5/2/2025 and 10 March 2025", date(2025, 2, 5), date(2025, 3, 10)),
    ("from November to January 2026", date(2025, 11, 1), date(2026, 1, 31)),
    ("after June 2025", date(2025, 7, 1), None),
    ("before June 2025", None, date(2025, 5, 31)),
    ("up to 30 June 2025", None, date(2025, 6, 30))])
def test_dates(asker, question, start, end):
    asked = asker.understand(f"How much did we spend {question}?", KNOWN, TODAY)
    assert (asked.start, asked.end) == (start, end)


@pytest.mark.parametrize("question, expected", [
    ("How much did IT spend on IT equipment?", "value;category=IT equipment;department=IT"),
    ("how much did it spend", "value;department=IT"),
    ("How much did we spend on it?", "refuse"),  # the pronoun
    ("How much did we spend on ofice suplies?", "value;category=Office supplies"),
    ("How much did we spend with kelmora enterprises?", "value;supplier=Kelmora Enterprises"),
    ("How much did we spend with Kelmora?", "refuse"),  # there are two
    ("Which department spent the least?", "value;group=department;least=1"),
    ("How many orders were split by Finance?", "problems;department=Finance;problem=split_order"),
    ("How much are the repeated invoices worth?", "repeats"),
    ("How much did we lose by not taking the cheapest quotation?", "extra"),
    ("How long does delivery take?", "days;step=received")])
def test_names_and_kinds(asker, question, expected):
    try:
        got = ask.meaning(asker.understand(question, KNOWN, TODAY))
    except ask.NotUnderstood:
        got = "refuse"
    assert got == expected


@pytest.mark.parametrize("question", [
    "", "hello", "How much did we spend on laptops?", "How much did we spend except IT?", "How many orders did we not place?", "How many suppliers do we have?",
    "How many invoices did we receive?", "How many deliveries came in May?", "How many orders were delivered?", "How much did we receive?", "How much did we save?",
    "What was the largest order?", "How many days in 2025?", "How much did we spend in March and June?", "How much did we spend on 31 February 2025?"])
def test_what_is_not_understood_is_refused(asker, question):
    with pytest.raises(ask.NotUnderstood):
        asker.understand(question, KNOWN, TODAY)


def test_the_model_decides_without_clear_words(asker):
    with pytest.raises(ask.NotUnderstood, match="not sure"):  # every kind is equally close
        asker.understand("Top 5 suppliers", KNOWN, TODAY)
    ways = [w for examples in ask.MEASURES.values() for w in examples]
    spending = ask.Asker(lambda texts: torch.tensor([[1.0, 0.0] if t not in ways or t in ask.MEASURES["value"] else [0.0, 1.0] for t in texts]))
    assert ask.meaning(spending.understand("Top 5 suppliers", KNOWN, TODAY)) == "value;group=supplier;top=5"


def answer(asker, records, question):
    orders, found = records
    return ask.answer(asker.understand(question, ask.Known.of(orders), TODAY), orders, found)


def test_answers_match_the_records(asker, records, csv):
    furniture = csv[(csv.category == "Furniture") & csv.po_date.str.startswith("2025")]
    assert f"PKR {furniture.total.sum():,} " in answer(asker, records, "How much did we spend on furniture in 2025?").text
    assert answer(asker, records, "How many furniture orders in 2025?").text == f"{len(furniture):,} orders"
    assert f"PKR {round(csv.total.mean()):,} " in answer(asker, records, "What is the average order?").text
    totals = csv.groupby("name").total.sum().sort_values(ascending=False)
    top = answer(asker, records, "Top 3 suppliers by spending").table
    assert dict(zip(top.name, top.value)) == totals.head(3).to_dict()
    least = answer(asker, records, "Which department spent the least?").text
    assert least.startswith(csv.groupby("department").total.sum().idxmin())
    months = answer(asker, records, "Spending per month").table
    assert months.value.sum() == csv.total.sum() and list(months.name) == [f"{m:%b %Y}" for m in pd.to_datetime(months.name, format="%b %Y").sort_values()]


def test_problems_and_time_match_the_reports(asker, records):
    orders, found = records
    twice = found[found.problem == reports.PROBLEMS["duplicate_invoice"]]
    assert answer(asker, records, "How many invoices were sent twice?").text.startswith(f"{twice.purchase_id.nunique()} ")
    assert f"{twice.extra.sum():,}" in answer(asker, records, "How much are the repeated invoices worth?").text
    kinds = answer(asker, records, "What kinds of problems were found?").table
    assert dict(zip(kinds.name, kinds.value)) == found.groupby("problem").purchase_id.nunique().to_dict()
    days = (orders.received - orders.ordered).dt.days.median()
    assert f"{days:g} days" in answer(asker, records, "How long does delivery take?").text


def test_no_match_says_which_dates_there_are(asker, records):
    assert "No order matches" in answer(asker, records, "How much did we spend in 2031?").text
    assert "2025" in answer(asker, records, "How much did we spend in 2031?").text


def test_the_explanation_names_every_part(asker):
    words = " ".join(ask.explain(asker.understand("How much did IT spend on furniture with Zarvin Solutions in March 2025?", KNOWN, TODAY)))
    assert all(part in words for part in ("Spending", "IT", "Furniture", "Zarvin Solutions", "1 Mar 2025", "31 Mar 2025"))
