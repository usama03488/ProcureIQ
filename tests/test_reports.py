"""The reports are compared with figures worked out from the CSV files, without the database or the report code."""
from datetime import datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from procureiq import reports
from procureiq.checks import run_checks
from procureiq.importer import import_records
from procureiq.models import Activity, Employee, make_engine


@pytest.fixture(scope="module")
def engine(data_dir, tmp_path_factory):
    engine = make_engine(f"sqlite:///{(tmp_path_factory.mktemp('reports') / 'r.db').as_posix()}")
    import_records(engine, data_dir / "records")
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def csv(data_dir):
    return lambda name: pd.read_csv(data_dir / "records" / f"{name}.csv")


def test_spending_matches_the_records(engine, csv):
    po = csv("purchase_orders").merge(csv("requisitions"), on="purchase_id").merge(csv("suppliers")[["supplier_id", "name"]], on="supplier_id")
    everything = reports.orders(engine)
    assert len(everything) == len(po) and everything.total.sum() == po.total.sum()
    for column, original in (("department", "department"), ("category", "category"), ("supplier", "name")):
        groups = reports.by_group(everything, column)
        assert dict(zip(groups.name, groups.value)) == po.groupby(original).total.sum().to_dict()
    months = reports.by_month(everything)
    expected = po.groupby(po.po_date.str[:7]).total.sum()
    assert {f"{m:%Y-%m}": v for m, v in zip(months.month, months.value) if v} == expected.to_dict()


def test_extra_cost_matches_the_quotations(engine, csv):
    q = csv("quotations")
    expected = (q[q.selected].set_index("purchase_id").total - q.groupby("purchase_id").total.min()).loc[csv("purchase_orders").purchase_id].sum()
    assert reports.summary(reports.orders(engine), reports.problems(engine))["above_lowest"] == expected > 0


def test_problems_match_the_checks(engine):
    everything, found, checks = reports.orders(engine), reports.problems(engine), run_checks(engine)
    assert len(found) == len(checks)
    assert reports.summary(everything, found)["with_problem"] == len({f.purchase_id for f in checks})
    counts = reports.by_problem(everything, found)
    assert dict(zip(counts.name, counts.purchases)) == {
        reports.PROBLEMS[rule]: len({f.purchase_id for f in checks if f.rule == rule}) for rule in {f.rule for f in checks}}


def test_choices_narrow_every_figure(engine):
    everything, found = reports.orders(engine), reports.problems(engine)
    day = everything.ordered.iloc[0]
    one_day = reports.choose(everything, day.date(), day.date())
    assert len(one_day) and set(one_day.ordered) == {day}
    parts = [reports.summary(reports.choose(everything, department=d), found) for d in everything.department.unique()]
    whole = reports.summary(everything, found)
    assert {k: sum(p[k] for p in parts) for k in whole} == whole


def test_days_for_each_step():
    start = pd.Timestamp(2026, 1, 1)
    days = lambda *n: [start + timedelta(days=x) if x is not None else pd.NaT for x in n]
    frame = pd.DataFrame(dict(department=["IT", "IT", "Finance"], requested=days(0, 0, 0), ordered=days(2, 4, 10), received=pd.to_datetime(days(5, None, 11)), invoiced=pd.to_datetime(days(6, None, None))))
    table = reports.waiting_days(frame)
    assert table.loc["IT"].tolist() == [3, 3, 1]
    assert table.loc["Finance"].tolist()[:2] == [10, 1] and pd.isna(table.loc["Finance"].iloc[2])
    assert table.loc["All departments", "Request to order"] == 4


def test_a_month_without_orders_is_zero():
    frame = pd.DataFrame(dict(ordered=pd.to_datetime(["2026-01-05", "2026-03-05"]), total=[10, 20]))
    assert reports.by_month(frame).value.tolist() == [10, 0, 20]


def test_saved_reports_are_renewed_after_new_work(engine):
    before = reports.version(engine)
    with Session(engine) as session:
        session.add(Activity(purchase_id=reports.orders(engine).purchase_id[0], at=datetime.now(), employee_id=session.query(Employee).first().employee_id, action="Test"))
        session.commit()
    assert reports.version(engine) != before
