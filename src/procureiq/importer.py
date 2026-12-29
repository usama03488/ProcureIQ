"""Load the CSV records into the database.

labels.csv is deliberately not imported: it is the answer key, used only by evaluate.py.
"""
from pathlib import Path

import pandas as pd
from sqlalchemy import Date, insert, select

from .models import APP_TABLES, Base, Requisition

CSV_TABLES = [t for t in Base.metadata.sorted_tables if t not in APP_TABLES]  # parents before children


def read_rows(path: Path, table) -> list[dict]:
    text = [c.name for c in table.columns if c.type.python_type is str]
    dates = [c.name for c in table.columns if isinstance(c.type, Date)]
    frame = pd.read_csv(path, dtype={c: str for c in text})
    expected = {c.name for c in table.columns} - {"id"}
    if set(frame.columns) != expected:
        raise ValueError(f"{path.name}: columns differ from expected: {sorted(set(frame.columns) ^ expected)}")
    for column in dates:
        frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d").dt.date
    frame = frame.astype(object).where(frame.notna(), None)
    return frame.to_dict("records")


def import_records(engine, records_dir: Path, reset: bool = False) -> dict[str, int]:
    """Import every table in one transaction. Refuses to touch existing data unless reset=True."""
    rows = {t: read_rows(Path(records_dir) / f"{t.name}.csv", t) for t in CSV_TABLES}
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        if connection.execute(select(Requisition.purchase_id).limit(1)).first():
            if not reset:
                raise RuntimeError("The database already has data. Use --reset to replace it.")
            for table in reversed(Base.metadata.sorted_tables):
                connection.execute(table.delete())
        for table in CSV_TABLES:
            connection.execute(insert(table), rows[table])
    return {t.name: len(rows[t]) for t in CSV_TABLES}
