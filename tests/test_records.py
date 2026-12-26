import pandas as pd
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from procureiq.importer import import_records
from procureiq.models import Base


def test_every_row_is_imported(engine, data_dir):
    with engine.connect() as c:
        for table in Base.metadata.sorted_tables:
            rows = len(pd.read_csv(data_dir / "records" / f"{table.name}.csv"))
            assert c.scalar(select(func.count()).select_from(table)) == rows, table.name


def test_second_import_is_refused(engine, data_dir):
    with pytest.raises(RuntimeError, match="already has data"):
        import_records(engine, data_dir / "records")


def test_broken_links_are_rejected(engine):
    with pytest.raises(IntegrityError), engine.begin() as c:
        c.execute(text("UPDATE purchase_orders SET supplier_id = 'SUP-NONE'"))
