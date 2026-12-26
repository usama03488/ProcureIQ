"""Tests use a small dataset generated on the fly, so they do not need the full download."""
import subprocess
import sys
from pathlib import Path

import pytest

from procureiq.importer import import_records
from procureiq.models import make_engine

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    subprocess.run([sys.executable, ROOT / "scripts/generate_data.py", "--purchases", "400",
                    "--image-purchases", "4", "--seed", "7", "--out", out], check=True, capture_output=True)
    return out


@pytest.fixture(scope="session")
def engine(data_dir, tmp_path_factory):
    engine = make_engine(f"sqlite:///{(tmp_path_factory.mktemp('db') / 'test.db').as_posix()}")
    import_records(engine, data_dir / "records")
    yield engine
    engine.dispose()
