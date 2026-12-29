"""Get a new computer ready: demo records in the database, and the trained models on disk."""
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import config
from ..importer import import_records
from ..models import Base, Requisition, make_engine


def ready_engine(url: str = config.DATABASE_URL, demo: Path = config.DEMO_RECORDS):
    """Open the database. Adds missing tables, and loads the demo records if there are no purchases."""
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        empty = session.scalar(select(Requisition.purchase_id).limit(1)) is None
    if empty and Path(demo).exists():
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(demo) as archive:
                archive.extractall(folder)
            import_records(engine, Path(folder))
    return engine


def ready_models(url: str = config.MODELS_URL, target: Path = config.FIELD_MODEL, sha256: str | None = None) -> None:
    """Download and unpack the models if they are missing. A broken download leaves nothing behind."""
    if Path(target).exists():
        return
    sha256 = sha256 or _expected_hash()
    root = Path("models")
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        file, digest = Path(folder) / "models.zip", hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as source, open(file, "wb") as out:
            while chunk := source.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError("The downloaded models are not the expected file.")
        with zipfile.ZipFile(file) as archive:
            archive.extractall(Path(folder) / "unpacked")
        file.unlink()
        # The field model goes last, because it marks the set as complete.
        parts = sorted((Path(folder) / "unpacked").iterdir(), key=lambda p: p.name == Path(target).name)
        for part in parts:
            shutil.copytree(part, root / part.name, dirs_exist_ok=True)


def _expected_hash() -> str:
    return Path("demo/models.sha256").read_text(encoding="ascii").split()[0]
