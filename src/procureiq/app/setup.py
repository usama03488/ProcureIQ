"""Get a new computer ready: demo records in the database, and the trained models on disk."""
import hashlib
import logging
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


def ready_models(url: str = config.MODELS_URL, target: Path = config.FIELD_MODEL, wanted: str | None = None) -> bool:
    """Download the models if they are missing, or if a newer release is named. Returns whether they were replaced.

    wanted is a checksum and a file, as in config.MODELS_LIST. Models trained on this computer are never replaced.
    """
    sha256, name = (wanted or wanted_models()).split()
    root, target = Path("models"), Path(target)
    marker = root / "downloaded.sha256"  # only downloaded models have this
    if target.exists() and (not marker.exists() or marker.read_text(encoding="ascii").strip() == sha256):
        return False
    try:
        _download(f"{url}/{name}", sha256, root, target, marker)
    except (OSError, RuntimeError, zipfile.BadZipFile) as error:
        if not target.exists():
            raise
        logging.getLogger(__name__).warning("Keeping the present models, because the new ones could not be downloaded: %s", error)
        return False
    return True


def _download(url, sha256, root, target, marker):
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
        # The field model is removed first and added last, so an interrupted update is noticed and done again.
        parts = sorted((Path(folder) / "unpacked").iterdir(), key=lambda p: p.name == target.name)
        for part in reversed(parts):
            shutil.rmtree(root / part.name, ignore_errors=True)
        marker.write_text(sha256, encoding="ascii")
        for part in parts:
            shutil.copytree(part, root / part.name, dirs_exist_ok=True)


def wanted_models() -> str:
    return config.MODELS_LIST.read_text(encoding="ascii").strip()
