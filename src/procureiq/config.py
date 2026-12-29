"""Settings, overridable with environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("PROCUREIQ_DATA_DIR", "data"))
DATABASE_URL = os.getenv("PROCUREIQ_DATABASE_URL", "sqlite:///procureiq.db")
DOCTYPE_MODEL = Path(os.getenv("PROCUREIQ_DOCTYPE_MODEL", "models/doctype.pt"))
OCR_MODEL_DIR = Path(os.getenv("PROCUREIQ_OCR_MODEL_DIR", "models/ocr"))  # recogniser tuned for poor scans
FIELD_MODEL = Path(os.getenv("PROCUREIQ_FIELD_MODEL", "models/fields"))
PRETRAINED_DIR = Path(os.getenv("PROCUREIQ_PRETRAINED_DIR", "models/pretrained"))  # downloads, several hundred MB
DEMO_RECORDS = Path(os.getenv("PROCUREIQ_DEMO_RECORDS", "demo/records.zip"))  # loaded when the database is empty
# Trained models for computers that do not have them. scripts/pack_models.py makes the file and MODELS_LIST, which names
# the release to download and its checksum.
MODELS_URL = os.getenv("PROCUREIQ_MODELS_URL", "https://github.com/usama03488/ProcureIQ/releases/download")
MODELS_LIST = Path("demo/models.sha256")
