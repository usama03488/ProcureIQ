"""Settings, overridable with environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("PROCUREIQ_DATA_DIR", "data"))
DATABASE_URL = os.getenv("PROCUREIQ_DATABASE_URL", "sqlite:///procureiq.db")
DOCTYPE_MODEL = Path(os.getenv("PROCUREIQ_DOCTYPE_MODEL", "models/doctype.pt"))
OCR_MODEL_DIR = Path(os.getenv("PROCUREIQ_OCR_MODEL_DIR", "models/ocr"))  # recogniser tuned for poor scans
FIELD_MODEL = Path(os.getenv("PROCUREIQ_FIELD_MODEL", "models/fields"))
PRETRAINED_DIR = Path(os.getenv("PROCUREIQ_PRETRAINED_DIR", "models/pretrained"))  # downloads, several hundred MB
