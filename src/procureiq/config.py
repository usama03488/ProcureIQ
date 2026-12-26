"""Settings, overridable with environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("PROCUREIQ_DATA_DIR", "data"))
DATABASE_URL = os.getenv("PROCUREIQ_DATABASE_URL", "sqlite:///procureiq.db")
