"""Start here: streamlit run streamlit_app.py"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the models are on disk, so nothing needs fetching while reading
sys.path.insert(0, str(Path(__file__).parent / "src"))

from procureiq.app.main import run  # noqa: E402

run()
