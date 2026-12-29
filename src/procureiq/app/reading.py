"""Read uploaded images with the trained models. They are loaded once and shared by everyone using the application."""
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import streamlit as st

from ..extraction.document import ExtractedDocument

MAX_SIDE = 3000  # pixels. Larger photos are shrunk to keep memory use down.


@dataclass
class Reading:
    document: ExtractedDocument
    reasons: list[str]
    poor: bool


class Reader:
    def __init__(self):
        from ..config import FIELD_MODEL
        from ..extraction.model import FieldTagger
        from ..vision.ocr import OcrReader
        self._ocr, self._tagger, self.encoder = OcrReader(threads=2), FieldTagger.load(FIELD_MODEL), encoder()
        self._lock = threading.Lock()  # one page at a time

    def read(self, image: bytes) -> Reading:
        from ..extraction.pipeline import extract_pages
        with self._lock:
            page = self._ocr.read_page(decode(image))
            document, reasons = extract_pages([page], self._tagger)[0]
        return Reading(document, reasons, page.poor)


def as_picture(file: bytes) -> tuple[bytes, list[str]]:
    """An uploaded file as an image that can be shown and stored, with notes for the person checking it."""
    if not file.lstrip()[:5] == b"%PDF-":
        return file, []
    from ..vision.image import load_pdf
    page, count = load_pdf(file)
    notes = [f"the PDF has {count} pages, and only the first was read"] if count > 1 else []
    return cv2.imencode(".png", page)[1].tobytes(), notes


def decode(image: bytes) -> np.ndarray:
    pixels = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR) if image else None
    if pixels is None:
        raise ValueError("This file is not a readable image or PDF.")
    scale = MAX_SIDE / max(pixels.shape[:2])
    return cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else pixels


@st.cache_resource(show_spinner="Loading the language model")
def encoder():
    """The small model that compares meanings. The Ask page needs only this one."""
    from ..matching.meaning import MeaningEncoder
    return MeaningEncoder()


@st.cache_resource(show_spinner="Loading the reading models. The first time can take a few minutes.")
def reader() -> Reader:
    return Reader()
