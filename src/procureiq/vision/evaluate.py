"""Score text reading and document type on any labelled dataset."""
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from rapidfuzz.distance import Levenshtein

from .doctype import type_from_text
from .ocr import OcrReader

_reader = None


def text_in_box(lines, box) -> str:
    """Join the OCR lines that lie mostly inside a labelled box, or that mostly cover it."""
    x0, y0, x1, y1 = box
    inside = []
    for line in lines:
        a0, b0, a1, b1 = line.bbox
        overlap = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
        if overlap > 0.5 * min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0)):
            inside.append(line)
    return " ".join(line.text for line in sorted(inside, key=lambda line: line.bbox[0]))


def score_document(document, lines) -> list[dict]:
    rows = []
    for name, field in document.fields.items():
        # Spaces are ignored: OCR often drops them, and they never change a value here.
        expected, read = (re.sub(r"\s", "", t) for t in (field.text, text_in_box(lines, field.bbox)))
        rows.append(dict(document_id=document.document_id, scanned=document.scanned,
                         field=re.sub(r"^line\d+_", "line_", name), expected=expected, read=read,
                         correct=expected == read, errors=min(Levenshtein.distance(expected, read), len(expected)),
                         characters=len(expected)))
    return rows


def _start(straighten, threads):
    global _reader
    _reader = OcrReader(straighten, threads)


def _read(document):
    lines = _reader.read(document.image_path)
    return score_document(document, lines), type_from_text(lines)


def evaluate_ocr(documents, straighten: bool = True, workers: int = 6) -> tuple[pd.DataFrame, list[str | None]]:
    """Return (one row per labelled field, document type found from the heading for each document)."""
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(straighten, 2)) as pool:
        results = list(pool.map(_read, documents, chunksize=4))
    return pd.DataFrame([row for rows, _ in results for row in rows]), [kind for _, kind in results]


def summarise(rows: pd.DataFrame, by: str) -> pd.DataFrame:
    table = rows.groupby(by).agg(fields=("correct", "size"), exact=("correct", "mean"),
                                 errors=("errors", "sum"), characters=("characters", "sum"))
    table["char_error_rate"] = table.pop("errors") / table.pop("characters")
    return table
