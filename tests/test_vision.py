import pytest

pytest.importorskip("rapidocr")
pytest.importorskip("torch")

import cv2
import numpy as np
import torch

from procureiq.vision.dataset import load_documents
from procureiq.vision.doctype import CLASSES, DocumentClassifier, build_model, type_from_text
from procureiq.vision.evaluate import score_document, text_in_box
from procureiq.vision.image import estimate_skew, load_image, rotate
from procureiq.vision.ocr import OcrReader, TextLine


@pytest.fixture(scope="module")
def documents(data_dir):
    return list(load_documents(data_dir))


@pytest.fixture(scope="module")
def clean(documents):
    return next(d for d in documents if not d.scanned)


@pytest.mark.parametrize("angle", [-4, -1.3, 0, 0.8, 3])
def test_skew_is_measured(clean, angle):
    assert estimate_skew(rotate(load_image(clean.image_path), angle)) == pytest.approx(-angle, abs=0.25)


def test_boxes_are_reported_on_the_original_image(documents):
    """A scan is straightened before reading, but the boxes must still line up with the tilted original."""
    scan = next(d for d in documents if d.scanned and abs(estimate_skew(load_image(d.image_path))) > 0.5)
    rows = score_document(scan, OcrReader(threads=2).read(scan.image_path))
    # Character errors, not exact fields: one misread comma is fine, but shifted boxes would miss most of the text.
    assert sum(r["errors"] for r in rows) / sum(r["characters"] for r in rows) < 0.05


def test_short_numbers_are_not_read_upside_down():
    page = np.full((200, 400, 3), 255, np.uint8)
    cv2.putText(page, "99", (150, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    assert [line.text for line in OcrReader(threads=2).read(page)] == ["99"]


def test_missing_text_counts_as_an_error(clean):
    rows = score_document(clean, [])
    assert not any(r["correct"] for r in rows)
    assert all(r["errors"] == r["characters"] for r in rows)


def test_text_in_box_ignores_neighbours():
    lines = [TextLine("right", 1, (60, 0, 100, 10)), TextLine("left", 1, (0, 0, 40, 10)), TextLine("below", 1, (0, 30, 40, 40))]
    assert text_in_box(lines, (0, 0, 100, 10)) == "left right"


@pytest.mark.parametrize("texts, expected", [
    (["SALES INVOICE", "Invoice No:"], "invoice"), (["PURCHASEORDER"], "purchase_order"),
    (["Quotation No:"], None), (["QUOTATION", "INVOICE"], None)])
def test_type_from_heading(texts, expected):
    assert type_from_text([TextLine(t, 1, (0, 0, 1, 1)) for t in texts]) == expected


def test_classifier_survives_saving(clean, tmp_path):
    torch.manual_seed(0)
    classifier = DocumentClassifier(build_model(pretrained=False), "cpu")
    classifier.save(tmp_path / "model.pt")
    kind, confidence = classifier.predict(clean.image_path)
    assert kind in CLASSES
    assert DocumentClassifier.load(tmp_path / "model.pt", "cpu").predict(clean.image_path) == (kind, pytest.approx(confidence))


def test_a_pdf_page_is_read_like_an_image(tmp_path):
    pytest.importorskip("pypdfium2")
    from PIL import Image

    from procureiq.vision.image import load_image
    Image.new("RGB", (595, 842), (200, 30, 30)).save(tmp_path / "page.PDF", "PDF")
    page = load_image(tmp_path / "page.PDF")
    assert abs(page.shape[0] - 1700) <= 1 and page.shape[2] == 3
    assert page[800, 600, 2] > 150 > page[800, 600, 0]  # blue, green, red
