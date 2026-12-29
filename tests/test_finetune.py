import random
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rapidocr")
pytest.importorskip("torch")

from procureiq.vision.finetune import FONTS, HEIGHT, HELD_OUT_FONTS, _font_paths, _plan, damage, make_line
from procureiq.vision.ocr import OcrReader


def test_held_out_fonts_are_not_used_for_training():
    assert not set(FONTS) & set(HELD_OUT_FONTS)


def test_training_lines_are_repeatable():
    fonts = _font_paths(FONTS)
    if not fonts:
        pytest.skip("none of the training fonts are installed")
    (a, text_a), (b, text_b) = (make_line(random.Random(3), fonts) for _ in range(2))
    assert text_a == text_b and a.shape[0] == HEIGHT and np.array_equal(a, b)


def test_damage_keeps_the_size():
    page = np.full((40, 200), 255, np.uint8)
    for seed in range(20):
        assert damage(page, random.Random(seed)).shape == page.shape


def test_every_line_is_used_once_and_batches_stay_within_the_memory_limit():
    lines = [(np.zeros((HEIGHT, w), np.uint8), "x") for w in random.Random(0).choices(range(16, 1500), k=200)]
    plan = _plan(lines, 8, random.Random(1))
    assert sorted(i for group in plan for i in group) == list(range(200))
    assert all(len(g) == 1 or len(g) * max(320, max(lines[i][0].shape[1] for i in g)) <= 8 * 320 for g in plan)


class SecondOpinion:
    """Stands in for the tuned recogniser."""
    def __init__(self):
        self.lines_read = 0

    def crop_text_regions(self, page, boxes):
        self.lines_read += len(boxes)
        return boxes

    def recognize_txt(self, crops):
        return type("Result", (), dict(txts=["CHANGED"] * len(crops), scores=[0.9] * len(crops)))


@pytest.mark.parametrize("sure, expected", [(0.0, False), (1.01, True)])
def test_tuned_recogniser_only_reads_uncertain_lines(monkeypatch, sure, expected):
    import cv2
    monkeypatch.setattr("procureiq.vision.ocr.SURE", sure)
    monkeypatch.setattr("procureiq.vision.ocr.POOR", sure)
    page = np.full((200, 400, 3), 255, np.uint8)
    cv2.putText(page, "INVOICE", (100, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    reader = OcrReader(threads=2, tuned=None)
    reader._tuned = SecondOpinion()
    assert (reader.read(page)[0].text == "CHANGED") is expected
    assert bool(reader._tuned.lines_read) is expected


@pytest.mark.parametrize("scores, expected", [([0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 0), ([0.9, 0.9, 1.0], 2)])
def test_good_pages_keep_the_standard_reading(scores, expected):
    """One uncertain line on a clear page is left alone. On a poor page the uncertain lines are read again."""
    box = np.array([[10, 10], [90, 10], [90, 30], [10, 30]], dtype=np.float32)
    reader = OcrReader(straighten=False, threads=2, tuned=None)
    reader._engine = lambda page: SimpleNamespace(boxes=[box] * len(scores), txts=["Hamroz"] * len(scores), scores=scores)
    reader._tuned = SecondOpinion()
    reader.read(np.full((60, 120, 3), 255, np.uint8))
    assert reader._tuned.lines_read == expected
