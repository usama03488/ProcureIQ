"""Find and read the text on a document image."""
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from rapidocr import EngineType, ModelType, RapidOCR

from .. import config
from .image import deskew, load_image, map_points_back, map_points_upright


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels on the original image


@dataclass(frozen=True)
class Page:
    width: int
    height: int
    angle: float  # degrees the page was turned to straighten it
    lines: tuple[TextLine, ...]
    poor: bool = False  # the standard reader was unsure overall, so values may be misread

    def upright_lines(self) -> list[TextLine]:
        """The same text with boxes placed as on the straightened page, so table rows are level."""
        if not self.angle:
            return list(self.lines)
        lines = []
        for line in self.lines:
            x0, y0, x1, y1 = line.bbox
            x, y = map_points_upright(np.array([[(x0 + x1) / 2, (y0 + y1) / 2]]), (self.height, self.width), self.angle)[0]
            # A tilted line has a taller, wider box than its text. Undo that to recover the real text height.
            c, t = np.cos(np.radians(self.angle)), abs(np.sin(np.radians(self.angle)))
            w, h = x1 - x0, y1 - y0
            w, h = (w * c - h * t) / (c * c - t * t) / 2, (h * c - w * t) / (c * c - t * t) / 2
            lines.append(TextLine(line.text, line.confidence, (float(x - w), float(y - h), float(x + w), float(y + h))))
        return lines


POOR = 0.94            # pages that average below this are poor scans. Unusual designs score higher and are not
SURE = 0.98            # on poor pages, the tuned recogniser re-reads each line below this
SMALL, ENLARGED = 1000, 1600  # pixels. Images whose longest side is below the first are enlarged to the second
MIN_CONFIDENCE = 0.5   # lines both are this unsure about are dropped
BASE_MODEL = "PP-OCRv6_rec_{size}"  # RapidOCR works out the network from this file name


def tuned_engine(folder: Path, gpu: bool = False) -> RapidOCR | None:
    """The recogniser fine-tuned by train-ocr, or None if there isn't one."""
    characters = Path(folder) / "ppocrv6_dict.txt"  # RapidOCR downloads this if it is not here
    keys = {"Rec.rec_keys_path": str(characters)} if characters.exists() else {}
    for size in ("medium", "small"):
        path = Path(folder) / f"{BASE_MODEL.format(size=size)}.pth"
        if path.exists():
            return RapidOCR(params={"Global.log_level": "error", "EngineConfig.torch.use_cuda": gpu,
                                    "Rec.engine_type": EngineType.TORCH, "Rec.model_type": ModelType(size),
                                    "Rec.model_path": str(path)} | keys)
    return None


class OcrReader:
    def __init__(self, straighten: bool = True, threads: int = -1, tuned: Path | None = config.OCR_MODEL_DIR, gpu: bool = False):
        self.straighten = straighten
        if threads > 0:
            torch.set_num_threads(threads)
        # use_cls turns text it thinks is upside down. It misfires on short numbers: 99 was read as 66.
        self._engine = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Global.text_score": 0.0,
                                        "EngineConfig.onnxruntime.intra_op_num_threads": threads})
        # The tuned recogniser is much better on poor scans but misspells names on good ones, so it only re-reads
        # uncertain lines, and only on pages that are poor overall.
        self._tuned = tuned_engine(tuned, gpu) if tuned else None

    def read(self, image: np.ndarray | Path | str) -> list[TextLine]:
        return list(self.read_page(image).lines)

    def read_page(self, image: np.ndarray | Path | str) -> Page:
        if not isinstance(image, np.ndarray):
            image = load_image(image)
        scale = ENLARGED / max(image.shape[:2]) if max(image.shape[:2]) < SMALL else 1.0
        if scale > 1:
            page = self._read_full_size(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
            lines = tuple(replace(line, bbox=tuple(v / scale for v in line.bbox)) for line in page.lines)
            return replace(page, width=image.shape[1], height=image.shape[0], lines=lines)
        return self._read_full_size(image)

    def _read_full_size(self, image: np.ndarray) -> Page:
        page, angle = deskew(image) if self.straighten else (image, 0.0)
        result = self._engine(page)
        lines = []
        boxes, texts, scores = ([], [], []) if result.boxes is None else (
            result.boxes, list(result.txts), list(result.scores))
        poor = not scores or bool(np.mean(scores) < POOR)
        unsure = [i for i, score in enumerate(scores) if poor and score < SURE]
        if self._tuned and unsure:
            again = self._tuned.recognize_txt(self._tuned.crop_text_regions(page, [boxes[i] for i in unsure]))
            for i, text, score in zip(unsure, again.txts, again.scores):
                texts[i], scores[i] = text, score
        for box, text, score in zip(boxes, texts, scores):
            if score < MIN_CONFIDENCE or not text.strip():
                continue
            points = map_points_back(box, image.shape, angle) if angle else np.asarray(box)
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            lines.append(TextLine(text, float(score), (float(x0), float(y0), float(x1), float(y1))))
        return Page(image.shape[1], image.shape[0], angle, tuple(lines), poor)
