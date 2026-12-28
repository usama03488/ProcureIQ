"""Find and read the text on a document image."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rapidocr import RapidOCR

from .image import deskew, load_image, map_points_back


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels on the original image


class OcrReader:
    def __init__(self, straighten: bool = True, threads: int = -1):
        self.straighten = straighten
        # use_cls turns text it thinks is upside down. It misfires on short numbers: 99 was read as 66.
        self._engine = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False,
                                        "EngineConfig.onnxruntime.intra_op_num_threads": threads})

    def read(self, image: np.ndarray | Path | str) -> list[TextLine]:
        if not isinstance(image, np.ndarray):
            image = load_image(image)
        page, angle = deskew(image) if self.straighten else (image, 0.0)
        result = self._engine(page)
        if result.boxes is None:
            return []
        lines = []
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            points = map_points_back(box, image.shape, angle) if angle else np.asarray(box)
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            lines.append(TextLine(text, float(score), (float(x0), float(y0), float(x1), float(y1))))
        return lines
