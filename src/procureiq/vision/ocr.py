"""Find and read the text on a document image."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rapidocr import RapidOCR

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


class OcrReader:
    def __init__(self, straighten: bool = True, threads: int = -1):
        self.straighten = straighten
        # use_cls turns text it thinks is upside down. It misfires on short numbers: 99 was read as 66.
        self._engine = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False,
                                        "EngineConfig.onnxruntime.intra_op_num_threads": threads})

    def read(self, image: np.ndarray | Path | str) -> list[TextLine]:
        return list(self.read_page(image).lines)

    def read_page(self, image: np.ndarray | Path | str) -> Page:
        if not isinstance(image, np.ndarray):
            image = load_image(image)
        page, angle = deskew(image) if self.straighten else (image, 0.0)
        result = self._engine(page)
        lines = []
        for box, text, score in zip(*(() if result.boxes is None else (result.boxes, result.txts, result.scores))):
            points = map_points_back(box, image.shape, angle) if angle else np.asarray(box)
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            lines.append(TextLine(text, float(score), (float(x0), float(y0), float(x1), float(y1))))
        return Page(image.shape[1], image.shape[0], angle, tuple(lines))
