"""Load and straighten document images."""
import threading
from pathlib import Path

import cv2
import numpy as np

MAX_SKEW = 5.0   # degrees searched either way
MIN_SKEW = 0.15  # smaller tilts are left alone

PDF_SIDE = 1700  # pixels on the longer side of a page drawn from a PDF: about 145 dots per inch for A4
_pdf_lock = threading.Lock()  # the PDF library handles one file at a time


def load_pdf(data: bytes) -> tuple[np.ndarray, int]:
    """Draw the first page of a PDF. Returns (BGR image, number of pages)."""
    import pypdfium2

    with _pdf_lock:
        try:
            document = pypdfium2.PdfDocument(data)
        except pypdfium2.PdfiumError as error:
            raise ValueError("This PDF cannot be opened. It may be damaged or need a password.") from error
        try:
            page = document[0]
            return page.render(scale=PDF_SIDE / max(page.get_size()), rev_byteorder=False).to_numpy()[:, :, :3].copy(), len(document)
        finally:
            document.close()


def load_image(path: Path) -> np.ndarray:
    """Read an image as BGR. Goes through numpy because cv2.imread fails on some Windows paths."""
    if Path(path).suffix.lower() == ".pdf":
        return load_pdf(Path(path).read_bytes())[0]
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Not a readable image: {path}")
    return image


def _rotation(shape, angle: float) -> np.ndarray:
    height, width = shape[:2]
    return cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate anticlockwise by angle degrees, keeping the size and filling with white."""
    height, width = image.shape[:2]
    return cv2.warpAffine(image, _rotation(image.shape, angle), (width, height), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def estimate_skew(image: np.ndarray) -> float:
    """Angle that straightens the page: the one where text rows line up into the sharpest horizontal bands."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 800 / max(gray.shape))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    height, width = ink.shape

    def sharpness(angle):
        rows = cv2.warpAffine(ink, _rotation(ink.shape, angle), (width, height)).sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(rows)).sum())

    coarse = max(np.arange(-MAX_SKEW, MAX_SKEW + 0.01, 0.5), key=sharpness)
    return float(max(np.arange(coarse - 0.5, coarse + 0.51, 0.1), key=sharpness))


def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (straightened image, angle applied)."""
    angle = estimate_skew(image)
    if abs(angle) < MIN_SKEW:
        return image, 0.0
    return rotate(image, angle), angle


def map_points_back(points: np.ndarray, shape, angle: float) -> np.ndarray:
    """Convert points on a straightened image to positions on the original."""
    inverse = cv2.invertAffineTransform(_rotation(shape, angle))
    return np.asarray(points) @ inverse[:, :2].T + inverse[:, 2]


def map_points_upright(points: np.ndarray, shape, angle: float) -> np.ndarray:
    """Convert points on the original image to positions on the straightened one."""
    matrix = _rotation(shape, angle)
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]
