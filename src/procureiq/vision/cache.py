"""Save OCR results, so field extraction can be trained and tested without reading every image again."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ocr import OcrReader, Page, TextLine

_reader = None


def _start():
    global _reader
    _reader = OcrReader(threads=2)


def _read(path):
    page = _reader.read_page(path)
    return dict(width=page.width, height=page.height, angle=page.angle,
                lines=[[line.text, round(line.confidence, 3), [round(v, 1) for v in line.bbox]] for line in page.lines])


def load_cache(path: Path) -> dict[str, Page]:
    if not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as rows:
        return {r["document_id"]: Page(r["width"], r["height"], r["angle"],
                                       tuple(TextLine(t, c, tuple(b)) for t, c, b in r["lines"]))
                for r in map(json.loads, rows)}


def build_cache(documents, path: Path, workers: int = 6, again: bool = False, log=print) -> int:
    """Read the documents that are not in the cache yet. Safe to stop and run again.

    Use again=True after changing the OCR, to replace what was read before.
    """
    if again:
        Path(path).unlink(missing_ok=True)
    done = load_cache(path).keys()
    todo = [d for d in documents if d.document_id not in done]
    if not todo:
        return 0
    with ProcessPoolExecutor(workers, initializer=_start) as pool, open(path, "a", encoding="utf-8") as out:
        for n, (document, page) in enumerate(zip(todo, pool.map(_read, [d.image_path for d in todo])), 1):
            out.write(json.dumps({"document_id": document.document_id} | page) + "\n")
            out.flush()
            if n % 100 == 0:
                log(f"{n}/{len(todo)}")
    return len(todo)
