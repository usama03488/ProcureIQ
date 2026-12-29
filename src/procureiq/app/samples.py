"""Draw a made-up quotation or invoice for an order, so the whole process can be tried without real documents."""
import importlib.util
import io
import random
from datetime import date
from functools import cache
from pathlib import Path

from ..workflow import quotation_totals

PROBLEMS = ("Correct", "Price too high", "Quantity too high", "Total does not add up")
GENERATOR = Path(__file__).resolve().parents[3] / "scripts" / "generate_data.py"


@cache
def _generator():
    spec = importlib.util.spec_from_file_location("generate_data", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(kind: str, supplier, number: str, day: date, lines: list[tuple[str, int, int]], po_id: str | None = None,
           problem: str = "Correct", poor: bool = False, seed: int = 0) -> bytes:
    """Return a JPEG. kind is quotation or invoice, and lines are (item, quantity, unit price)."""
    draw, r = _generator(), random.Random(seed)
    lines = list(lines)
    item, quantity, price = lines[0]
    if problem == "Price too high":
        lines[0] = item, quantity, price + max(2, price // 10)
    elif problem == "Quantity too high":
        lines[0] = item, quantity + max(1, quantity // 5), price
    subtotal, tax, total = quotation_totals({i: q for i, q, _ in lines}, {i: p for i, _, p in lines})
    if problem == "Total does not add up":
        total += max(100, total // 20)
    party = dict(name=supplier.name, city=supplier.city, tax_no=supplier.tax_no)
    layout = int(supplier.supplier_id.split("-")[1]) % len(draw.STYLES)
    image = draw.render(kind, party, number, day, lines, (subtotal, tax, total), po_id, layout, r)[0]
    if poor:
        image = draw.poor_scan(image, r)
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=85)
    return out.getvalue()
