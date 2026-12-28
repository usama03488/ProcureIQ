"""Labelled document images, for training and testing the document readers."""
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Field:
    text: str                                # as printed, e.g. "07.02.2025"
    value: str | int                         # normalised, e.g. "2025-02-07"
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


@dataclass(frozen=True)
class LabelledDocument:
    image_path: Path
    document_id: str
    document_type: str  # quotation, purchase_order or invoice
    purchase_id: str
    split: str          # train, validation or test
    layout: int
    scanned: bool
    width: int
    height: int
    fields: dict[str, Field]


def load_documents(data_dir: Path, split: str | None = None,
                   document_type: str | None = None) -> Iterator[LabelledDocument]:
    data_dir = Path(data_dir)
    with open(data_dir / "annotations.jsonl", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if split not in (None, row["split"]) or document_type not in (None, row["document_type"]):
                continue
            fields = {k: Field(v["text"], v["value"], tuple(v["bbox"])) for k, v in row.pop("fields").items()}
            yield LabelledDocument(image_path=data_dir / row.pop("file"), fields=fields, **row)


# To test on another dataset, write a function that yields LabelledDocument and add it here.
# Leave out fields the dataset does not label; only labelled fields are scored.
DATASETS = {"procureiq": load_documents}
