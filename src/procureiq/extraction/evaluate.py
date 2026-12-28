"""Score extracted documents against the labels."""
import re

import pandas as pd

from .document import LABELS, LINE_LABELS


def _same(expected, found):
    if isinstance(expected, str) and isinstance(found, str):
        # OCR loses some spaces and capitals; neither changes what a name or number refers to.
        expected, found = (re.sub(r"\s", "", t).casefold() for t in (expected, found))
    return found is not None and expected == found


def score(labelled, extracted) -> list[dict]:
    """One row per labelled value, plus one for each extra line item that is not on the document."""
    rows = []

    def add(name, expected, found):
        rows.append(dict(document_id=labelled.document_id, document_type=labelled.document_type, layout=labelled.layout,
                         scanned=labelled.scanned, field=name, expected=expected, found=found,
                         correct=_same(expected, found)))

    for name in LABELS:
        if name not in LINE_LABELS and name in labelled.fields:
            add(name, labelled.fields[name].value, getattr(extracted, name))
    n = 0
    while f"line{n + 1}_item" in labelled.fields:
        line = extracted.lines[n] if n < len(extracted.lines) else None
        for name in LINE_LABELS:
            add(name, labelled.fields[f"line{n + 1}_{name}"].value, getattr(line, name, None))
        n += 1
    for _ in extracted.lines[n:]:
        add("extra line", None, "extra")
    return rows


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    order = [x for x in (*LABELS, "extra line") if x in set(rows.field)]
    return rows.groupby("field").correct.agg(values="size", accuracy="mean").loc[order]


def documents_right(rows: pd.DataFrame) -> float:
    """Share of documents with every value correct."""
    return rows.groupby("document_id").correct.all().mean()
