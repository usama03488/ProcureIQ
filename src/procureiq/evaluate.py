"""Score findings against labels.csv (the answer key)."""
from pathlib import Path

import pandas as pd


def evaluate(findings, labels_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (precision and recall per rule, wrongly flagged purchases per legitimate variation)."""
    labels = pd.read_csv(labels_path, keep_default_na=False)
    found = {(f.purchase_id, f.rule) for f in findings}
    truth = {(r.purchase_id, r.exception_type) for r in labels.itertuples() if r.exception_type != "none"}
    rows = []
    for rule in sorted({r for _, r in found | truth}):
        f, t = {x for x in found if x[1] == rule}, {x for x in truth if x[1] == rule}
        rows.append(dict(rule=rule, planted=len(t), found=len(f), correct=len(f & t),
                         precision=len(f & t) / len(f) if f else 0.0, recall=len(f & t) / len(t) if t else 0.0))
    clean = labels[labels.exception_type == "none"]
    flagged = clean.purchase_id.isin({p for p, _ in found})
    alarms = flagged.groupby(clean.legit_variation).agg(purchases="size", wrongly_flagged="sum")
    return pd.DataFrame(rows), alarms
