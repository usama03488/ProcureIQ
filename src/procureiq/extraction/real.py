"""Score extraction on real invoices, using answers written by hand in labels.json beside the images.

For each header field, labels.json lists every acceptable value. An empty list means the invoice does not show the
field, so nothing should be reported. A field that is left out is not scored, because the right answer is debatable.
"""
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from .document import LINE_LABELS
from .parse import parse_date, parse_number

SIMILAR = 90  # out of 100, for names. Numbers and dates must match exactly


@dataclass(frozen=True)
class RealInvoice:
    path: Path
    group: str  # images of the same invoice share a group, and must never be split between training and testing
    fields: dict[str, list]
    lines: list[dict]


def load_real(folder: Path) -> list[RealInvoice]:
    """folder holds the images and labels.json. To use another answer file beside the images, give that file instead."""
    answers = Path(folder) if Path(folder).suffix == ".json" else Path(folder) / "labels.json"
    labels = json.loads(answers.read_text(encoding="utf-8"))
    return [RealInvoice(answers.parent / name, x["group"], x["fields"], x["lines"]) for name, x in labels.items()]


def _plain(text) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def same(name: str, expected, found) -> bool:
    if found is None:
        return False
    if name == "supplier_name":
        return fuzz.ratio(_plain(expected), _plain(found)) >= SIMILAR
    if name == "item":  # a printed description may follow the item's name
        a, b = _plain(expected), _plain(found)
        return fuzz.ratio(a, b[:len(a)]) >= SIMILAR
    if name == "document_date":
        return expected == found
    if name in ("document_no", "po_ref"):
        return _plain(expected) == _plain(found)
    return abs(expected - found) < 0.005


def _align(expected: list[dict], found: list):
    """Pair lines in order so that the most values agree. One extra or missing line then costs only itself."""
    def agree(line, other):
        return sum(line[k] is not None and same(k, line[k], getattr(other, k)) for k in LINE_LABELS)

    best = [[(0, None)] * (len(found) + 1) for _ in range(len(expected) + 1)]
    for i in range(1, len(expected) + 1):
        for j in range(1, len(found) + 1):
            both = agree(expected[i - 1], found[j - 1])
            best[i][j] = max((best[i - 1][j][0], "up"), (best[i][j - 1][0], "left"),
                             (best[i - 1][j - 1][0] + both, "pair") if both else (-1, ""), key=lambda x: x[0])
    partner, i, j = {}, len(expected), len(found)
    while i and j:
        step = best[i][j][1]
        if step == "pair":
            partner[i - 1] = j - 1
        i, j = i - (step != "left"), j - (step != "up")
    return ([(line, found[partner[n]] if n in partner else None) for n, line in enumerate(expected)],
            [x for n, x in enumerate(found) if n not in partner.values()])


def score_real(invoice: RealInvoice, document) -> list[dict]:
    """One row per value. kind is shown (on the invoice) or absent (should have been left empty)."""
    rows = []

    def add(field, answers, found):
        right = any(same(field, a, found) for a in answers) if answers else found is None
        rows.append(dict(image=invoice.path.name, group=invoice.group, field=field, kind="shown" if answers else "absent",
                         expected=answers[0] if answers else None, found=found, correct=right))

    for field, answers in invoice.fields.items():
        add(field, answers, getattr(document, field))
    pairs, extras = _align(invoice.lines, document.lines)
    for line, found in pairs:
        for field in LINE_LABELS:
            add(field, [] if line[field] is None else [line[field]], getattr(found, field, None))
    for extra in extras:
        rows.append(dict(image=invoice.path.name, group=invoice.group, field="extra line", kind="absent", expected=None,
                         found=extra.item, correct=False))
    return rows


def summarise_real(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    shown, absent = frame[frame.kind == "shown"], frame[frame.kind == "absent"]
    return pd.DataFrame({"shown": shown.groupby("field").size(), "read correctly": shown.groupby("field").correct.sum(),
                         "accuracy": shown.groupby("field").correct.mean().round(3),
                         "not shown but reported": (~absent.correct.astype(bool)).groupby(absent.field).sum()}).fillna(
        {"shown": 0, "read correctly": 0, "not shown but reported": 0})


def label_words(invoice: RealInvoice, words) -> list[str]:
    """Give each word on the page its field, by finding the answers in the text. Used to train on real invoices."""
    labels = ["other"] * len(words)
    plain = [_plain(w.text) for w in words]
    middle = [(w.bbox[1] + w.bbox[3]) / 2 for w in words]

    def number_is(k, value):
        found = parse_number(words[k].text)
        if found is None:
            return False
        digits, wanted = re.sub(r"\D", "", words[k].text), re.sub(r"\D", "", f"{value:.2f}")
        return abs(found - value) < 0.005 or digits[1:] == wanted  # a currency sign is sometimes read as a digit

    def find(target, start, least, stop=len(words)):
        """(first word, how many) of the unlabelled text from start on that is most like the target, or None."""
        best = (least, 0, 0)
        for k in range(start, stop):
            joined = ""
            for n in range(k, min(stop, k + 14)):
                if labels[n] != "other" or len(joined) > len(target) + 6:
                    break
                joined += plain[n]
                best = max(best, (fuzz.ratio(joined, target), -k, k - n - 1))  # ties: the earliest, then the shortest
        return (-best[1], -best[2]) if best[2] else None

    def mark(k, name, count=1):
        for n in range(k, k + count):
            labels[n] = name
        if count == 1 and k and re.fullmatch(r"(rs\.?|pkr|[$€£₹])", words[k - 1].text, re.IGNORECASE):
            labels[k - 1] = name

    # The table first: each line's name, then the numbers beside it.
    position = 0
    for line in invoice.lines:
        found = find(_plain(line["item"]), position, 80)
        if found is None:
            continue
        start, count = found
        mark(start, "item", max(count, 1))
        height = words[start].bbox[3] - words[start].bbox[1]
        row = [k for k in range(len(words)) if labels[k] == "other" and abs(middle[k] - middle[start]) < 0.8 * height]
        right = [k for k in row if words[k].bbox[0] > words[start].bbox[0]]
        for name, order in (("amount", -1), ("unit_price", -1), ("quantity", 1)):
            if line[name] is not None:
                fits = [k for k in right if labels[k] == "other" and number_is(k, line[name])] or (
                    [k for k in row if labels[k] == "other" and number_is(k, line[name])])
                if fits:
                    mark(sorted(fits, key=lambda k: words[k].bbox[0])[::order][0], name)
        position = max([start + count, *(k + 1 for k in row if labels[k] != "other")])
    after = position
    for name in ("subtotal", "tax", "total"):
        for value in invoice.fields.get(name, []):
            fits = [k for k in range(len(words)) if labels[k] == "other" and number_is(k, value)]
            if fits:
                k = next((k for k in fits if k >= after), fits[0])
                mark(k, name)
                after = max(after, k + 1)
                break
    for name in ("document_no", "po_ref", "supplier_name"):
        for value in invoice.fields.get(name, []):
            found = find(_plain(value), 0, 78)
            if found is None and name == "supplier_name":  # stacked: each word on its own line
                parts = [k for k in range(len(words) // 3) if plain[k] and plain[k] in [_plain(x) for x in value.split()]]
                for k in parts[:len(value.split())]:
                    mark(k, name)
            elif found:
                mark(found[0], name, found[1])
            if name in labels:
                break
    for value in invoice.fields.get("document_date", []):
        spans = [(k, n) for k in range(len(words)) for n in (1, 2, 3) if k + n <= len(words)
                 and labels[k] == "other" and parse_date(" ".join(w.text for w in words[k:k + n])) == value]
        if spans:
            k = spans[0][0]
            k, n = max((s for s in spans if s[0] < k + 3 and s[0] + s[1] <= k + 3), key=lambda s: (s[0], -s[1]))
            mark(k, "document_date", n)
            break
    return labels


def training_rows(invoices, pages, longest: int = 250) -> list:
    """The invoices in the form the field model trains on. Long pages are cut in half, because the model has a limit."""
    from .model import page_words

    rows = []
    for invoice in invoices:
        page = pages[invoice.path.name]
        words = page_words(page)
        labels = label_words(invoice, words)
        half = len(words) if len(words) <= longest else len(words) // 2
        rows += [(words[k:k + half + 1], (page.width, page.height), labels[k:k + half + 1]) for k in range(0, len(words), half + 1)]
    return rows


def add_real(start: Path, invoices, pages, other, validation, copies: int = 12, epochs: int = 1,
             learning_rate: float = 2e-5, seed: int = 0, log=print):
    """Train the model saved in start further on real invoices, mixed with other rows so it does not forget those.

    Each invoice is used several times, shifted and stretched differently each time.
    """
    from .model import FieldTagger, fit

    return fit(FieldTagger.load(start), training_rows(invoices, pages) * copies + list(other), validation, epochs,
               learning_rate, seed=seed, log=log)


def folds(invoices, count: int = 5, seed: int = 0) -> list[list[RealInvoice]]:
    """Share the invoices out, keeping pictures of the same invoice together."""
    groups = sorted({i.group for i in invoices})
    random.Random(seed).shuffle(groups)
    return [[i for i in invoices if groups.index(i.group) % count == k] for k in range(count)]


def score_pages(invoices, pages, tagger) -> list[dict]:
    from .pipeline import extract_pages

    results = extract_pages([pages[i.path.name] for i in invoices], tagger)
    return [row for i, (document, _) in zip(invoices, results) for row in score_real(i, document)]


def share_right(rows) -> float:
    """Share of the values shown on the invoices that were read correctly."""
    shown = [row["correct"] for row in rows if row["kind"] == "shown"]
    return sum(map(bool, shown)) / len(shown)
