"""Layout-aware language model that labels each word on a page, using the word and where it is.

LayoutLM (v1) is used because its licence is MIT. LayoutLMv3 is non-commercial.
"""
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer, LayoutLMForTokenClassification

from ..config import PRETRAINED_DIR
from .document import LABELS, Tag

BASE_MODEL = "microsoft/layoutlm-base-uncased"
CLASSES = ("other", *LABELS)
IGNORE = -100
OVERLAP = 40  # words shared by neighbouring pieces of a long page


@dataclass(frozen=True)
class Word:
    text: str
    bbox: tuple[float, float, float, float]           # on the straightened page
    original_bbox: tuple[float, float, float, float]  # on the image as supplied
    confidence: float = 1.0


def page_words(page) -> list[Word]:
    """Split OCR lines into words, sharing out each line's width by length. Reading order: rows, then left to right."""
    pairs = sorted(zip(page.upright_lines(), page.lines), key=lambda p: (p[0].bbox[1] + p[0].bbox[3]) / 2)
    rows = []
    for upright, original in pairs:
        y, height = (upright.bbox[1] + upright.bbox[3]) / 2, upright.bbox[3] - upright.bbox[1]
        if rows and y - rows[-1][0] < 0.5 * height:
            rows[-1][1].append((upright, original))
        else:
            rows.append((y, [(upright, original)]))
    words = []
    for _, row in rows:
        for upright, original in sorted(row, key=lambda p: p[0].bbox[0]):
            start = 0
            for text in upright.text.split():
                start = upright.text.index(text, start)
                a, b = start / len(upright.text), (start + len(text)) / len(upright.text)
                boxes = [(x0 + a * (x1 - x0), y0, x0 + b * (x1 - x0), y1)
                         for x0, y0, x1, y1 in (upright.bbox, original.bbox)]
                words.append(Word(text, *boxes, upright.confidence))
                start += len(text)
    return words


def word_labels(words, fields, margin: float = 4) -> list[str]:
    """Label each word with the annotated field its centre is in.

    Overlap is not used because OCR boxes have a wide margin: often twice the height of the text.
    """
    labels = []
    for word in words:
        x, y = (word.original_bbox[0] + word.original_bbox[2]) / 2, (word.original_bbox[1] + word.original_bbox[3]) / 2
        name = next((n for n, f in fields.items() if f.bbox[0] - margin <= x <= f.bbox[2] + margin
                     and f.bbox[1] - margin <= y <= f.bbox[3] + margin), "other")
        name = re.sub(r"^line\d+_", "", name)
        labels.append(name if name in CLASSES else "other")  # buyer_name is not needed
    return labels


class FieldTagger:
    def __init__(self, model, tokenizer, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "FieldTagger":
        return cls(LayoutLMForTokenClassification.from_pretrained(path), AutoTokenizer.from_pretrained(path), device)

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def encode(self, pages: list[list[Word]], sizes, labels=None, jitter: random.Random | None = None):
        """Return (model inputs, label ids, word index of each token)."""
        batch = self.tokenizer([[w.text for w in words] for words in pages], is_split_into_words=True,
                               padding=True, truncation=True, max_length=512, return_tensors="pt")
        boxes = torch.zeros((*batch["input_ids"].shape, 4), dtype=torch.long)
        targets = torch.full(batch["input_ids"].shape, IGNORE)
        index = []
        for i, (words, (width, height)) in enumerate(zip(pages, sizes)):
            # Training pages are shifted and stretched a little, so exact positions are not memorised.
            sx, sy = (jitter.uniform(0.9, 1.1), jitter.uniform(0.85, 1.15)) if jitter else (1, 1)
            dx, dy = (jitter.uniform(-40, 40), jitter.uniform(-40, 40)) if jitter else (0, 0)
            index.append(batch.word_ids(i))
            previous = None
            for t, w in enumerate(index[-1]):
                if w is None:
                    continue
                x0, y0, x1, y1 = words[w].bbox
                boxes[i, t] = torch.tensor([min(1000, max(0, round(v))) for v in (
                    x0 / width * 1000 * sx + dx, y0 / height * 1000 * sy + dy,
                    x1 / width * 1000 * sx + dx, y1 / height * 1000 * sy + dy)])
                if labels and w != previous:  # only the first part of each word is scored
                    targets[i, t] = CLASSES.index(labels[i][w])
                previous = w
        inputs = {k: batch[k].to(self.device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        return inputs | {"bbox": boxes.to(self.device)}, targets.to(self.device), index

    @torch.inference_mode()
    def tag(self, pages, batch_size: int = 16) -> list[list[Tag]]:
        self.model.eval()
        results = []
        for start in range(0, len(pages), batch_size):
            part = pages[start:start + batch_size]
            words, sizes = [page_words(p) for p in part], [(p.width, p.height) for p in part]
            labels = [{} for _ in part]  # word number to label
            pieces = [(i, 0) for i in range(len(part))]
            while pieces:  # a page with too many words for the model is read in overlapping pieces
                inputs, _, index = self.encode([words[i][start:] for i, start in pieces], [sizes[i] for i, _ in pieces])
                predicted, more = self.model(**inputs).logits.argmax(-1).cpu(), []
                for row, (i, start) in enumerate(pieces):
                    for t, w in enumerate(index[row]):
                        if w is not None:
                            labels[i].setdefault(w + start, CLASSES[int(predicted[row, t])])
                    end = max(labels[i], default=-1) + 1
                    if start < end < len(words[i]):
                        more.append((i, max(start + 1, end - OVERLAP)))
                pieces = more
            results += [[Tag(label, page[w].text, page[w].bbox, page[w].confidence)
                         for w, label in sorted(found.items()) if label != "other"] for page, found in zip(words, labels)]
        return results


def prepare(documents, pages):
    """Return (words, page size, label of each word) for each document."""
    rows = []
    for d in documents:
        page = pages[d.document_id]
        words = page_words(page)
        rows.append((words, (page.width, page.height), word_labels(words, d.fields)))
    return rows


@torch.inference_mode()
def loss_and_accuracy(tagger: FieldTagger, prepared, batch_size: int = 16) -> dict:
    """Cross-entropy loss per word, share of words labelled correctly, and the same without the easy 'other' words."""
    tagger.model.eval()
    loss, right, count, field_right, fields = 0.0, 0, 0, 0, 0
    for start in range(0, len(prepared), batch_size):
        words, sizes, labels = zip(*prepared[start:start + batch_size])
        inputs, targets, _ = tagger.encode(words, sizes, labels)
        output = tagger.model(**inputs, labels=targets)
        scored, named = targets != IGNORE, targets > 0
        correct = output.logits.argmax(-1) == targets
        loss += float(output.loss) * int(scored.sum())
        right, count = right + int(correct[scored].sum()), count + int(scored.sum())
        field_right, fields = field_right + int(correct[named].sum()), fields + int(named.sum())
    return {"loss": loss / count, "accuracy": right / count, "field accuracy": field_right / max(fields, 1), "words": count}


def train(train_docs, validation_docs, pages, epochs: int = 2, learning_rate: float = 5e-5, batch_size: int = 8,
          weight_decay: float = 0.01, warmup: float = 0.1, seed: int = 0, log=print, extra=()) -> FieldTagger:
    """Fine-tune LayoutLM, keeping the epoch with the lowest validation loss.

    extra adds rows that are already labelled, in the form prepare returns.
    """
    torch.manual_seed(seed)
    training, validation = prepare(train_docs, pages) + list(extra), prepare(validation_docs, pages)
    model = LayoutLMForTokenClassification.from_pretrained(
        BASE_MODEL, cache_dir=PRETRAINED_DIR, num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)})
    tagger = FieldTagger(model, AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=PRETRAINED_DIR))
    return fit(tagger, training, validation, epochs, learning_rate, batch_size, weight_decay, warmup, seed, log)


def _batches(rows, size, rng):
    """Batches of pages with a similar number of words, in random order, so little time goes on padding."""
    rows = sorted(rng.sample(rows, len(rows)), key=lambda row: len(row[0]) // 25)
    batches = [rows[k:k + size] for k in range(0, len(rows), size)]
    rng.shuffle(batches)
    return batches


def fit(tagger: FieldTagger, training, validation, epochs: int = 2, learning_rate: float = 5e-5, batch_size: int = 8,
        weight_decay: float = 0.01, warmup: float = 0.1, seed: int = 0, log=print) -> FieldTagger:
    """Train on labelled rows, starting from the tagger's present weights."""
    model, rng = tagger.model, random.Random(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps = epochs * -(-len(training) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, learning_rate, total_steps=steps, pct_start=warmup)
    best, best_weights = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in _batches(training, batch_size, rng):
            words, sizes, labels = zip(*batch)
            inputs, targets, _ = tagger.encode(words, sizes, labels, rng)
            loss = model(**inputs, labels=targets).loss
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        result = loss_and_accuracy(tagger, validation)
        log(f"epoch {epoch}: validation loss {result['loss']:.4f}, words labelled correctly {result['accuracy']:.4f}")
        if result["loss"] < best:
            best = result["loss"]
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    model.eval()
    return tagger
