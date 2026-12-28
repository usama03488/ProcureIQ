"""Command line: procureiq import | check | evaluate | train-doctype | evaluate-vision | read"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from . import config
from .checks import run_checks
from .evaluate import evaluate
from .importer import import_records
from .models import make_engine


# Vision imports stay inside the functions so the other commands start fast and work without the vision packages.
def train_doctype(args) -> int:
    from .vision.dataset import load_documents
    from .vision.doctype import train

    def documents(split):
        return [d for d in load_documents(args.data, split) if d.layout != args.exclude_layout]

    train(documents("train"), documents("validation"), args.epochs).save(args.out)
    print(f"Saved {args.out}")
    return 0


def evaluate_vision(args) -> int:
    from .vision.dataset import DATASETS
    from .vision.doctype import CLASSES, DocumentClassifier, load_tensors
    from .vision.evaluate import evaluate_ocr, summarise

    documents = [d for d in DATASETS[args.dataset](args.data, None if args.split == "all" else args.split) if args.layout in (None, d.layout)]
    if not documents:
        print("No documents match.", file=sys.stderr)
        return 1
    types = [d.document_type for d in documents]
    print(f"{len(documents)} documents")
    if not args.types_only:
        rows, headings = evaluate_ocr(documents, not args.no_straighten, args.workers)
        print("\nText reading, clean and scanned:")
        print(summarise(rows, "scanned").to_string(float_format="{:.4f}".format))
        print("\nText reading by field:")
        print(summarise(rows, "field").to_string(float_format="{:.4f}".format))
        if args.errors:
            rows[~rows.correct].to_csv(args.errors, index=False)
        correct = sum(a == b for a, b in zip(types, headings))
        print(f"\nDocument type from the printed heading: {correct}/{len(types)} correct")
    if args.model.exists():
        images, _ = load_tensors(documents)
        guesses = [CLASSES[i] for i in DocumentClassifier.load(args.model).probabilities(images).argmax(1)]
        print(f"Document type from the image model:     {sum(a == b for a, b in zip(types, guesses))}/{len(types)} correct")
        for (actual, guess), count in Counter((a, b) for a, b in zip(types, guesses) if a != b).items():
            print(f"  {count} x {actual} read as {guess}")
    else:
        print(f"No image model at {args.model}; run train-doctype first.")
    return 0


def read(args) -> int:
    from .vision.doctype import DocumentClassifier, type_from_text
    from .vision.ocr import OcrReader

    lines = OcrReader().read(args.image)
    print(f"Type from heading: {type_from_text(lines) or 'not found'}")
    if args.model.exists():
        kind, confidence = DocumentClassifier.load(args.model).predict(args.image)
        print(f"Type from image model: {kind} ({confidence:.0%})")
    for line in lines:
        print(f"{line.confidence:.2f}  {line.text}")
    return 0


VISION_COMMANDS = {"train-doctype": train_doctype, "evaluate-vision": evaluate_vision, "read": read}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="procureiq")
    parser.add_argument("--db", default=config.DATABASE_URL, help="database URL")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("import", help="load the CSV records")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p.add_argument("--reset", action="store_true", help="replace the data already in the database")
    p = commands.add_parser("check", help="run the control checks")
    p.add_argument("--out", type=Path, help="also write the findings to this CSV file")
    p = commands.add_parser("evaluate", help="score the checks against labels.csv")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p = commands.add_parser("train-doctype", help="train the document type classifier")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p.add_argument("--out", type=Path, default=config.DOCTYPE_MODEL)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--exclude-layout", type=int, help="leave a layout out, to test on it later")
    p = commands.add_parser("evaluate-vision", help="score text reading and document type")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p.add_argument("--dataset", default="procureiq", help="dataset format, see vision/dataset.py")
    p.add_argument("--split", default="test", choices=["train", "validation", "test", "all"])
    p.add_argument("--layout", type=int, help="score only this layout")
    p.add_argument("--model", type=Path, default=config.DOCTYPE_MODEL)
    p.add_argument("--no-straighten", action="store_true", help="read scans without straightening them")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--types-only", action="store_true", help="score the image model only, without reading text")
    p.add_argument("--errors", type=Path, help="write misread fields to this CSV file")
    p = commands.add_parser("read", help="read one document image")
    p.add_argument("image", type=Path)
    p.add_argument("--model", type=Path, default=config.DOCTYPE_MODEL)
    args = parser.parse_args(argv)
    if args.command in VISION_COMMANDS:
        sys.stdout.reconfigure(errors="replace")  # misread text can contain letters a Windows console cannot print
        return VISION_COMMANDS[args.command](args)
    engine = make_engine(args.db)

    if args.command == "import":
        try:
            counts = import_records(engine, args.data / "records", args.reset)
        except (RuntimeError, ValueError, FileNotFoundError) as error:
            print(f"Import failed: {error}", file=sys.stderr)
            return 1
        for table, count in counts.items():
            print(f"{table:22}{count:>8,}")
        return 0

    findings = run_checks(engine)
    if args.command == "check":
        for rule, count in Counter(f.rule for f in findings).most_common():
            print(f"{rule:24}{count:>6,}")
        print(f"{len(findings):,} findings on {len({f.purchase_id for f in findings}):,} purchases")
        if args.out:
            with open(args.out, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["purchase_id", "rule", "message", "records"])
                writer.writerows([f.purchase_id, f.rule, f.message, " ".join(f.records)] for f in findings)
        return 0

    scores, alarms = evaluate(findings, args.data / "records" / "labels.csv")
    print(scores.to_string(index=False, float_format="{:.3f}".format))
    print("\nCorrect purchases wrongly flagged:")
    print(alarms.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
