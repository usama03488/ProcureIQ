"""Command line: procureiq import | check | evaluate | train-ocr | train-doctype | evaluate-vision | read |
read-all | train-fields | evaluate-fields | extract | evaluate-real | train-real |
match | evaluate-matching | evaluate-questions |
verify | evaluate-verification"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import config
from .checks import run_checks
from .evaluate import evaluate
from .importer import import_records
from .models import make_engine


# Model imports stay inside the functions so the other commands start fast and work without the model packages.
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
        images, truth = load_tensors(documents)
        probabilities = DocumentClassifier.load(args.model).probabilities(images)
        guesses = [CLASSES[i] for i in probabilities.argmax(1)]
        loss = -probabilities[range(len(truth)), truth].clamp_min(1e-9).log().mean()
        print(f"Document type from the image model:     {sum(a == b for a, b in zip(types, guesses))}/{len(types)} correct, "
              f"loss {loss:.5f}")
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


def read_all(args) -> int:
    from .vision.cache import build_cache
    from .vision.dataset import DATASETS

    count = build_cache(list(DATASETS[args.dataset](args.data)), args.data / "ocr.jsonl", args.workers, args.again)
    print(f"Read {count} documents. Text saved in {args.data / 'ocr.jsonl'}")
    return 0


def train_ocr(args) -> int:
    import torch
    from rapidocr import EngineType, ModelType, RapidOCR

    from .vision.finetune import HELD_OUT_FONTS, fine_tune, make_lines
    from .vision.ocr import BASE_MODEL

    print(f"Making {args.lines:,} training lines")
    lines, validation = make_lines(args.lines, args.seed + 1), make_lines(1000, args.seed + 2, HELD_OUT_FONTS)
    engine = RapidOCR(params={"Global.log_level": "error", "Rec.engine_type": EngineType.TORCH,
                              "Rec.model_type": ModelType(args.size),
                              "EngineConfig.torch.use_cuda": torch.cuda.is_available()})
    weights = fine_tune(engine, lines, validation, args.epochs, args.learning_rate, args.batch_size, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{BASE_MODEL.format(size=args.size)}.pth"
    torch.save(weights, path)
    print(f"Saved {path}")
    return 0


def _cached_documents(args):
    from .vision.cache import load_cache
    from .vision.dataset import DATASETS

    documents, pages = list(DATASETS[args.dataset](args.data)), load_cache(args.data / "ocr.jsonl")
    missing = sum(d.document_id not in pages for d in documents)
    if missing:
        print(f"{missing} documents have not been read yet. Run read-all first.", file=sys.stderr)
        return None, None
    return documents, pages


def train_fields(args) -> int:
    documents, pages = _cached_documents(args)
    if documents is None:
        return 1
    from .extraction.model import FieldTagger, fit, prepare, train

    def split(name):
        return [d for d in documents if d.split == name and d.layout != args.exclude_layout]

    settings = (args.epochs, args.learning_rate, args.batch_size, args.weight_decay, args.warmup, args.seed)
    if args.made_up:
        tagger = FieldTagger.load(args.start)
        fit(tagger, prepare(split("train"), pages) + _made_up(args.made_up, args.seed),
            prepare(split("validation"), pages)[:100] + _made_up(300, args.seed + 1), *settings)
    else:
        tagger = train(split("train"), split("validation"), pages, *settings)
    tagger.save(args.out)
    print(f"Saved {args.out}")
    return 0


def _made_up(count, seed):
    from .extraction.layouts import make_invoice
    r = random.Random(f"made up {seed}")
    return [make_invoice(r) for _ in range(count)]


def _real_invoices(folder):
    from .extraction.real import load_real
    from .vision.ocr import OcrReader

    invoices, reader = load_real(folder), OcrReader()
    return invoices, {i.path.name: reader.read_page(i.path) for i in invoices}


def evaluate_real(args) -> int:
    from .extraction.model import FieldTagger
    from .extraction.real import score_pages, share_right, summarise_real

    invoices, pages = _real_invoices(args.folder)
    rows = score_pages(invoices, pages, FieldTagger.load(args.model))
    print(summarise_real(rows).to_string())
    print(f"{len(invoices)} invoices, {share_right(rows):.1%} of the values shown were read correctly")
    if args.errors:
        import pandas as pd
        pd.DataFrame([row for row in rows if not row["correct"]]).to_csv(args.errors, index=False)
    return 0


def train_real(args) -> int:
    from .extraction.model import prepare
    from .extraction.real import add_real, folds, score_pages, share_right, summarise_real

    documents, pages = _cached_documents(args)
    if documents is None:
        return 1
    split = {name: prepare([d for d in documents if d.split == name], pages) for name in ("train", "validation")}
    other = random.Random(args.seed).sample(split["train"], min(200, len(split["train"]))) + _made_up(args.made_up, args.seed + 2)
    validation = split["validation"][:60] + _made_up(150, args.seed + 1)
    invoices, pages = _real_invoices(args.folder)
    settings = dict(copies=args.copies, epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed)
    rows = []
    for held_out in folds(invoices, args.folds, args.seed) if args.folds > 1 else []:
        tagger = add_real(args.start, [i for i in invoices if i not in held_out], pages, other, validation, **settings)
        rows += score_pages(held_out, pages, tagger)
        del tagger
    if rows:
        print(summarise_real(rows).to_string())
        print(f"{share_right(rows):.1%} of the values were read correctly, each invoice by a model that had not seen it")
    if args.out:
        add_real(args.start, invoices, pages, other, validation, **settings).save(args.out)
        print(f"Saved {args.out}, trained on all {len(invoices)} invoices")
    return 0


def evaluate_fields(args) -> int:
    documents, pages = _cached_documents(args)
    if documents is None:
        return 1
    import pandas as pd

    from .extraction.document import build_document
    from .extraction.evaluate import documents_right, score, summarise
    from .extraction.rules import tag_with_rules
    from .vision.doctype import type_from_text

    documents = [d for d in documents if args.split in ("all", d.split) and args.layout in (None, d.layout)]
    if not documents:
        print("No documents match.", file=sys.stderr)
        return 1
    pages = [pages[d.document_id] for d in documents]
    kinds = [type_from_text(p.lines) for p in pages]
    methods = {"rules": [tag_with_rules(p, k) for p, k in zip(pages, kinds)]}
    if args.model.exists():
        from .extraction.model import FieldTagger, loss_and_accuracy, prepare
        tagger = FieldTagger.load(args.model)
        methods["model"] = tagger.tag(pages)
        result = loss_and_accuracy(tagger, prepare(documents, {d.document_id: p for d, p in zip(documents, pages)}))
        print(f"Field model: loss {result['loss']:.5f}, accuracy {result['accuracy']:.4%} of {result['words']:,} words, "
              f"{result['field accuracy']:.4%} without the words that are not fields\n")
    else:
        print(f"No field model at {args.model}; run train-fields first.")
    scores = {name: pd.DataFrame([row for d, k, t in zip(documents, kinds, tags) for row in score(d, build_document(k, t))])
              for name, tags in methods.items()}
    print(f"{len(documents)} documents\n\nShare of values extracted correctly:")
    print(pd.DataFrame({n: summarise(rows).accuracy for n, rows in scores.items()}).to_string(float_format="{:.4f}".format))
    for name, rows in scores.items():
        print(f"Documents with every value correct, {name}: {documents_right(rows):.1%}")
    if args.errors:
        pd.concat([rows[~rows.correct].assign(method=n) for n, rows in scores.items()]).to_csv(args.errors, index=False)
    return 0


def extract(args) -> int:
    from .extraction.pipeline import extract_pages
    from .vision.ocr import OcrReader

    if args.method != "rules" and not args.model.exists():
        print(f"No field model at {args.model}. Run train-fields first, or use --method rules.", file=sys.stderr)
        return 1

    page = OcrReader().read_page(args.image)
    document, problems = extract_pages([page], _tagger(args) if args.method == "both" else None)[0]
    print(json.dumps(asdict(document) | {"problems": problems}, indent=2, ensure_ascii=False))
    return 0


def _tagger(args):
    from .extraction.model import FieldTagger
    return FieldTagger.load(args.model)


def verify(args) -> int:
    from .extraction.pipeline import extract_pages
    from .verification import verify_invoices
    from .vision.ocr import OcrReader

    if not args.model.exists():
        print(f"No field model at {args.model}. Run train-fields first.", file=sys.stderr)
        return 1
    reader = OcrReader()
    names = [str(p) for p in args.images]
    extracted = dict(zip(names, extract_pages([reader.read_page(p) for p in args.images], _tagger(args))))
    for r in verify_invoices(make_engine(args.db), extracted):
        print(f"{r.invoice_id}: {'clear' if r.clear else 'needs a person'}" + (f" ({r.purchase_id})" if r.purchase_id else ""))
        for f in r.findings:
            print(f"  {f.rule}: {f.message}")
        for reason in r.review:
            print(f"  check the reading: {reason}")
    return 0


def evaluate_verification(args) -> int:
    documents, pages = _cached_documents(args)
    if documents is None:
        return 1
    import pandas as pd

    from .extraction.pipeline import extract_pages
    from .verification import score_verification, verify_invoices

    documents = [d for d in documents if d.document_type == "invoice"]
    engine = make_engine("sqlite://")  # a temporary database, so your own is not touched
    import_records(engine, args.data / "records")
    extracted = extract_pages([pages[d.document_id] for d in documents], _tagger(args))
    results = verify_invoices(engine, {d.document_id: e for d, e in zip(documents, extracted)})
    labels = pd.read_csv(args.data / "records" / "labels.csv", keep_default_na=False)
    rows = score_verification(results, {d.document_id: d.purchase_id for d in documents},
                              dict(zip(labels.purchase_id, labels.exception_type)))
    print(f"{len(documents)} invoices on {len(rows)} purchases\n")
    print(pd.crosstab(rows.planted, rows.outcome).to_string())
    if args.errors:
        rows[~rows.outcome.isin(["caught", "cleared"])].to_csv(args.errors, index=False)
    return 0


def _known_names(args):
    import pandas as pd

    records = args.data / "records"
    return (sorted(pd.read_csv(records / "po_lines.csv").item.unique()),
            sorted(pd.read_csv(records / "suppliers.csv").name.unique()))


def match(args) -> int:
    from .matching.matcher import ItemMatcher, SupplierMatcher

    items, suppliers = _known_names(args)
    matcher = SupplierMatcher(suppliers) if args.supplier else ItemMatcher(items)
    for m in matcher.match(args.names):
        print(f"{m.name}  ->  {m.best or 'nothing similar'}  ({m.score:.2f}, {'matched' if m.accepted else 'ask a person'})")
    return 0


def evaluate_matching(args) -> int:
    import pandas as pd

    from .matching.evaluate import score_matches, supplier_variants
    from .matching.matcher import ItemMatcher, SupplierMatcher

    items, suppliers = _known_names(args)
    names = pd.read_csv(args.names, keep_default_na=False)
    names = names[names.split == args.split]
    matches = ItemMatcher(items).match(list(names.written_as))
    # Every other suffix of a known supplier's first word is a different company, and must not match.
    firms = {s.split()[0] for s in suppliers}
    others = sorted({f"{f} {s.split()[1]}" for f in firms for s in suppliers} - set(suppliers))
    variants = [(v, s) for s in suppliers for v in supplier_variants(s)] + [(o, "") for o in others]
    found = SupplierMatcher(suppliers).match([v for v, _ in variants])
    print(pd.DataFrame({f"items ({args.split})": score_matches(matches, names.item),
                        "suppliers": score_matches(found, [t for _, t in variants])}, dtype=object).to_string())
    if args.errors:
        pd.DataFrame([dict(written_as=m.name, expected=t, best=m.best, score=m.score, accepted=m.accepted)
                      for m, t in [*zip(matches, names.item), *zip(found, (t for _, t in variants))]
                      if m.accepted != bool(t) or (t and m.best != t)]).to_csv(args.errors, index=False)
    return 0


def evaluate_questions(args) -> int:
    import tempfile
    from datetime import date

    import pandas as pd

    from . import ask, reports
    from .app.setup import ready_engine
    from .matching.meaning import MeaningEncoder

    questions = pd.read_csv(args.questions)
    questions = questions[questions.split.isin(args.split.split(","))]
    if questions.empty:
        print("No questions match.", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as folder:  # the questions name what is in the demo records
        engine = ready_engine(f"sqlite:///{(Path(folder) / 'questions.db').as_posix()}")
        known = ask.Known.of(reports.orders(engine))
        engine.dispose()
    rows = ask.score(questions, ask.Asker(MeaningEncoder()), known, date.fromisoformat(args.today))
    refused = rows.understood == "refuse"
    print(f"{rows.right.sum()} of {len(rows)} right, {(~rows.right & refused).sum()} refused that have an answer, {(~rows.right & ~refused).sum()} misunderstood")
    for row in rows[~rows.right].itertuples():
        print(f"  {row.question}\n    expected:   {row.expected}\n    understood: {row.why or row.understood}")
    return 0


MODEL_COMMANDS = {"evaluate-questions": evaluate_questions, "train-ocr": train_ocr, "verify": verify, "evaluate-verification": evaluate_verification, "match": match, "evaluate-matching": evaluate_matching,
                   "train-doctype": train_doctype, "evaluate-vision": evaluate_vision, "read": read,
                   "read-all": read_all, "train-fields": train_fields, "evaluate-fields": evaluate_fields,
                   "extract": extract, "evaluate-real": evaluate_real, "train-real": train_real}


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
    p = commands.add_parser("train-ocr", help="fine-tune the text recogniser on poor scans")
    p.add_argument("--size", default="medium", choices=["small", "medium"])
    p.add_argument("--lines", type=int, default=40000, help="training lines to make")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=12, help="lower this if the GPU runs out of memory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=config.OCR_MODEL_DIR)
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
    for name, text in (("read-all", "read every image once and save the text"),
                       ("train-fields", "train the field extraction model"),
                       ("evaluate-fields", "score field extraction, rules against model")):
        p = commands.add_parser(name, help=text)
        p.add_argument("--data", type=Path, default=config.DATA_DIR)
        p.add_argument("--dataset", default="procureiq", help="dataset format, see vision/dataset.py")
        if name == "read-all":
            p.add_argument("--workers", type=int, default=6)
            p.add_argument("--again", action="store_true", help="replace the saved text, for example after train-ocr")
        elif name == "train-fields":
            p.add_argument("--out", type=Path, default=config.FIELD_MODEL)
            p.add_argument("--epochs", type=int, default=2, help="passes over the training documents")
            p.add_argument("--learning-rate", type=float, default=5e-5, help="highest learning rate")
            p.add_argument("--batch-size", type=int, default=8, help="lower this if the GPU runs out of memory")
            p.add_argument("--weight-decay", type=float, default=0.01)
            p.add_argument("--warmup", type=float, default=0.1, help="share of training spent raising the learning rate")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--exclude-layout", type=int, help="leave a layout out, to test on it later")
            p.add_argument("--made-up", type=int, default=0, help="also train on this many made-up invoices of varied design")
            p.add_argument("--start", type=Path, default=config.FIELD_MODEL, help="model to continue from, with --made-up")
        else:
            p.add_argument("--split", default="test", choices=["train", "validation", "test", "all"])
            p.add_argument("--layout", type=int, help="score only this layout")
            p.add_argument("--model", type=Path, default=config.FIELD_MODEL)
            p.add_argument("--errors", type=Path, help="write wrong values to this CSV file")
    p = commands.add_parser("evaluate-real", help="score a folder of real invoices that has a labels.json")
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path, default=config.FIELD_MODEL)
    p.add_argument("--errors", type=Path, help="write wrong values to this CSV file")
    p = commands.add_parser("train-real", help="train the field model further on real invoices, and test it on ones held out")
    p.add_argument("folder", type=Path, help="images with a labels.json")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p.add_argument("--dataset", default="procureiq")
    p.add_argument("--start", type=Path, default=config.FIELD_MODEL, help="model to continue from")
    p.add_argument("--out", type=Path, help="save a model trained on every invoice here")
    p.add_argument("--folds", type=int, default=5, help="parts to test on in turn; 0 skips the test")
    p.add_argument("--made-up", type=int, default=600, help="made-up invoices to mix in")
    p.add_argument("--copies", type=int, default=12, help="times each real invoice is used in an epoch")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=0)
    p = commands.add_parser("verify", help="check invoice images against the records in the database")
    p.add_argument("images", nargs="+", type=Path,
                   help="give all the invoices for an order together, so duplicates and part deliveries are seen")
    p.add_argument("--model", type=Path, default=config.FIELD_MODEL)
    p = commands.add_parser("evaluate-verification", help="score invoice checks that start from images")
    p.add_argument("--data", type=Path, default=config.DATA_DIR / "verify_normal")
    p.add_argument("--dataset", default="procureiq")
    p.add_argument("--model", type=Path, default=config.FIELD_MODEL)
    p.add_argument("--errors", type=Path, help="write purchases that were not caught or cleared to this CSV file")
    p = commands.add_parser("match", help="find the known item or supplier a name refers to")
    p.add_argument("names", nargs="+")
    p.add_argument("--supplier", action="store_true", help="the names are suppliers, not items")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p = commands.add_parser("evaluate-matching", help="score name matching on reworded names")
    p.add_argument("--data", type=Path, default=config.DATA_DIR)
    p.add_argument("--names", type=Path, default=Path("datasets/item_names.csv"))
    p.add_argument("--split", default="test", choices=["tuning", "test"])
    p.add_argument("--errors", type=Path, help="write unmatched and wrongly matched names to this CSV file")
    p = commands.add_parser("evaluate-questions", help="score how questions in plain language are understood")
    p.add_argument("--questions", type=Path, default=Path("datasets/questions.csv"))
    p.add_argument("--split", default="tuning,test,test2,test3", help="one or more, with commas between them")
    p.add_argument("--today", default="2026-12-29", help="the day the answers were written for")
    p = commands.add_parser("extract", help="extract the fields from one document image, as JSON")
    p.add_argument("image", type=Path)
    p.add_argument("--method", default="both", choices=["both", "rules"],
                   help="both: use the model, and report where the rules disagree")
    p.add_argument("--model", type=Path, default=config.FIELD_MODEL)
    args = parser.parse_args(argv)
    if args.command in MODEL_COMMANDS:
        sys.stdout.reconfigure(errors="replace")  # misread text can contain letters a Windows console cannot print
        return MODEL_COMMANDS[args.command](args)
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
