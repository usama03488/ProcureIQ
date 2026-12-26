"""Command line: procureiq import | check | evaluate"""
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
    args = parser.parse_args(argv)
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
