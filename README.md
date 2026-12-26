# ProcureIQ

An AI-powered procurement platform for purchase requests, quotation comparison, approvals, invoice verification and
purchasing reports. It uses computer vision to read documents and NLP to understand them. Fixed rules check the results.

**Status:** the database, control checks and labelled image loader are built. Document reading is next. See the
[build plan](docs/plan.md).

## Setup
Needs Python 3.11 or later. On Windows PowerShell:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

The dataset is not in Git. Extract the `data` folder from `ProcureIQ_dataset.zip` here, or generate one:

    python scripts/generate_data.py --purchases 5000 --image-purchases 300 --seed 42

## Use
    procureiq import                     # load the CSV records into procureiq.db
    procureiq check --out findings.csv   # run the control checks
    procureiq evaluate                   # compare the findings with the labels
    pytest                               # run the tests

`procureiq import --reset` deletes everything in the database and loads the records again.

## Layout
| Path | Contents |
|---|---|
| src/procureiq/models.py, importer.py | Database tables and CSV import |
| src/procureiq/checks/ | The 12 control checks |
| src/procureiq/evaluate.py | Scoring against the labels |
| src/procureiq/vision/ | Labelled document images; document reading will go here |
| scripts/ | Dataset generator and its checker |
| docs/ | Build plan and dataset notes |

All data is synthetic. The checks and the planted errors follow the same definitions, so a perfect score here shows the
code is correct, not how it would perform on real purchases.
