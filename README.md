# ProcureIQ

An AI-powered procurement platform for purchase requests, quotation comparison, approvals, invoice verification and
purchasing reports. It uses computer vision to read documents and NLP to understand them. Fixed rules check the results.

**Status:** the database, control checks and text reading are built. Turning text into fields is next. See the
[build plan](docs/plan.md).

## Setup
Needs Python 3.11 or later. On Windows PowerShell:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

For document reading, also install the vision packages. On Windows with an NVIDIA GPU, run the first line to get the GPU
version of PyTorch; without it, everything still works on the CPU:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -e ".[dev,vision]"

The dataset is not in Git. Extract the `data` folder from `ProcureIQ_dataset.zip` here, or generate one:

    python scripts/generate_data.py --purchases 5000 --image-purchases 300 --seed 42

## Use
    procureiq import                     # load the CSV records into procureiq.db
    procureiq check --out findings.csv   # run the control checks
    procureiq evaluate                   # compare the findings with the labels
    procureiq train-doctype              # train the document type classifier
    procureiq evaluate-vision            # score text reading and document type on the test images
    procureiq read data/images/DOC-01675.jpg   # read one document
    pytest                               # run the tests

`procureiq import --reset` deletes everything in the database and loads the records again.

To score another dataset, add a converter to `DATASETS` in `src/procureiq/vision/dataset.py` and pass `--dataset`.

## Layout
| Path | Contents |
|---|---|
| src/procureiq/models.py, importer.py | Database tables and CSV import |
| src/procureiq/checks/ | The 12 control checks |
| src/procureiq/evaluate.py | Scoring against the labels |
| src/procureiq/vision/ | Straightening, text reading, document type and scoring |
| scripts/ | Dataset generator and its checker |
| docs/ | Build plan and dataset notes |

All data is synthetic. The checks and the planted errors follow the same definitions, so a perfect score here shows the
code is correct, not how it would perform on real purchases.
