# ProcureIQ

An AI-powered procurement platform for purchase requests, quotation comparison, approvals, invoice verification and
purchasing reports. It uses computer vision to read documents and NLP to understand them. Fixed rules check the results.

**[Open the live demo](https://procureiq-usama.streamlit.app)**. It uses made-up data and has no login, so please do not upload
real documents. If it is asleep, press the button to wake it. The first document can take a few minutes, while the models load.

![An invoice was read, and the check found that a price is 10% higher than ordered](docs/images/invoices.png)

*The application read this invoice image and found that the chairs were billed at 10% more than the order says.*

## What it does
| Page | Purpose |
|---|---|
| Requests | Say what is needed and why, and follow the purchase |
| Quotations | Read each supplier's quotation from an image or PDF, and compare them |
| Approvals | A manager approves or rejects the order. Nobody can approve their own request, or go above their limit |
| Goods received | Record what arrived |
| Invoices | Read the invoice, and compare it with the order and the goods received |
| Reports | Spending, problems, quotations and time taken |
| Ask | Answers to questions such as "How much did IT spend on furniture in March 2025?" |

## Try it
1. In **Requests**, choose a category, say what it is for, add an item and a quantity, and press **Submit**.
2. In **Quotations**, choose **Make a sample** and press **Make and read**. Fill in the delivery days and payment terms, and press
   **Add quotation**. Do this for two or three suppliers, choose one, and press **Send for approval**.
3. In the sidebar, change **You are** to a CFO. In **Approvals**, press **Approve and issue the order**.
4. In **Goods received**, press **Record what arrived**.
5. In **Invoices**, choose **Make a sample**, pick something that should be wrong with it, and press **Make and read**. The page shows
   what the check found. Accept or reject the invoice.
6. Look at **Reports**, or type a question in **Ask**.

| | |
|---|---|
| ![Prices read from a quotation image](docs/images/reading.png)<br>Prices read from a quotation image | ![Three quotations side by side](docs/images/quotations.png)<br>Quotations compared |
| ![An order waiting for approval](docs/images/approvals.png)<br>An order waiting for approval | ![Spending by month](docs/images/reports.png)<br>Reports |
| ![The top five suppliers, as the answer to a question](docs/images/ask.png)<br>A question in plain language | |

## How it works
1. **Computer vision:** OpenCV straightens the scan, and RapidOCR reads the text. A second text reader, trained for this project,
   helps with poor scans.
2. **NLP:** a fine-tuned LayoutLM model finds the supplier, dates, items and totals from the words and where they are on the page. A small
   sentence model (MiniLM) links items that are worded differently.
3. **Fixed rules:** 12 checks look for problems such as repeated invoices, changed prices and missing approvals. All sums are done in plain code.
4. **People decide:** the application shows its doubts and never accepts an invoice by itself.

| Tested on | Result |
|---|---|
| Invoice images with a planted problem, normal scans | 180 of 180 caught |
| Correct invoice images, normal scans | 117 of 120 cleared, the others sent to a person |
| 29 real invoice screenshots | 88% of values read correctly, tested on invoices left out of training |
| 36 new questions in plain language | 29 handled correctly, 6 refused although they have an answer, 1 answered wrongly |

The first two use made-up documents. Most very poor scans are sent to a person. The [build plan](docs/plan.md) has all the results, including the weak ones.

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

## Application
    pip install -e ".[dev,vision,app]"
    streamlit run streamlit_app.py       # opens http://localhost:8501

To put it online, publish `dist/procureiq-models.zip` as a GitHub Release and deploy `streamlit_app.py` on Streamlit Community
Cloud. Pushed code goes live by itself. For retrained models:

1. Run `python scripts/pack_models.py models-v2`, with a new name each time.
2. Publish the zip as a release with that tag.
3. Commit and push `demo/models.sha256`. The application then downloads the new models.

## Use
    procureiq import                     # load the CSV records into procureiq.db
    procureiq check --out findings.csv   # run the control checks
    procureiq evaluate                   # compare the findings with the labels
    procureiq train-doctype              # train the document type classifier
    procureiq evaluate-vision            # score text reading and document type on the test images
    procureiq read data/images/DOC-01675.jpg   # show the text on one document
    procureiq read-all                   # read every image once and save the text (about 15 minutes)
    procureiq train-ocr                  # train the second text reader, used on poor scans (about 25 minutes on a GPU)
    procureiq train-fields               # train the field extraction model
    procureiq evaluate-fields            # score the rules and the model on the test images
    procureiq extract data/images/DOC-01675.jpg   # get the fields from one document, as JSON
    procureiq evaluate-real FOLDER       # score a folder of real invoices (images, or the first page of PDFs)
    procureiq train-real FOLDER --start models/fields_varied --out models/fields_new   # train on them, with a fair test
    procureiq match "Breaker 32 Amp"     # find the known item a name refers to (--supplier for suppliers)
    procureiq evaluate-matching          # score name matching on reworded names
    procureiq evaluate-questions         # score how questions in plain language are understood
    procureiq verify INVOICE.jpg ...     # check invoice images against the records in the database
    procureiq evaluate-verification      # score the whole process, from image to exception
    pytest                               # run the tests

`procureiq import --reset` deletes everything in the database and loads the records again.

To score another dataset, add a converter to `DATASETS` in `src/procureiq/vision/dataset.py` and pass `--dataset`.

`evaluate-verification` needs its own images. Create and read them first (about 3 minutes):

    python scripts/generate_data.py --purchases 1600 --seed 2027 --verification-set 30 --out data/verify_normal
    procureiq read-all --data data/verify_normal

Add `--poor-scans` and another `--out` folder for the hard version, which takes about 12 minutes to read.

A folder of real invoices needs a `labels.json` with the right answers (see `src/procureiq/extraction/real.py`). Score new
invoices before training on them. The starting model comes from
`procureiq train-fields --made-up 8000 --learning-rate 3e-5 --out models/fields_varied`, which trains on made-up invoices in varied designs.

Trained models are not in Git. Without `train-ocr`, poor scans are read by the standard reader only. After training it,
run `read-all --again` to replace text that was saved earlier.

## Layout
| Path | Contents |
|---|---|
| src/procureiq/models.py, importer.py | Database tables and CSV import |
| src/procureiq/checks/ | The 12 control checks |
| src/procureiq/evaluate.py | Scoring against the labels |
| src/procureiq/vision/ | Straightening, text reading, document type and scoring |
| src/procureiq/extraction/ | Fields and line items from text: rules, model, value clean-up and scoring |
| src/procureiq/matching/ | Matching reworded item and supplier names |
| src/procureiq/workflow.py, app/ | Requests, approvals and invoice decisions, and the screens for them |
| src/procureiq/reports.py | Figures for the reports page |
| src/procureiq/ask.py | Questions in plain language: what is meant, and the answer |
| src/procureiq/verification.py | Linking invoices to orders and checking them |
| datasets/item_names.csv | Reworded item names for tuning and testing |
| datasets/questions.csv | Questions with their right meaning, for tuning and testing |
| scripts/ | Dataset generator and its checker |
| docs/ | Build plan and dataset notes |

The records are synthetic. The checks and the planted errors follow the same definitions, so a perfect score here shows the
code is correct, not how it would perform on real purchases.
