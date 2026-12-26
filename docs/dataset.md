# ProcureIQ synthetic dataset

4,997 linked purchases and 1,527 labelled document images. All companies, people, prices and approval limits are invented.

| Folder or file | Contents |
|---|---|
| data/records/ | Requisitions, quotations, approvals, purchase orders, goods receipts and invoices as CSV files, linked by `purchase_id` |
| data/records/labels.csv | Exception type, legitimate variation, and train/validation/test split for each purchase |
| data/images/ | 900 quotations, 300 purchase orders and 327 invoices, in 6 layouts |
| data/annotations.jsonl | Text, normalised value and box `[x0, y0, x1, y1]` in pixels for every field |
| generate_data.py | Creates the dataset; change the size or seed here |
| check_data.py | Rebuilds every exception from the records and compares it with the labels |

## Exceptions
About 30% of purchases have one planted exception: duplicate invoice, price mismatch, quantity mismatch, missing goods receipt, invoice total error, purchase order after invoice, missing approval, approval over limit, self approval, late approval, unjustified supplier, or split order. This rate is much higher than in real life.
Some correct purchases look suspicious on purpose: partial deliveries, justified higher quotes, repeat orders and small rounding differences.

## Using it
- Use the images to train or test field extraction and document classification.
- Use plain rules, not a trained model, for the exceptions. They were planted by rules, so `check_data.py` finds all of them on clean records. The fair test is to run the rules on the values your model extracts from the images.
- Never give a model `labels.csv` columns as input. Keep the supplied split, which keeps related orders together.
- For a harder test, train on layouts 0-3 and test on layout 5. All purchase orders use layout 4.
- Report results on real scans separately. Good scores here do not prove good scores on real documents.

## Commands
    pip install pandas numpy pillow
    python generate_data.py --purchases 5000 --image-purchases 300 --seed 42
    python check_data.py data

Sales tax is a flat 18% for simplicity. Do not treat it as tax guidance.
