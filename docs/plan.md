# Build plan

ProcureIQ is a computer vision and NLP project. Models read documents and understand text. Plain code does the
arithmetic and control checks, and people make the approvals.

| Stage | Work | Main technique | Done when |
|---|---|---|---|
| 1. Foundation (built) | Database, CSV import, labelled image loader | - | All records load with links intact |
| 2. Control checks (built) | 12 rules, scored against the labels | Rules | Every planted exception found, no false alarms |
| 3. Read documents (built) | Classify the document type, straighten scans, detect and read text | Computer vision | Type accuracy and text error rate reported for clean and scanned images |
| 4. Understand documents (built) | Turn text and its position into fields and line items | NLP and layout | Accuracy reported for each field, including on an unseen layout |
| 5. Match text (built) | Link item and supplier names that are written differently | NLP (text similarity) | Precision and recall reported on reworded names |
| 6. Verify invoices (built) | Run the control checks on extracted values | CV, NLP and rules | We know which exceptions survive reading errors |
| 7. Application | Requests, approvals, quotation comparison, document review screen | Streamlit | A request can go from draft to a verified invoice |
| 8. Reports and launch | Spend and exception reports, questions in plain language, deployment | NLP | Live demo and published results |

## Model approach
- **Document type:** use the printed heading first. Use the fine-tuned image classifier when no heading is found, and
  send the document to a person when the two disagree. See the stage 3 results for why.
- **Fields:** use the fine-tuned layout-aware model (LayoutLM, MIT licence). Label and position rules cross-check it, and a
  person looks when the two disagree or the sums do not add up. See the stage 4 results for why.
- **Unseen layouts:** train on layouts 0-3 and test on layout 5. Purchase orders only use layout 4, so report them
  separately.

## Stage 3 results
Measured on the 197 test images, which were not used for training or tuning.

| Measure | Clean | Scanned |
|---|---|---|
| Fields read exactly (ignoring spaces) | 99.4% | 99.6% |
| Character error rate | 0.07% | 0.05% |

- **Misreads:** 16 of 3,069 fields. In 11, the letter O in a document number was read as zero. All amounts, prices and
  quantities were correct. Stage 4 should correct document numbers using their known formats.
- **Document type:** the heading and the image classifier were both right on all 197.
- **Unseen layout:** a classifier trained without layout 5 got 188 of 207 layout 5 documents right. It called 19 of the
  65 invoices quotations, so the image classifier should not be trusted alone on new designs.
- **Straightening:** made little difference to accuracy at these small tilts (under 2 degrees).

These images are clean and computer-made. Expect lower scores on real scans.

## Stage 4 results
Share of documents with every value extracted correctly, starting from the OCR text.

| Test | Rules | Model |
|---|---|---|
| 197 test images, known layouts | 100% | 100% |
| 207 layout 5 documents, layout and its wording unseen by both | 0% | 100% |
| Printed labels replaced with invented wording (159 known-layout and 207 layout 5 documents) | 0% | 0% |

- **Unseen layout:** the rules missed every total and 31% of document numbers, because they did not know the wording.
- **Invented wording:** a deliberately hard test, with labels such as "Voucher" for "Invoice No". The rules found only the
  supplier name reliably. The model still read line items, dates and tax correctly, but missed every subtotal and
  reported it as the total. Each of these documents is flagged for a person.
- **Limits:** the layouts share one basic structure, and the rules were written with the known layouts in view. Neither
  score says much about real scans.

## Stage 5 results
Item matching averages spelling and meaning (all-MiniLM-L6-v2, Apache 2.0 licence), and never matches names with
conflicting sizes. Supplier matching compares spelling only. Uncertain names go to a person with a suggestion.

`datasets/item_names.csv` holds 192 rewordings of the 48 items and 40 names of other goods, all written by hand for this
project. Half the items were used for tuning. These results are for the other half and for generated supplier variants.

| Measure | Items | Suppliers |
|---|---|---|
| Closest known name is the right one | 94% of 96 | 100% of 240 |
| Matched automatically and correctly | 62% (60) | 100% (240) |
| Matched automatically but wrong | 1 | 0 |
| Unknown names wrongly matched | 0 of 20 | 0 of 48 |

- **The wrong match:** "Headed paper ream" was matched to "A4 paper ream" instead of "Letterhead ream".
- **Known gap:** converted units, such as "1.5 kVA" for "1500VA", are treated as a different size.
- **Limits:** the item set is small. The supplier variants were generated from patterns the matcher was built to handle,
  so real supplier names will score lower.

## Stage 6 results
Invoices are read from images, linked to their orders and run through the six checks an invoice can reveal. The other six
checks use internal records only, so they are not affected by reading errors. The set has 335 invoices on 300 purchases,
with new suppliers: 30 purchases for each exception and 120 correct ones.

| Outcome | Normal images | Very poor scans |
|---|---|---|
| Exceptions caught by the right check | 180 of 180 | 17 of 180 |
| Exceptions sent to a person for another reason | 0 | 163 |
| Exceptions missed | 0 | 0 |
| Correct purchases cleared | 117 of 120 | 5 of 120 |
| Correct purchases sent to a person | 3 | 114 |
| Correct purchases wrongly flagged | 0 | 1 |

- **One fix came from this set:** the first run caught 178, sent 2 to a person and held back 2 correct purchases, because
  a comma in some dates was read as a dot. The normal scores after that fix are therefore slightly optimistic.
- **Very poor scans** are about half the normal resolution, with blur, noise and heavy compression. The system fails
  safely on them but saves little work. The next step is a minimum scan quality, with a request to scan again.

## Reading poor scans
A second text recogniser (PP-OCRv6 medium, fine-tuned on 40,000 generated and damaged text lines) re-reads uncertain
lines, but only on pages where the standard reader's average confidence is below 0.98.

| 335 very poor scans | Standard reader | With the second recogniser |
|---|---|---|
| Values read fully correctly | 37% | 61.6% |
| Documents with every value correct | 0% | 1.8% |
| Exceptions caught | 4 of 180 | 17 of 180 |
| Correct purchases cleared | 2 of 120 | 5 of 120 |
| Correct purchases wrongly flagged | 3 of 120 | 1 of 120 |

- **Weakest fields:** item names (14%), invoice numbers (46%) and order numbers (57%).
- **Number and date check:** nothing else on the page confirms the invoice number and date, and a misread number could hide
  a duplicate. An invoice goes to a person if either is unclear, or was found by only one of the two methods. This holds
  back 3 of 120 correct purchases on normal images.
- **Why good pages are left alone:** re-reading uncertain lines on every page misspelled 21 more supplier and item names on the
  335 normal invoices. The page cut-off was added after seeing this, but its value came from the training images and
  separate tuning scans. It does not change the poor-scan results.
- **How it was tested:** settings were chosen on 88 other poor scans. The 335 were scored once with the new reader.

## Model scores
Loss is cross-entropy, where lower is better.

| Model | Tested on | Loss | Accuracy |
|---|---|---|---|
| Field model (LayoutLM) | 197 test images | 0.00051 | 100% of 10,613 words |
| Field model (LayoutLM) | 335 invoices, new suppliers | 0.00056 | 100% of 19,196 words |
| Field model (LayoutLM) | 335 very poor scans | 0.08928 | 97.8% of 16,350 words |
| Document type classifier | 197 test images | 0.00001 | 100% |

These score the labels given to words, not whether the OCR read the words correctly.

## Data gaps to close
- Quotation images do not show delivery days or payment terms. Extend the generator, or enter them by hand.
- All images are computer-made. Test real scans separately before claiming real-world accuracy.

## Known limit
The split-order check compares orders in pairs. It would miss three orders that only pass a limit when all are added.
