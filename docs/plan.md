# Build plan

ProcureIQ is a computer vision and NLP project. Models read documents and understand text. Plain code does the
arithmetic and control checks, and people make the approvals.

| Stage | Work | Main technique | Done when |
|---|---|---|---|
| 1. Foundation (built) | Database, CSV import, labelled image loader | - | All records load with links intact |
| 2. Control checks (built) | 12 rules, scored against the labels | Rules | Every planted exception found, no false alarms |
| 3. Read documents (built) | Classify the document type, straighten scans, detect and read text | Computer vision | Type accuracy and text error rate reported for clean and scanned images |
| 4. Understand documents | Turn text and its position into fields and line items | NLP and layout | Accuracy reported for each field, including on an unseen layout |
| 5. Match text | Link item and supplier names that are written differently | NLP (text similarity) | Precision and recall reported on reworded names |
| 6. Verify invoices | Run the control checks on extracted values | CV, NLP and rules | We know which exceptions survive reading errors |
| 7. Application | Requests, approvals, quotation comparison, document review screen | Streamlit | A request can go from draft to a verified invoice |
| 8. Reports and launch | Spend and exception reports, questions in plain language, deployment | NLP | Live demo and published results |

## Model approach
- **Document type:** use the printed heading first. Use the fine-tuned image classifier when no heading is found, and
  send the document to a person when the two disagree. See the stage 3 results for why.
- **Fields:** start with OCR plus label and position rules as the baseline. Then fine-tune a layout-aware model that
  labels each word (supplier, date, total and so on), and keep it only if it beats the baseline.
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

## Data gaps to close
- The image test split has few purchases with exceptions. Generate more images before stage 6.
- Quotation images do not show delivery days or payment terms. Extend the generator, or enter them by hand.
- Item names are spelled the same everywhere. Stage 5 needs reworded names to be a fair test.
- All images are computer-made. Test real scans separately before claiming real-world accuracy.

## Known limit
The split-order check compares orders in pairs. It would miss three orders that only pass a limit when all are added.
