# Change-Order Extraction Pipeline

A small, evidence-grounded pipeline that extracts construction change-order fields from PDF or text documents and emits one validated JSON object.

## Pipeline flow

`Document → Text extraction / OCR → LLM extraction → Evidence verification → Field and cross-field validation → JSON output`

The LLM proposes values and supporting source quotes. The application checks those quotes against the original document, normalizes supported values, applies deterministic validation rules, and flags uncertain or inconsistent results for review.

## Current implementation

- PDF selectable-text extraction with PyMuPDF, automatic per-page Tesseract OCR fallback, and UTF-8 `.txt` / `.md` ingestion.
- Gemini through Google's OpenAI-compatible API endpoint.
- `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS`, and
  `LLM_MAX_RETRIES` are configurable through environment variables. The timeout defaults to
  60 seconds and retries default to 2.
- Strict JSON output contract and a published JSON Schema.
- Source-quote verification: a non-null model value is discarded unless its evidence quote appears in the source text (whitespace/case normalized).
- Conservative field confidence heuristic and configurable review threshold.
- Business checks cover dates, numeric sanity bounds, and amount/schedule direction conflicts.
- Cross-field checks detect schedule/date inconsistencies, change amounts that disagree with
  item summaries, revised contract totals that do not match prior total plus change amount,
  and contradictory approval statuses.
- CLI output goes to stdout; diagnostics go to stderr.

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
```

Add a Gemini API key to `.env`.

### OCR setup

OCR fallback requires Tesseract 5 and the Python `pytesseract` and `Pillow` packages. The
development setup installs these automatically.

**Windows:**

1. Install Tesseract OCR (the standard installer installs it under
   `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`).
2. Add `C:\\Program Files\\Tesseract-OCR` to `PATH`, or set `TESSERACT_CMD` in `.env` or the
   process environment:
   ```powershell
   $env:TESSERACT_CMD = "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
   ```

**macOS:**

```bash
brew install tesseract
```

**Ubuntu/Debian:**

```bash
sudo apt-get install tesseract-ocr
```

OCR is attempted only for PDF pages that have no usable selectable text. Selectable text is
used directly; scanned pages are rendered individually at 300 DPI and released after OCR.
Set `TESSERACT_CMD` to override automatic detection.

### OCR troubleshooting

- **`Tesseract OCR is unavailable`**: verify the executable exists, restart the terminal after
  changing `PATH`, or set `TESSERACT_CMD` to the full executable path.
- **Windows executable not found**: the reader checks `PATH`, `TESSERACT_CMD`, and common
  Tesseract installation locations under `Program Files`, `ProgramFiles(x86)`, and
  `LOCALAPPDATA`.
- **`Could not read PDF`**: confirm the file is not corrupted and is a real PDF. Password-
  protected PDFs are rejected and must be unlocked before extraction.
- **`OCR returned no usable text`**: the scan may be blank, low resolution, rotated, encrypted,
  in an unsupported language, or too poor for Tesseract. Improve contrast/resolution or OCR
  with the appropriate language data.
- **OCR is slow or using memory**: the reader renders and OCRs only page-by-page; other output
  text is retained, but each rendered 300-DPI page is released after that page is processed.

## Run

Use the Python module command as the Windows-friendly default:

```bash
python -m change_order_pipeline extract FILE=samples/input/sample_change_order.txt
```

The installed `extract` console command is also available:

```bash
extract FILE=samples/input/sample_change_order.txt
```

As an optional shortcut, the Makefile target can be used when GNU Make is installed
(GNU Make is not included with Windows):

```bash
make extract FILE=samples/input/sample_change_order.txt
```

The command prints exactly one JSON object to stdout. Errors and validation warnings are written to stderr. Missing or unsupported input fields are represented as `null`; the pipeline does not fill them from assumptions.

### Optional extraction traces

To write a per-field evaluation trace while keeping the public JSON output unchanged, opt in
with `--trace`:

```bash
python -m change_order_pipeline extract --trace FILE=samples/input/normal_change_order_01.pdf
```

Trace files are written to `samples/output/traces/<input-stem>.trace.json`. Tracing is
disabled by default; without `--trace`, no trace file is created. The CLI continues to write
only the schema-defined extraction object to stdout. If trace writing fails, a warning is
written to stderr and the extraction result is still returned.

Each field entry has these properties:

- `raw_candidate_value` and `model_reported_confidence`: Gemini's value and self-reported score.
- `evidence_quote`: bounded excerpt of Gemini's evidence; `evidence_quote_truncated` shows
  when it was shortened.
- `evidence_quote_found_in_source`: whether the full quote matches the source under the
  pipeline's whitespace/case normalization.
- `evidence_supports_candidate_value`: whether the full quote also supports the candidate
  under field-specific validation.
- `final_retained_value` and `final_confidence`: the values kept by the pipeline.
- `rejected` and `normalized`: whether the non-null candidate was discarded or changed
  during normalization.
- `reasons`: rejection, normalization, confidence reduction, or below-threshold details.
- `raw_candidate_value_truncated` and `final_value_truncated`: indicate clipped values.

Document-level `document_validation` contains `business_rule_diagnostics`,
`cross_field_validation_diagnostics`, `confidence_threshold`, `needs_review`, and
`needs_review_reasons`.

To avoid embedding a full document, raw and final strings are capped at 1,000 characters and
evidence excerpts at 500 characters. Token-like API keys, Bearer credentials, and values
following API-key/authorization labels are redacted. Evidence checks are performed against
the complete quote before it is excerpted.

Document-level trace data includes business-rule and cross-field diagnostics, the configured
confidence threshold, and each reason `needs_review` is true. Model-reported confidence is
not a statistically calibrated probability. Evidence matching/value-support checks and
downstream confidence heuristics provide additional safeguards, but do not replace human
review or a labeled calibration evaluation.

## Output contract

Every extracted field has this shape:

```json
{
  "project_name": {"value": "Riverside Office Renovation", "confidence": 0.90},
  "amount": {"value": 12750.0, "confidence": 0.90},
  "needs_review": false
}
```

The example is abbreviated; the actual output includes all required fields. Each field is an
object containing `value` and `confidence`. A value is null when it cannot be supported by
the source document.

`needs_review` is true when a business rule fails or any field confidence falls below
`CONFIDENCE_REVIEW_THRESHOLD` (default `0.80`). See `schema/output.schema.json`.

## Confidence and limitations

A model's self-reported confidence is not a calibrated probability. The current implementation treats it only as a ceiling and requires a source-grounded evidence quote for every non-null value. Across all fields, supported values are capped at 0.90 when the evidence quote has at least 12 characters, or 0.72 when it is shorter; a lower model score caps the result further. Missing values retain a conservative capped score. This is a transparent review heuristic, not a claim of statistical calibration.

The repository includes a manually labelled evaluation set and a deterministic harness that
compares it with the saved sample outputs. Run it from the repository root:

```bash
python scripts/evaluate_confidence.py
```

The report includes exact-match and per-field accuracy, confidence-bucket counts and observed
accuracy, and the Brier score. It is a small-sample diagnostic only: these three documents do
not establish reliable statistical calibration. A meaningful calibration study requires a
larger labelled dataset, field-level precision/recall and calibration measurements (such as
Brier score and reliability bins), and validation on held-out documents. Do not treat the
current confidence values as calibrated probabilities.

OCR quality depends on scan resolution, image contrast, fonts, rotation, language, and document
layout. Pages containing sideways text, tables, stamps, handwriting, or poor-quality scans may
need human review or preprocessing. Mixed PDFs are supported page by page. OCR output with no
recognized text raises a clear `DocumentReadError` instead of being sent to the LLM.

Conflicting values should be returned as null by the extraction prompt; the source-quote check
cannot independently resolve semantic conflicts. Human review remains necessary for ambiguous
documents, unusual currencies, complex schedule language, and handwritten content.

## Failure modes

- Scanned/image-only PDFs are supported through the optional per-page Tesseract OCR fallback.
  If Tesseract is unavailable or OCR produces no usable text, extraction fails clearly rather
  than sending empty text to the model.
- Missing value: returned as null, never inferred.
- Unsupported or malformed model output: extraction fails closed; no partial JSON is printed.
- Evidence quote absent from source: candidate value is discarded and confidence becomes low.
- Conflicting amount/schedule direction: `needs_review` is set.
- API timeout/rate limit/transient failure: bounded retries, then a clear error.
- Tables spanning pages, handwriting, rotated or low-resolution text, multiple change orders in one file, and currency conversion are not fully supported by OCR.

## Development

```bash
pytest -q
ruff check src tests
```

Sample input documents are in `samples/input/`. The three sample JSON outputs already exist in
`samples/output/`: `normal_change_order_01.json`, `normal_change_order_02_credit.json`, and
`normal_change_order_03_ambiguous.json`.
